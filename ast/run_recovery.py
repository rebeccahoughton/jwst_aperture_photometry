
import tomllib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import astropy.units as u
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.visualization import ImageNormalize
from astropy.table import Table, join
from scipy.spatial import cKDTree
from astropy.wcs import WCS
import sys
from sys import exit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from rphot.io import load_config as load_phot_config, load_filter_data
from rphot.background import subtract_bkg
from rphot.detect import run_source_finder
from rphot.photometry import compute_photometry

from ast_inject import load_config, output_paths, get_pixel_scale_from_header, _logistic
from ast_recover import (read_phot, ab_mag, match_to_injected, completeness_curve, plot_flux_comparison,
                      plot_mosaic, plot_cutouts, plot_snr, plot_residual_vs_distance, FLUX_APCORR)


# Load the configs
CONFIG = 'act_config.toml'               
LOCAL = 'act_local.toml'                    

kwargs = load_config(CONFIG)
bands, source_type = kwargs['bands'], kwargs['source_type']
with open(CONFIG, 'rb') as f:
    cfg = tomllib.load(f)
blank = cfg['blank']
IS_BLANK = blank['is_blank']

# Recovery settings for cross matching sources, whether to run photometry or load from 
# other catalogs, signal to noise cuts, zoom in regions, etc. 
rec = cfg['recover']
RUN_PHOT_ORIGINAL = rec['run_phot_original']
RUN_PHOT_INJECTED = rec['run_phot_injected']
MATCH_RADIUS_ARCSEC = rec['match_radius_arcsec']
MAX_DMAG = rec.get('max_dmag')            # None (no flux check) if commented out
MIN_SNR = rec.get('min_snr')              # None (no SNR cut) if commented out
OUTLIER_SIGMA = rec['outlier_sigma']
CUTOUT_ARCSEC = rec['cutout_arcsec']
ZOOM_HALF_ARCSEC = rec['zoom_half_arcsec']

# Get the galaxy and the project
GALAXY, PROJ = cfg['target']['galaxy'], cfg['target']['proj']
# Paths
with open(LOCAL, 'rb') as f:
    paths = tomllib.load(f)

# File names, {band} and {band_lower} are placeholders, filled in per band later
names = dict(base_dir=paths['base_dir'], 
             ast_dir=paths['ast_dir'], 
             galaxy=GALAXY.lower(), 
             proj=PROJ,
             band='{band}', 
             band_lower='{band_lower}')
FITS_FILE = paths['fits_file'].format(**names)
OUT_DIR = Path(paths['out_dir'])
BLANK_FILE = str(OUT_DIR / f"blank_{{band}}_mode{blank['mode']}.fits")

# **change here IMAGE_FILE to be = FITS_FILE for injection into science images
IMAGE_FILE = BLANK_FILE 
HDU = kwargs['hdu']

# Config files with the photometry parameters
phot_conf, phot_local = load_phot_config(paths['phot_config']), load_phot_config(paths['phot_local'])
phot_local = {**phot_local, 'out_dir': str(OUT_DIR) + '/'}       # rphot writes its plots and catalogues next to ours
steps, params = phot_conf['steps'], phot_conf['parameters']

# Recovery tests need the fakes to be FOUND, and both images measured in exactly the same way
if 'source_find' not in steps:
    raise ValueError("'source_find' must be in steps in config file.")
if 'r_opt' in steps:
    raise ValueError("Remove 'r_opt' from steps in config file (aperture radius must be the same for both).")


def phot_cat_path(image_file, band):
    """Photometry catalogue name for an image: photcat_<image name>_<band>.fits in OUT_DIR."""
    stem = Path(image_file).stem
    if band.lower() not in stem.lower():
        stem = f'{stem}_{band}'
    return OUT_DIR / f'photcat_{stem}.fits'


def aperture_radius_pix(band, pix_scale):
    """Aperture radius in pixels, from the photometry config."""
    phot = params['photometry']
    if phot['use_filter_fwhm']:
        filter_fwhm_pix, _ = load_filter_data()
        return filter_fwhm_pix[band.upper()] * phot.get('fwhm2rad', 2.5)
    r = phot['aperture_radius_arcsec']
    if isinstance(r, list):                             # one radius per band of the photometry config
        r = r[phot_conf['bands'].index(band.lower())]
    return r / pix_scale


def run_photometry(image_file, band, cat_path):
    """rphot on one image: background RMS, source finding, aperture photometry (+ aperture correction).
    The same steps as the photometry pipeline, but on any image file. Writes the catalogue to cat_path."""
    gal, rband = GALAXY.lower(), band.lower()
    with fits.open(image_file) as hdul:
        header = hdul[HDU].header
        unit = u.Unit(header.get('BUNIT', 'MJy/sr'))
        img = hdul[HDU].data.astype(float) * unit
        # Error map comes from the ERR extension if there is one (mosaics), otherwise (e.g. blank images)
        # a constant error equal to the sigma-clipped standard deviation of the image
        err = hdul['ERR'].data.astype(float) * unit if 'ERR' in hdul else None
    if err is None:
        err = np.full_like(img, sigma_clipped_stats(img)[2])
    pix_scale = get_pixel_scale_from_header(header, WCS(header))

    # Background RMS for the source finder
    # Image with local background subtracted
    if 'subtract_bkg' in steps and not IS_BLANK:
        _, _, bkg_rms, _ = subtract_bkg(image_path=image_file, gal=gal, band=rband, out_dir=phot_local['out_dir'],
                                        **params['bkg_subtract'])
    else:
        bkg_rms = sigma_clipped_stats(img)[2]#np.nanstd(img)

    try:
        sources = run_source_finder(img=img, gal=gal, band=rband, header=header, bkg_rms=bkg_rms,
                                    **params['source_find'], **phot_conf, **phot_local)
    # blank images might find no sources - this will deal with that
    except TypeError:          
        sources = None
    if sources is None or len(sources) == 0:
        print(f'{band}: no sources found in {image_file}')
        colnames = ['id', 'x_center', 'y_center', 
                    'aperture_sum', 'aperture_sum_err', 
                    'aperture_min', 'aperture_flux', 
                    'bkg_median', 'bkg_flux', 'finder_peak', 
                    'finder_centroid_fail', 'ra', 'dec', 
                    'aperture_sum_abmag', 'aperture_sum_abmag_apcorr', 
                    'aperture_flux_apcorr', 'aperture_flux_abmag_apcorr', 
                    'bkg_err', 'poisson_err', 'total_err', 
                    'total_SNR', 'poisson_SNR', 'bkg_SNR']
        Table(names=colnames).write(cat_path, overwrite=True)   # empty catalogue with correct colnames
        return

    # Do the aperture correction
    apcorr_method = params['apcorr']['apcorr_method'] if 'apcorr' in steps else None
    _, catalog = compute_photometry(data=img, err=err, header=header, gal=gal, band=rband,
                                    radius=aperture_radius_pix(band, pix_scale), sources=sources,
                                    apcorr_method=apcorr_method, phot_cat_filename=Path(cat_path).name,
                                    apcorr_params=params['apcorr'],
                                    **phot_conf, **params['photometry'], **phot_local)
    catalog.write(cat_path, overwrite=True)
    print(f'{band}: {len(catalog)} sources in {cat_path}')



def plot_new_detections(raw, data, orig, phot, inj, radius_pix, min_snr, scale, path):
    """Left: detections before injection. 
    Middle: new detections after injection. 
    right: zoom on the middle panel."""
    # New detections: no detection of the before-image within radius_pix
    if len(orig) > 0:
        dist, _ = cKDTree(np.c_[orig['x_center'], orig['y_center']]).query(
            np.c_[phot['x_center'], phot['y_center']], distance_upper_bound=radius_pix)
        new = phot[~np.isfinite(dist)]
    else:
        new = phot

    norm = ImageNormalize(vmin=np.nanpercentile(data, 0.01), vmax=np.nanpercentile(data, 99.99))
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    panels = [(raw, orig, f'Before injection: {len(orig)} detections'),
              (data, new, f'After injection: {len(new)} new detections'),
              (data, new, 'Zoom')]
    panel_number = 0
    for a, (img, cat, title) in zip(ax, panels):
        marker_size = 60 if panel_number == 2 else 15
        a.imshow(img, origin='lower', cmap='gray_r', norm=norm)
        above = np.asarray(cat['total_SNR'] >= min_snr) if min_snr is not None else np.ones(len(cat), bool)
        a.scatter(cat['x_center'][above], cat['y_center'][above], s=marker_size * 1.4, fc='none', ec='tab:red', lw=1,
                  label=f'SNR >= {min_snr} ({above.sum()})')
        a.scatter(cat['x_center'][~above], cat['y_center'][~above], s=marker_size, fc='none', ec='0.5', lw=0.8,
                  label=f'SNR < {min_snr} ({(~above).sum()})')
        a.set_title(title)
        a.legend(loc='upper right', fontsize=8)
        panel_number += 1
    for a in ax[1:]:
        a.scatter(inj['x_center'], inj['y_center'], marker='+', s=20, c='tab:cyan', lw=0.8)

    ny, nx = data.shape
    half = ZOOM_HALF_ARCSEC / scale
    ax[2].set(xlim=(nx / 2 - half, nx / 2 + half), ylim=(ny / 2 - half, ny / 2 + half))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_recovered_properties(inj, path, title='', columns=('mass', 'age', 'metallicity', 'attenuation'),
                              log_columns=('mass', 'age'), nbins=25):
    """
    Histograms of cluster properties, all injected clusters vs the recovered ones.
    inj: injected catalogue with a 'status' column (e.g. the recovery_<galaxy>_<band>_<type>.fits table);
    a cluster counts as recovered where status == 'recovered'.
    Columns in log_columns plotted in log10.
    """
    recovered = np.asarray(inj['status'] == 'recovered')
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.ravel(), columns):
        x = np.asarray(inj[col], float)
        if col in log_columns:
            with np.errstate(divide='ignore', invalid='ignore'):
                x = np.log10(x)
        good = np.isfinite(x)

        # Bin edges, shared by both hists
        values = np.unique(x[good])
        if len(values) <= 10:                    
            step = np.diff(values).min() if len(values) > 1 else max(abs(values[0]) * 0.1, 0.1)
            bins = np.concatenate([[values[0] - step / 2], (values[:-1] + values[1:]) / 2,
                                   [values[-1] + step / 2]])
        else:
            bins = np.linspace(values.min(), values.max(), nbins + 1)

        ax.hist(x[good], bins=bins, histtype='step', lw=1.5, color='0.4',
                label=f'Injected ({good.sum()})')
        ax.hist(x[good & recovered], bins=bins, histtype='step', lw=1.5, color='tab:red',
                label=f'Recovered ({(good & recovered).sum()})')
        ax.set_xlabel(f'log {col}' if col in log_columns else col)
        ax.set_ylabel('Number')
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def recovery_table(injs, band='all'):
    """Injected clusters with their recovery status, for one band (e.g. 'F200W'), or for 'all' bands:
    then a cluster counts as recovered only if it wasevery band."""
    if band != 'all':
        return injs[band]
    table = next(iter(injs.values())).copy()     # same clusters, same order in every band
    table['status'] = np.where(np.all([t['status'] == 'recovered' for t in injs.values()], axis=0),
                               'recovered', 'missed')
    return table

# ----------------------------------------------------------------------------------------------
# ---------------- Per band photometry, matching, recovery, flux comparison ----------------
# ----------------------------------------------------------------------------------------------

recovered, curves = {}, {}
injs = {}  
for b in bands:
    fill = dict(band=b, band_lower=b.lower())
    original_image = IMAGE_FILE.format(**fill)
    injected_image, inj_path = output_paths(original_image, b, source_type, OUT_DIR)
    orig_cat, phot_cat = phot_cat_path(original_image, b), phot_cat_path(injected_image, b)

    # Photometry before and after injection (or read the existing catalogues)
    if RUN_PHOT_ORIGINAL:
        run_photometry(original_image, b, orig_cat)
    if RUN_PHOT_INJECTED:
        run_photometry(injected_image, b, phot_cat)
    orig, phot = read_phot(orig_cat), read_phot(phot_cat)

    inj = Table.read(inj_path)
    data, header = fits.getdata(injected_image, HDU, header=True)
    raw = fits.getdata(original_image, HDU)
    scale = get_pixel_scale_from_header(header, WCS(header))
    tag = f'{GALAXY}_{b}_{source_type}'

    # Detections before and after injection, then the SNR cut on both catalogues
    plot_new_detections(raw, data, orig, phot, inj, MATCH_RADIUS_ARCSEC / scale, MIN_SNR, scale,
                        OUT_DIR / f'qa_new_detections_{tag}.png')
    if MIN_SNR is not None:
        print(f"{b}: SNR >= {MIN_SNR} keeps {np.sum(orig['total_SNR'] >= MIN_SNR)} / {len(orig)} detections "
              f"before and {np.sum(phot['total_SNR'] >= MIN_SNR)} / {len(phot)} after injection")
        orig, phot = orig[orig['total_SNR'] >= MIN_SNR], phot[phot['total_SNR'] >= MIN_SNR]

    # Extra constraints to be classes as 'recovered'
    # a new detection at the injected position with the right flux
    m, inj['status'] = match_to_injected(inj, phot, orig, MATCH_RADIUS_ARCSEC / scale, MAX_DMAG)
    found = inj['status'] == 'recovered'
    recovered[b] = m
    injs[b] = inj 
    inj.write(OUT_DIR / f'recovery_{tag}.fits', overwrite=True)   # injected catalogue + status of each fake
    curves[b] = completeness_curve(ab_mag(inj['FLUX_uJy']), found)
    mag_50 = curves[b][3]
    counts = ', '.join(f"{s}: {np.sum(inj['status'] == s)}" for s in ('recovered', 'no new detection', 'flux mismatch'))
    print(f"{b}: {len(inj)} injected -> {counts}; "
          f"50% completeness at {mag_50:.2f} AB mag = {10**((23.9 - mag_50) / 2.5):.4g} uJy")

    # Flux recovery of the recovered fakes
    if len(m) < 2:
        print(f'{b}: too few recovered sources for the flux plots')
        continue
    res = np.asarray(m[FLUX_APCORR] - m['FLUX_uJy'] * 1e-3)
    outliers = m[np.abs(res) > OUTLIER_SIGMA * np.nanstd(res)]
    plot_flux_comparison(m, OUT_DIR / f'injected_recovered_flux_comparison_{tag}.png')
    plot_mosaic(data, inj, m, outliers, scale, OUT_DIR / f'ast_recover_matched_sources_{tag}.png')
    plot_cutouts(m, res, data, raw, aperture_radius_pix(b, scale), CUTOUT_ARCSEC / scale,
                 OUT_DIR / f'qa_cutouts_{tag}.png')
    # plot_snr(m, OUT_DIR / f'qa_flux_vs_snr_{tag}.png')
    plot_residual_vs_distance(m, res, data.shape, scale, OUT_DIR / f'qa_residual_vs_distance_{tag}.png')
    
    # ploting the actual properties of the recovered clusters
    PROPERTY_BAND = 'all'          # a band name, e.g. 'F200W', or 'all'
    plot_recovered_properties(recovery_table(injs, PROPERTY_BAND),
                            OUT_DIR / f'recovered_properties_{GALAXY}_{PROPERTY_BAND}.png',
                            title=f'{GALAXY}: recovered in {PROPERTY_BAND} band(s)')

# ---------------- Completeness of all bands ----------------
fig, ax = plt.subplots(figsize=(7, 4))
for b, (centres, frac, k, mag_50) in curves.items():
    line, = ax.plot(centres, frac, 'o', label=f'{b} (50% at {mag_50:.2f})')
    x = np.linspace(centres.min(), centres.max(), 200)
    ax.plot(x, _logistic(x, k, mag_50), color=line.get_color())
    ax.axvline(mag_50, color=line.get_color(), ls=':', lw=1)
ax.set(xlabel='Injected magnitude (AB)', ylabel='Recovered fraction', ylim=(-0.05, 1.05))
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / f'completeness_{GALAXY}_{source_type}.png', dpi=150)
plt.close(fig)

# ---------------- Multi-band: recovered vs injected colour of sources recovered in both bands ----------------
if len(bands) > 1 and all(len(recovered[b]) > 0 for b in bands[:2]):
    b0, b1 = bands[:2]
    both = join(recovered[b0], recovered[b1], keys='ID', table_names=[b0, b1])
    inj_colour = ab_mag(both[f'FLUX_uJy_{b0}']) - ab_mag(both[f'FLUX_uJy_{b1}'])
    meas_colour = ab_mag(both[f'{FLUX_APCORR}_{b0}'] * 1e3) - ab_mag(both[f'{FLUX_APCORR}_{b1}'] * 1e3)
    inj_mag0 = ab_mag(both[f'FLUX_uJy_{b0}'])
    print(f"{len(both)} sources recovered in both {b0} and {b1}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sc = ax[0].scatter(inj_colour, meas_colour, c=inj_mag0, s=10, cmap='viridis_r')
    lims = [np.nanmin(inj_colour), np.nanmax(inj_colour)]
    ax[0].plot(lims, lims, 'r--', lw=1.5)
    ax[0].set(xlabel=f'Injected {b0} - {b1} (AB mag)', ylabel=f'Measured {b0} - {b1} (AB mag)')
    fig.colorbar(sc, ax=ax[0], label=f'Injected {b0} (AB mag)')
    ax[1].scatter(inj_mag0, meas_colour - inj_colour, s=10, c='tab:blue', alpha=0.7)
    ax[1].axhline(0, color='r', ls='--', lw=1.5)
    ax[1].set(xlabel=f'Injected {b0} (AB mag)', ylabel='Measured - injected colour (mag)')
    fig.tight_layout()
    fig.savefig(OUT_DIR / f'colour_recovery_{GALAXY}_{b0}_{b1}_{source_type}.png', dpi=150)
    plt.close(fig)

print('Recovery figures saved in', OUT_DIR)