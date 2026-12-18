import tomllib
from pathlib import Path

import numpy as np
import scipy.ndimage as nd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astropy.visualization import ImageNormalize, LogStretch
from sys import exit

from ast_inject import load_config, inject_sources_synthetic, output_paths, get_pixel_scale_from_header, mjy_to_image_units
from ast_inject import load_cluster_table, find_band_column
from ast_background import make_blank_image

# Name of the config file
CONFIG = 'act_config.toml'
LOCAL = 'act_local.toml'
RUN_INJECTION = True #TODO: this needs to go in config

# Load parameters from the config files
kwargs = load_config(CONFIG)                 # [parameters.*]: arguments for inject_sources
with open(CONFIG, 'rb') as f:
    cfg = tomllib.load(f)
blank = cfg['blank']                         # [blank]: settings for the blank images
GALAXY, PROJ = cfg['target']['galaxy'], cfg['target']['proj']
# Local file for the paths 
with open(LOCAL, 'rb') as f:
    paths = tomllib.load(f)

# Paths and files 
names = dict(base_dir=paths['base_dir'], ast_dir=paths['ast_dir'], galaxy=GALAXY.lower(), proj=PROJ,
             band='{band}', band_lower='{band_lower}')
FITS_FILE = paths['fits_file'].format(**names)

# Check PSF files exist
PSF_FILE = paths['psf_file'].format(**names)
for band in kwargs['bands']:
    psf_path = PSF_FILE.format(band=band, band_lower=band.lower())
    if not Path(psf_path).is_file():
        raise FileNotFoundError(f"PSF file {psf_path} does not exist")

OUT_DIR = Path(paths['out_dir'])
# Check that the output directory exists and is writable
if not OUT_DIR.is_dir():
    raise FileNotFoundError(f"Output directory {OUT_DIR} does not exist")
BLANK_FILE = str(OUT_DIR / f"blank_{{band}}_mode{blank['mode']}.fits")

# TODO: option to have this run better without making a blank image
# At the moment 'BLANK_FILE" needs to be replaced with FITS_FILE to
# get this to run on real data, I think. 
if RUN_INJECTION:
    # Make one blank image per band
    for i, band in enumerate(kwargs['bands']):
        fill = dict(band=band, band_lower=band.lower())
        make_blank_image(BLANK_FILE.format(**fill),
                        nx=blank['nx'], ny=blank['ny'],
                        pixel_scale_arcsec=blank['pixel_scale'][band],
                        mode=blank['mode'], noise_sigma=blank['noise_sigma'], sky=blank['sky'],
                        file=FITS_FILE.format(**fill),
                        ra=blank['ra'], dec=blank['dec'], seed=blank['seed'] + i)

    # Inject the same clusters into every band
    result = inject_sources_synthetic(**kwargs, image_file=BLANK_FILE, psf_file=PSF_FILE, output_dir=OUT_DIR)
else:
     # Existing outputs of an earlier run with the same config
    result = {}
    for band in kwargs['bands']:
        image, catalog = output_paths(BLANK_FILE.format(band=band, band_lower=band.lower()), band,
                                      kwargs['source_type'], OUT_DIR)
        for p in (image, catalog):
            if not p.is_file():
                raise FileNotFoundError(f"{p} not found: run with RUN_INJECTION = True first")
        result[band] = {"output_fits_file": str(image), "output_catalog_file": str(catalog)}


# -------------------------- Plotting ----------------------------
# TODO: check that this is in the config file and if so remove the hard coding
CIRCLE_RADIUS_ARCSEC = 0.3     # marker radius, the same on the sky in every band
ZOOM_HALF_ARCSEC = 4.0         # half-width of the zoom panel
bands, source_type = kwargs['bands'], kwargs['source_type']
tag = f"{GALAXY}_{source_type}_{kwargs.get('cluster_profile', '')}_mode{blank['mode']}"
cats = {b: Table.read(result[b]['output_catalog_file']) for b in bands}
ref = cats[bands[0]]           # same sources in every band; only positions and fluxes differ


def ab_mag(flux_ujy):
    return 23.9 - 2.5 * np.log10(flux_ujy)


# Original and injected image of each band (one row per band), zoom centred on the same sky position
ref_header = fits.getheader(BLANK_FILE.format(band=bands[0], band_lower=bands[0].lower()), kwargs['hdu'])
zoom_centre = WCS(ref_header).all_pix2world(ref_header['NAXIS1'] / 2, ref_header['NAXIS2'] / 2, 0)

fig, axes = plt.subplots(len(bands), 3, figsize=(15, 5 * len(bands)), squeeze=False)
for row, b in zip(axes, bands):
    data = fits.getdata(BLANK_FILE.format(band=b, band_lower=b.lower()), kwargs['hdu'])
    injected, header = fits.getdata(result[b]['output_fits_file'], header=True)
    wcs = WCS(header)
    scale = get_pixel_scale_from_header(header, wcs)
    cat = cats[b]

    # One common stretch for all panels so the difference is visible
    norm = ImageNormalize(vmin=np.nanpercentile(injected, 0.01), vmax=np.nanpercentile(injected, 99.99),
                          stretch=LogStretch())
    titles = (f'{b}: original', f'{b}: {len(cat)} injected {source_type} sources', f'{b}: zoom in')
    for ax, img, title in zip(row, (data, injected, injected), titles):
        ax.imshow(img, origin='lower', cmap='gray_r', norm=norm)
        ax.set_title(title)
        ax.set_xlabel('x (pix)')
    row[0].set_ylabel('y (pix)')
    for ax in row[1:]:
        for x, y in zip(cat['x_center'], cat['y_center']):
            ax.add_patch(Circle((x, y), CIRCLE_RADIUS_ARCSEC / scale, fill=False, ec='tab:red', lw=1))
    xc, yc = wcs.all_world2pix(*zoom_centre, 0)
    half = ZOOM_HALF_ARCSEC / scale
    row[2].set_xlim(xc - half, xc + half)
    row[2].set_ylim(yc - half, yc + half)

    # Check: total flux added to the image equals the total catalogue flux
    if data.shape == injected.shape:
        pix_area_sr = header.get('PIXAR_SR', (scale * np.pi / 180 / 3600) ** 2)
        added_ujy = np.nansum(injected - data) / mjy_to_image_units(header, pix_area_sr, header.get('PHOTFNU')) * 1e3
        print(f"{b}: flux added to image / catalogue flux = {added_ujy / np.sum(cat['FLUX_uJy']):.4f}")
fig.tight_layout()
fig.savefig(OUT_DIR / f'injection_example_{tag}.png', dpi=150)

# Intrinsic effective radius in pc (the same in every band)
# TODO: this comes from the FWHM of the chosen profile (I think?)
# TODO: maybe better to define this as R_eff in the config
if source_type == 'cluster':
    r_eff_pc = kwargs['distance_mpc'] * 1e6 * ref['R_EFF_ARCSEC'] / 206265
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(r_eff_pc, bins=20)
    ax.set_xlabel('Intrinsic effective radius (pc)')
    ax.set_ylabel('Number')
    fig.tight_layout()
    fig.savefig(OUT_DIR / f'reff_hist_{tag}.png', dpi=150)


def density_contours(ax, x, y, fractions=(0.5, 0.9, 0.99), bins=40):
    """Contours enclosing the given fractions of the points (x, y), from a lightly smoothed 2D histogram."""
    good = np.isfinite(x) & np.isfinite(y)
    H, xe, ye = np.histogram2d(x[good], y[good], bins=bins)
    H = nd.gaussian_filter(H, 1)
    h = np.sort(H.ravel())[::-1]
    levels = np.unique([h[np.searchsorted(np.cumsum(h) / h.sum(), f)] for f in fractions])
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    ax.contour(xc, yc, H.T, levels=levels, colors='0.4', linewidths=1)


# Synthetic clusters only - sampled age mass plane and colour magnitude diagram, on top of
# contours of the whole synthetic table (enclosing 50, 90, 99%) to check sampling is representative
if kwargs['flux_source'] == 'synthetic' and len(bands) > 1:
    b0, b1 = bands[:2]
    mags = {b: ab_mag(cats[b]['FLUX_uJy']) for b in (b0, b1)}

    # Whole table, scaled to the galaxy distance exactly as in the injection
    table = load_cluster_table(kwargs['cluster_tables'])
    scale = kwargs['cluster_flux_to_mjy'] * (10.0 / kwargs['distance_mpc'])**2 * 1e3   # -> uJy
    with np.errstate(divide='ignore', invalid='ignore'):
        table_mags = {b: ab_mag(np.asarray(table[find_band_column(table, b)], float) * scale) for b in (b0, b1)}
        table_age, table_mass = np.log10(np.asarray(table['age'], float)), np.log10(np.asarray(table['mass'], float))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    density_contours(axes[0], table_age, table_mass)
    sc = axes[0].scatter(np.log10(ref['age']), np.log10(ref['mass']), c=mags[b0], s=5, cmap='viridis_r')
    fig.colorbar(sc, ax=axes[0], label=f'{b0} (AB mag)')
    axes[0].set_xlabel('log age')
    axes[0].set_ylabel('log mass')
    density_contours(axes[1], table_mags[b0] - table_mags[b1], table_mags[b0])
    sc = axes[1].scatter(mags[b0] - mags[b1], mags[b0], c=np.log10(ref['age']), s=5, cmap='plasma')
    fig.colorbar(sc, ax=axes[1], label='log age')
    axes[1].invert_yaxis()
    axes[0].set_title(f'Injected (points, N={len(ref)}) vs. synthetic table (contours)')
    axes[1].set_xlabel(f'{b0} - {b1} (AB mag)')
    axes[1].set_ylabel(f'{b0} (AB mag)')
    fig.tight_layout()
    fig.savefig(OUT_DIR / f'age_mass_cmd_{tag}.png', dpi=150)

print('QA figures saved in', OUT_DIR)