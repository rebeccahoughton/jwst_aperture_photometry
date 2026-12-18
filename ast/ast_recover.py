"""
Functions to compare photometry of injected images with the injected sources (used by run_and_recover.py).

A fake counts as RECOVERED only if it is a NEW detection (no source of the photometry of the image before
injection within the match radius) at the injected position, with a flux close to the injected flux.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import astropy.units as u
from astropy.table import Table, hstack
from astropy.visualization import ImageNormalize
from astropy.nddata import Cutout2D
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit

from ast_inject import _logistic

# Photometry catalogue columns (rphot): positions in 0-based pixels of the measured image, fluxes in any
# flux unit (converted to mJy by read_phot; a column without a unit is assumed to be in mJy)
X, Y = 'x_center', 'y_center'
FLUX, FLUX_APCORR, FLUX_ERR, SNR = 'aperture_flux', 'aperture_flux_apcorr', 'total_err', 'total_SNR'

# Plot settings
CIRCLE_RADIUS_ARCSEC = 0.3     # plot markers
ZOOM_HALF_ARCSEC = 4.0         # half-width of the zoomed mosaic panel


def read_phot(path):
    """Read a photometry catalogue, with the flux columns as plain numbers in mJy."""
    tab = Table.read(path)
    for col in (FLUX, FLUX_APCORR, FLUX_ERR):
        if tab[col].unit is not None:
            tab[col] = u.Quantity(tab[col]).to_value(u.mJy)
    return tab


def ab_mag(flux_ujy):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 23.9 - 2.5 * np.log10(np.asarray(flux_ujy, float))   # NaN for flux <= 0


def is_new(phot, orig, radius_pix):
    """True for each detection with no source of the original (pre-injection) catalogue within radius_pix,
    i.e. it was not there before the fakes were added."""
    if orig is None or len(orig) == 0:
        return np.ones(len(phot), bool)
    dist, _ = cKDTree(np.c_[orig[X], orig[Y]]).query(np.c_[phot[X], phot[Y]], distance_upper_bound=radius_pix)
    return ~np.isfinite(dist)


def match_to_injected(inj, phot, orig, radius_pix, max_dmag):
    """
    Decide for each injected source whether it was recovered (all positions in the same band's pixels).
      1. Only NEW detections can be a fake: detections that match an original source are what was already there.
      2. Each fake takes the nearest new detection within radius_pix.
      3. A detection can only be one fake: if several fakes take the same one, the closest keeps it.
      4. The measured flux must be within max_dmag magnitudes of the injected flux (rejects fakes that only
         'match' a blend or an unrelated new detection).
    Returns the matched table (recovered fakes + their detections; shared column names get _inj / _phot)
    and a status per injected source: 'recovered', 'no new detection' or 'flux mismatch'.
    """
    new = np.where(is_new(phot, orig, radius_pix))[0]          # row numbers of the new detections in phot
    status = np.full(len(inj), 'no new detection', dtype='U16')
    if len(new) == 0:
        return hstack([inj[:0], phot[:0]], table_names=['inj', 'phot']), status

    # 2. Nearest new detection of each fake (dist = inf if none within the radius)
    dist, k = cKDTree(np.c_[phot[X][new], phot[Y][new]]).query(np.c_[inj['x_center'], inj['y_center']],
                                                                distance_upper_bound=radius_pix)
    found = np.isfinite(dist)

    # 3. One fake per detection: go through the pairs from closest to widest, first come first served
    taken = set()
    for i in np.argsort(dist):
        if found[i]:
            if k[i] in taken:
                found[i] = False
            else:
                taken.add(k[i])

    # 4. Flux check on the remaining pairs
    rows = new[k[found]]                                         # detection of each found fake, in phot
    if max_dmag is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            dmag = -2.5 * np.log10(phot[FLUX_APCORR][rows] * 1e3 / inj['FLUX_uJy'][found])   # NaN if flux <= 0
        flux_ok = np.abs(dmag) <= max_dmag
        status[np.where(found)[0][~flux_ok]] = 'flux mismatch'
        found[np.where(found)[0][~flux_ok]] = False
        rows = rows[flux_ok]
    status[found] = 'recovered'

    matched = hstack([inj[found], phot[rows]], table_names=['inj', 'phot'])
    matched['match_dist_pix'] = dist[found]
    return matched, status


def plot_flux_comparison(m, path):
    """Measured vs injected flux, without and with aperture correction: faint end, all, residuals."""
    inj_mjy = m['FLUX_uJy'] * 1e-3
    faint = np.percentile(inj_mjy, 50)                 # top row zooms on the fainter half
    zoom = (0.5 * np.min(inj_mjy), faint)
    fig, ax = plt.subplots(3, 2, figsize=(12, 12), gridspec_kw={'height_ratios': [1, 0.8, 0.4]})
    for j, (col, colour, title) in enumerate([(FLUX, 'tab:blue', 'without'), (FLUX_APCORR, 'tab:orange', 'with')]):
        res = m[col] - inj_mjy #/ m[FLUX_ERR]
        sigma = np.nanstd(res)
        ax[0, j].errorbar(inj_mjy, m[col], yerr=m[FLUX_ERR], fmt='o', ms=5, alpha=0.7,
                          ecolor=colour, mec='k', mfc=colour)
        ax[0, j].set(xlim=zoom, ylim=zoom, title=f'Aperture flux {title} aperture correction')
        ax[1, j].scatter(inj_mjy, m[col], s=15, alpha=0.7, edgecolor='k', facecolor=colour)
        ax[1, j].add_patch(Rectangle((zoom[0], zoom[0]), np.ptp(zoom), np.ptp(zoom),
                                     lw=1, ec='k', fc='none', ls='--'))   # area of the top panel
        for a in ax[:2, j]:                           # 1:1 line
            lims = [min(a.get_xlim()[0], a.get_ylim()[0]), max(a.get_xlim()[1], a.get_ylim()[1])]
            a.plot(lims, lims, 'r--', alpha=0.75, zorder=0, lw=2)
        ax[2, j].scatter(inj_mjy, res, s=15, alpha=0.7, edgecolor='k', facecolor=colour)
        ax[2, j].axhline(0, color='r', ls='--', lw=1.5, zorder=-1)
        for n, c in [(1, 'grey'), (3, 'lightgrey')]:
            for sign in (1, -1):
                ax[2, j].axhline(sign * n * sigma, color=c, ls='--', lw=1.5, zorder=-1)
        ax[2, j].set_ylabel('Measured - injected (mJy)')
        # Set the axes to log scale if the fluxes span more than 2 orders of magnitude (otherwise the faint end is too compressed)
        if np.nanmax(inj_mjy) / np.nanmin(inj_mjy) > 100:
            for a in ax[1:2, j]:
                a.set_xscale('log')
                a.set_yscale('log')
        for a in ax[1:, j]:
            a.set_xlabel('Injected flux (mJy)')
    for a in ax[:2, 0]:
        a.set_ylabel('Photometry flux (mJy)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mosaic(data, inj, m, outliers, scale, path):
    """All injected (squares), matched (red) and outliers (cyan) on the image, full and zoomed."""
    norm = ImageNormalize(vmin=np.nanpercentile(data, 5), vmax=np.nanpercentile(data, 99.99))
    r = CIRCLE_RADIUS_ARCSEC / scale
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    for a in ax:
        a.imshow(data, origin='lower', cmap='gray_r', norm=norm)
        a.scatter(inj['x_center'], inj['y_center'], marker='s', s=40, ec='magenta', fc='none')
        for x, y in zip(m['x_center_inj'], m['y_center_inj']):
            a.add_patch(Circle((x, y), r, fill=False, ec='tab:red', lw=1))
        for x, y in zip(outliers['x_center_inj'], outliers['y_center_inj']):
            a.add_patch(Circle((x, y), 1.2 * r, fill=False, ec='cyan', lw=1.5))
    ny, nx = data.shape
    half = ZOOM_HALF_ARCSEC / scale
    ax[1].set(xlim=(nx / 2 - half, nx / 2 + half), ylim=(ny / 2 - half, ny / 2 + half))
    ax[0].set_title('Injected (squares), matched (red), outliers (cyan)')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cutouts(m, res, data, raw, aperture_pix, size_pix, path):
    """Cutouts with and without the fakes for the 5 largest and 5 smallest |residuals|."""
    order = np.argsort(np.abs(res))
    n = min(5, len(m))
    groups = {'largest': order[::-1][:n], 'smallest': order[:n]}
    fig, ax = plt.subplots(4, n, figsize=(2.4 * n, 10), squeeze=False)
    for g, (label, idx) in enumerate(groups.items()):
        for k, i in enumerate(idx):
            pos = (m['x_center_inj'][i], m['y_center_inj'][i])
            cut = Cutout2D(data, pos, size_pix, mode='partial')
            raw_cut = Cutout2D(raw, pos, size_pix, mode='partial')
            norm = ImageNormalize(vmin=np.nanpercentile(cut.data, 5), vmax=np.nanpercentile(cut.data, 99.99))
            for row, img in ((2 * g, cut.data), (2 * g + 1, raw_cut.data)):
                ax[row, k].imshow(img, origin='lower', cmap='gray_r', norm=norm)
                ax[row, k].add_patch(Circle(cut.position_cutout, aperture_pix, fill=False, ec='red', lw=1.5))
                ax[row, k].set(xticks=[], yticks=[])
            ax[2 * g, k].set_title(f'{label}: {res[i]:.3g} mJy', fontsize=8)
        ax[2 * g, 0].set_ylabel('with fakes')
        ax[2 * g + 1, 0].set_ylabel('without fakes')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_snr(m, path):
    inj_mjy = m['FLUX_uJy'] * 1e-3
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(inj_mjy, m[FLUX_APCORR], c=m[SNR], s=20, alpha=0.7, edgecolor='k', cmap='viridis')
    lims = [np.nanmin(inj_mjy), np.nanmax(inj_mjy)]
    ax.plot(lims, lims, 'r--', lw=1.5, alpha=0.7)
    ax.set(xlabel='Injected flux (mJy)', ylabel='Measured flux, aperture corrected (mJy)')
    fig.colorbar(sc, label='Total SNR')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residual_vs_distance(m, res, shape, scale, path):
    """Fractional residual vs distance from the image centre (edge or position-dependent effects)."""
    ny, nx = shape
    dist = np.hypot(m['x_center_inj'] - nx / 2, m['y_center_inj'] - ny / 2) * scale
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(dist, res / (m['FLUX_uJy'] * 1e-3), s=30, alpha=0.7, edgecolor='k', facecolor='tab:blue')
    ax.axhline(0, color='r', ls='--', lw=1)
    ax.set(xlabel='Distance from image centre (arcsec)', ylabel='(Measured - injected) / injected', ylim=(-1, 2))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def completeness_curve(mag, recovered, nbins=15):
    """Recovered fraction in bins of injected magnitude, and a logistic fit: returns centres, fraction, mag_50."""
    bins = np.linspace(np.nanmin(mag), np.nanmax(mag), nbins + 1)
    n_all, _ = np.histogram(mag, bins)
    n_rec, _ = np.histogram(mag[recovered], bins)
    centres, ok = (bins[:-1] + bins[1:]) / 2, n_all > 0
    frac = np.where(ok, n_rec / np.maximum(n_all, 1), np.nan)
    try:
        (b, mag_50), _ = curve_fit(_logistic, centres[ok], frac[ok], p0=[-2.0, np.median(mag)])
    except RuntimeError:
        b, mag_50 = np.nan, np.nan
    return centres, frac, b, mag_50
