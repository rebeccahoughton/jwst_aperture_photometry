"""
Script for injecting artificial sources (point sources or Moffat/King/Gaussian-profile clusters) into a FITS image.
Contains some functions adapted from from Hassani+ https://github.com/hamidnpc/Neloura/.
Changes include (a) option to generate Moffat profile clusters, (b) convolve clusters with PSF, 
(c) inject sources following the light profile of the data,
"""

from pathlib import Path
import sys
import tomllib
import numpy as np
import matplotlib.pyplot as plt
import scipy.ndimage as nd
import astropy.units as u
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.table import Table, hstack
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import zoom
from scipy.signal import fftconvolve
from scipy.optimize import curve_fit
from datetime import datetime
from sys import exit
from scipy.optimize import brentq

# Import from src/rphot/io
# def get_file(wdir, version, project, galaxy, ptype, filter):

# FWHM from STSCI 'empirical' PSF - can replace with our
# own values when they're ready. 
# Can load these from the filter_data.csv table\
jwst_filters = {'F150W':{'FWHM':0.050},
                'F164N':{'FWHM':0.056},
                'F187N':{'FWHM':0.064},
                'F200W':{'FWHM':0.066},
                'F212N':{'FWHM':0.072},
                'F277W' :{'FWHM':0.092},
                'F300M':{'FWHM':0.100},
                'F335M':{'FWHM':0.111},
                'F360M':{'FWHM':0.120},
                'F405N':{'FWHM':0.136},
                'F444W':{'FWHM':0.145},
                'F770M':{'FWHM':0.250},
                'F1000W':{'FWHM':0.32},
                'F1130W':{'FWHM':0.36},
                'F2100W':{'FWHM':0.67}}

# from MJy/sr to_uJy
fluxfac = 1e12 


def _find_column_case_insensitive(table, candidates):
    lower_map = {c.lower(): c for c in table.colnames}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _get_flux_column(table, preferred=None):
    if preferred and preferred in table.colnames:
        return preferred
    if preferred:
        # try case-insensitive
        for col in table.colnames:
            if col.lower() == preferred.lower():
                return col
    # common defaults
    for cand in ['FLUX', 'flux', 'F2100W', 'F1000W', 'F1130W']:
        if cand in table.colnames:
            return cand
    # heuristic: first column that contains 'flux'
    for col in table.colnames:
        if 'flux' in col.lower():
            return col
    return None


def _logistic(x, b, c):
    return 1.0 / (1.0 + np.exp(-b * (x - c)))


# ----------------- Reading from data files -----------------
def load_config(config_file):  ###
    """Read [parameters.*] from the TOML config and flatten the sections into keyword arguments for inject_sources."""  ###
    # Open the file
    with open(config_file, 'rb') as f:
        sections = tomllib.load(f)['parameters']
    # Unpack the kwargs in a dictionary
    kwargs = {}  ###
    for name, section in sections.items():
        for key, value in section.items():
            if key in kwargs:
                raise ValueError(f"'{key}' is set in more than one section (again in [parameters.{name}])")
            kwargs[key] = value
    return kwargs


def get_pixel_scale_from_header(header, wcs=None):
    """
    Robustly determines pixel scale from FITS header in arcsec/pixel.
    Tries WCS first, then falls back to common keywords, checking units.
    """
    if wcs and wcs.has_celestial:
        try:
            scales = proj_plane_pixel_scales(wcs)
            return np.mean(scales) * 3600
        except Exception:
            pass  # WCS lookup failed, try keywords
    # Case-insensitive check for all known keyword variants
    header_keys_upper = {k.strip().upper(): k for k in header}
    # Check for CDELT or CD matrix keys
    for key in ['CDELT1', 'CD1_1']:
        if key in header_keys_upper:
            original_key = header_keys_upper[key]
            cdelt = abs(header[original_key])
            unit_key = 'CUNIT1'
            unit = header.get(unit_key, 'deg').lower()

            if 'deg' in unit:
                return cdelt * 3600
            elif 'arcsec' in unit:
                return cdelt
            elif 'arcmin' in unit:
                return cdelt * 60
            else:
                return cdelt * 3600
    # Adding JWST mosaic keywords
    if 'PIXAR_A2' in header_keys_upper:
        return np.sqrt(header[header_keys_upper['PIXAR_A2']])
    if 'PIXAR_SR' in header_keys_upper:
        sr = header[header_keys_upper['PIXAR_SR']]
        return np.sqrt(sr) * (180 / np.pi) * 3600  # sr -> arcsec/pix
    # Fallback to PIXSCALE keywords
    for key in ['PIXSCALE', 'PIXSCAL1', 'PIXELSCL']:
        if key in header_keys_upper:
            original_key = header_keys_upper[key]
            return header[original_key]
    raise ValueError("Could not determine pixel scale. No WCS, CDELT, or PIXSCALE keywords found.")


def mjy_to_image_units_old(header, pix_area_sr, photfnu=None):  
    """Factor converting a total flux in mJy to image units summed over a stamp."""  
    bunit = str(header.get('BUNIT', 'MJy/sr')).strip()  
    if bunit.replace(' ', '') == 'MJy/sr':  
        return 1e-9 / pix_area_sr  # mJy -> MJy, spread over one pixel's solid angle  
    if 'ELECTRON' in bunit.upper():  
        if photfnu is None: 
            raise ValueError("Image is in electrons/s but no PHOTFNU found; set 'photfnu' for this filter")  
        return 1e-3 / photfnu  # mJy -> Jy -> e-/s  
    raise ValueError(f"Unsupported image units BUNIT='{bunit}' (expected MJy/sr or electrons/s)")  


def mjy_to_image_units(header, pix_area_sr, photfnu=None):  ###
    """Factor converting a total flux in mJy to image units summed over a stamp.  ###
    MJy/sr images (JWST; also assumed if BUNIT is missing) use the pixel area,  ###
    electrons/s images (HST) use PHOTFNU (Jy s / e-)."""  ###
    bunit = str(header.get('BUNIT', 'MJy/sr')).strip()  ###
    if bunit.replace(' ', '') == 'MJy/sr':  ###
        return 1e-9 / pix_area_sr  # mJy -> MJy, spread over one pixel's solid angle  ###
    if 'ELECTRON' in bunit.upper():  ###
        if photfnu is None:  ###
            raise ValueError("Image is in electrons/s but has no PHOTFNU header keyword")  ###
        return 1e-3 / photfnu  # mJy -> Jy -> e-/s  ###
    raise ValueError(f"Unsupported image units BUNIT='{bunit}' (expected MJy/sr or electrons/s)")  ###


def load_band(name, image_file, psf_file, hdu):  ###
    """Read one band's image and PSF into a dict."""  ###
    with fits.open(image_file) as hdul:  ###
        image_data = hdul[hdu].data.astype(np.float32)  ###
        header = hdul[hdu].header  ###
        photfnu = header.get('PHOTFNU', hdul[0].header.get('PHOTFNU'))  ###
    wcs = WCS(header)  ###
    pixel_scale = get_pixel_scale_from_header(header, wcs)  ###
    psf_data, _ = load_psf(psf_file, pixel_scale)  ###
    pix_area_sr = header.get('PIXAR_SR', (pixel_scale * np.pi / 180 / 3600) ** 2)  ###
    # Sky is measured on the image before injection, so earlier fakes don't bias later ones  ###
    finite = image_data[np.isfinite(image_data)]  ###
    return dict(name=name, path=Path(image_file),  ###
                data=image_data, original=image_data.copy(), header=header, wcs=wcs,  ###
                pixel_scale=pixel_scale, psf=psf_data,  ###
                to_image=mjy_to_image_units(header, pix_area_sr, photfnu),  ###
                global_sky=float(np.median(finite)) if finite.size else 0.0,  ###
                global_sky_std=float(np.std(finite)) if finite.size else 0.0)  ###


def output_paths(image_file, band, source_type, output_dir):  ###
    """Output image and catalogue names for one band. The band is added to the name if the image  ###
    name doesn't already contain it (e.g. one blank image used for every band)."""  ###
    stem = Path(image_file).stem  ###
    if band.lower() not in stem.lower():  ###
        stem = f"{stem}_{band}"  ###
    return (Path(output_dir) / f"{stem}_with_fakes_{source_type}.fits",  ###
            Path(output_dir) / f"injected_catalog_{stem}_{source_type}_for_fph.fits")  ###


def load_error_map(mosaic_path, sci_ext='SCI', err_ext='ERR', wht_ext='WHT'):
    """Get image error map."""
    with fits.open(mosaic_path) as hdul:
        header = hdul[sci_ext].header
        data = hdul[sci_ext].data.astype(np.float32)
        wcs = WCS(header)
 
        ext_names = [h.name for h in hdul]
        if err_ext in ext_names:
            err_map = hdul[err_ext].data.astype(np.float32)
        elif wht_ext in ext_names:
            wht = hdul[wht_ext].data.astype(np.float32)
            with np.errstate(divide='ignore', invalid='ignore'):
                err_map = np.where(wht > 0, 1.0 / np.sqrt(wht), np.nan).astype(np.float32)
        else:
            raise ValueError(
                f"No '{err_ext}' or '{wht_ext}' extension found in {mosaic_path}."
            )
 
    # Same fallback as inject_sources
    if 'PIXAR_SR' in header:
        pix_area_sr = float(header['PIXAR_SR'])
    else:
        pixel_scale_arcsec = np.mean(proj_plane_pixel_scales(wcs)) * 3600
        pix_area_sr = (pixel_scale_arcsec * np.pi / 180 / 3600) ** 2
 
    return data, err_map, wcs, header, pix_area_sr



def add_poisson_noise(sources, to_counts, seed=None):
    """
    Add Poisson noise to an image of injected sources (sources only, no background).
    Returns the noisy source image in the original units.
    """
    rng = np.random.default_rng(seed)
    counts = np.clip(sources, 0, None) * to_counts  # Poisson needs non-negative expectation
    return rng.poisson(counts) / to_counts



# ---------------- Generating cluster profiles ----------------
# mu_0 is the central surface brightness, eta the exponent of the wings,
# a is the characteristic radius, r is a given radius. 
# eta = 1.3 forom Elson et al. (1987).

def moffat_a(fwhm, eta):
    """Characteristic radius a (pix) from FWHM (pix) and eta."""
    return 0.5 * fwhm / np.sqrt(2.0**(1.0 / eta) - 1.0)
 
 
def moffat_reff(a, eta):
    """Half-light radius (pix). Only defined for eta > 1; returns NaN otherwise."""
    return a * np.sqrt(0.5**(1.0 / (1.0 - eta)) - 1.0)

 
# def moffat_profile(r, a, eta, mu0=1.0):
def moffat_profile(r, fwhm, eta, mu0=1.0):
    """Surface brightness mu(r) = mu0 (1 + r^2/a^2)^-eta."""
    a = 0.5 * fwhm / np.sqrt(2.0**(1.0 / eta) - 1.0)
    return mu0 * (1.0 + (r / a)**2)**(-eta)


def gaussian_reff(sigma):
    """Half-light radius (pix) of a 2D Gaussian: sigma * sqrt(2 ln 2) (= FWHM / 2)."""
    return sigma * np.sqrt(2.0 * np.log(2.0))


def gaussian_profile(r, sigma, mu0=1.0):
    """Surface brightness mu(r) = mu0 exp(-r^2 / 2 sigma^2)."""
    return mu0 * np.exp(-0.5 * (r / sigma)**2)


def king_lum(r, core_radius, tidal_radius):
    """King (1962) luminosity enclosed within r (r <= rt), up to a constant."""
    x, xt = (r / core_radius)**2, (tidal_radius / core_radius)**2
    return np.log(1 + x) - 4 * (np.sqrt(1 + x) - 1) / np.sqrt(1 + xt) + x / (1 + xt)


def king_reff(core_radius, c):
    """Half-light radius (pix) of a King profile with core radius rc (pix) and c = rt/rc."""
    tidal_radius = c * core_radius
    half = 0.5 * king_lum(tidal_radius, core_radius, tidal_radius)
    return brentq(lambda r: king_lum(r, core_radius, tidal_radius) - half, 0.0, tidal_radius)

# TODO: check the maths here
def king_profile(r, core_radius, tidal_radius, mu0=1.0):
    """King (1962): mu0 [(1+r^2/rc^2)^-1/2 - (1+rt^2/rc^2)^-1/2]^2, zero beyond rt."""
    t = 1.0 / np.sqrt(1.0 + (tidal_radius / core_radius)**2)
    mu = (1.0 / np.sqrt(1.0 + (r / core_radius)**2) - t)**2
    return mu0 * np.where(r < tidal_radius, mu, 0.0)


def king_rc(fwhm, c):
    """Core radius rc (pix) giving the requested FWHM (pix) for concentration c = rt/rc."""
    t = 1.0 / np.sqrt(1.0 + c**2)
    # half-maximum radius in units of rc (analytic): solve (1/sqrt(1+x^2) - t) = (1 - t)/sqrt(2)
    u = t + (1.0 - t) / np.sqrt(2.0)
    x_half = np.sqrt(1.0 / u**2 - 1.0)
    return 0.5 * fwhm / x_half


def effective_radius(profile, fwhm, eta=None, c=None):  
    """Intrinsic half-light radius of a profile, in the same units as fwhm (pix or arcsec)."""  
    if profile == 'moffat': 
        return moffat_reff(moffat_a(fwhm, eta), eta)  
    if profile == 'gaussian':  
        # TODO: what is going on with the input to reff here?
        return gaussian_reff(fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0))))  
    if profile == 'king':  
        return king_reff(king_rc(fwhm, c), c)  
    raise ValueError(f"Unknown profile '{profile}' (use 'moffat', 'gaussian' or 'king')")  


def profile_image(profile, size, x0, y0, fwhm, eta=None, c=None):
    """Pixelised profile on a size x size grid (evaluated at pixel centres), unnormalised."""
    y, x = np.indices((size, size))
    r = np.hypot(x - x0, y - y0)
    if profile == 'moffat':
        return moffat_profile(r, moffat_a(fwhm, eta), eta)
    if profile == 'gaussian':
        return gaussian_profile(r, fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0))))
    if profile == 'king':
        rc = king_rc(fwhm, c)
        return king_profile(r, rc, c * rc)
    raise ValueError(f"Unknown profile '{profile}' (use 'moffat', 'gaussian' or 'king')")


# ---------------- Sampling from synthetic clusters ----------------
# cluster_path = '/nexus/posix0/MIA-astro-env/eschinner/reho/centres/ecmz_clusters/synthetic_clusters/'
# with fits.open(cluster_path + 'REBECCA_params_all_cb19_met.fits') as hdu_cparams:
#     cluster_params = Table(hdu_cparams[1].data)
# with fits.open(cluster_path + 'REBECCA_fluxes_all_cb19_met.fits') as hdu_cfluxes:
#     cluster_fluxes = Table(hdu_cfluxes[1].data)

# cluster_data = hstack([cluster_params, cluster_fluxes])

def load_cluster_table(files): 
    """Read the synthetic cluster table; several files (e.g. parameters + fluxes) are joined column-wise.""" 
    return hstack([Table.read(f) for f in files]) 

# Synthetic clusters
def sample_clusters(table, n=1, rng=None):
    rng = np.random.default_rng(rng)
    idx = rng.integers(0, len(table), size=n)
    return table[idx]


def cluster_fluxes(table, band, distance_mpc):
    """Rescale the integrated flux to the distance of the target galaxy"""
    # Find the column name that contains 'band' within a larger string
    colnames = table.colnames
    for col_name in colnames:
        if band.lower() in col_name.lower():
            print(f"Using column {col_name}.")
            break
    if col_name is None:
        raise ValueError(f"Band '{band}' not found in the table columns.")
    # Add a column to the table of {band}_scaled
    scaled_col_name = f"{band}_scaled"
    # Add the new column
    table[scaled_col_name] = table[col_name] * (10.0 / distance_mpc)**2

    # return row[band] * (10.0 / distance_mpc)**2

def cluster_flux(row, column, distance_mpc, to_mjy=1.0):  ###
    """Integrated flux (mJy) in `column`, rescaled from 10 Mpc to the distance of the target galaxy."""  ###
    return float(row[column]) * to_mjy * (10.0 / distance_mpc)**2  ###

# sample_of_clusters = sample_clusters(cluster_data, n=5, rng=42)
# flux = cluster_fluxes(sample_of_clusters, 'F200W', 10.0)



# row = sample_clusters(tab, rng=rng)[0]
# for band, psf in psfs.items():
#     f = cluster_flux(row, band, D_mpc) * to_image_units[band]
#     stamp = make_stamp(psf, 'cluster', dx, dy, fwhm_pix, eta, total_flux=f)

# TODO: add other profiles for clusters as an option (Gaussian, King)



def make_stamp(psf_data, source_type, dx=0.0, dy=0.0, fwhm_pix=None, eta=None,
               total_flux=1.0, profile='moffat', c=None):
    """
    Image of one source with unit total flux, on the same grid as the PSF, shifted by the sub-pixel
    offset (dx, dy). 'point' = the PSF; 'cluster' = Moffat profile (fwhm_pix, eta) convolved with the PSF.
    """
    if source_type == 'point':
        stamp = nd.shift(psf_data, (dy, dx), order=3, mode='constant')
    else:
        psf_h, psf_w = psf_data.shape
        img = profile_image(profile, psf_h, (psf_w - 1) / 2 + dx, (psf_h - 1) / 2 + dy,
                            fwhm_pix, eta=eta, c=c)
        stamp = fftconvolve(img / img.sum(), psf_data, mode='same')
    return total_flux * stamp / np.sum(stamp)


def add_poisson_noise(stamp_scaled, pix_area_sr, rng):
    # Convert to Jy/pixel: MJy/sr * sr/pixel * 1e6 Jy/MJy
    flux_jy = stamp_scaled * pix_area_sr * 1e6
 
    # Poisson sigma ~ sqrt(flux) in Jy; clamp negatives (can occur in background-subtracted images)
    flux_positive        = np.clip(flux_jy, 0, None)
    poisson_sigma_jy     = np.sqrt(flux_positive)
    poisson_sigma_mjy_sr = (poisson_sigma_jy / (pix_area_sr * 1e6)).astype(np.float32)
 
    noise       = rng.standard_normal(stamp_scaled.shape).astype(np.float32) * poisson_sigma_mjy_sr
    noisy_stamp = stamp_scaled + noise
    poisson_var = poisson_sigma_mjy_sr ** 2
    return noisy_stamp, poisson_var


def apply_noise_to_stamp(image_data, err_map, stamp_normalised, flux_value,
                         x_int, y_int, psf_w, psf_h,
                         pix_area_sr, rng,
                         add_poisson=True, add_background_noise=False):
    """Apply poisson noise to the stamp before injecting into the mosaic. """
    y_max, x_max = image_data.shape
    x_start = x_int - psf_w // 2
    y_start = y_int - psf_h // 2
    x_end   = x_start + psf_w
    y_end   = y_start + psf_h
 
    stamp_scaled = (stamp_normalised * flux_value).astype(np.float32)
    poisson_var  = np.zeros_like(stamp_scaled)
 
    if add_poisson:
        stamp_scaled, poisson_var = add_poisson_noise(stamp_scaled, pix_area_sr, rng)
 
    if add_background_noise and err_map is not None:
        err_crop  = err_map[y_start:y_end, x_start:x_end]
        bkg_noise = (rng.standard_normal(stamp_scaled.shape).astype(np.float32)
                     * np.abs(err_crop))
        stamp_scaled += bkg_noise
 
    image_data[y_start:y_end, x_start:x_end] += stamp_scaled
    return poisson_var



def propagated_aperture_error(err_map, x_cen, y_cen, aperture_radius_pix,
                              poisson_var_stamp=None, psf_w=None, psf_h=None,
                              n_sky_pixels=None):
    """Compute propagated 1-sigma aperture photometry error for an injected source."""
    ny, nx = err_map.shape
    yy, xx = np.ogrid[:ny, :nx]
    r       = np.sqrt((xx - x_cen)**2 + (yy - y_cen)**2)
    ap_mask = r <= aperture_radius_pix
 
    # Background term: quadrature sum of err_map inside the aperture
    var_bkg   = float(np.nansum(err_map[ap_mask] ** 2))
    sigma_bkg = np.sqrt(var_bkg)
 
    # Poisson term: map stamp variance back to image coordinates (vectorised)
    var_poisson = 0.0
    if poisson_var_stamp is not None:
        sh = poisson_var_stamp.shape
        pw = psf_w if psf_w is not None else sh[1]
        ph = psf_h if psf_h is not None else sh[0]
        x_int   = int(round(x_cen))
        y_int   = int(round(y_cen))
        x_start = x_int - pw // 2
        y_start = y_int - ph // 2
 
        # Build index arrays for the stamp footprint
        dy_arr = np.arange(sh[0])
        dx_arr = np.arange(sh[1])
        py_arr = y_start + dy_arr          # shape (ph,)
        px_arr = x_start + dx_arr          # shape (pw,)
 
        # Clip to image bounds
        in_y = (py_arr >= 0) & (py_arr < ny)
        in_x = (px_arr >= 0) & (px_arr < nx)
 
        py_valid = py_arr[in_y]            # absolute image row indices
        px_valid = px_arr[in_x]            # absolute image col indices
        sy_valid = dy_arr[in_y]            # corresponding stamp row indices
        sx_valid = dx_arr[in_x]            # corresponding stamp col indices
 
        # 2D grid of valid positions
        PY, PX = np.meshgrid(py_valid, px_valid, indexing='ij')
        SY, SX = np.meshgrid(sy_valid, sx_valid, indexing='ij')
 
        in_ap = r[PY, PX] <= aperture_radius_pix
        var_poisson = float(np.sum(poisson_var_stamp[SY[in_ap], SX[in_ap]]))
 
    sigma_poisson = np.sqrt(var_poisson)
 
    # Sky subtraction term
    n_ap        = int(np.sum(ap_mask))
    var_sky_sub = 0.0
    if n_sky_pixels and n_sky_pixels > 0:
        sigma_sky   = float(np.nanmedian(np.abs(err_map[ap_mask])))
        var_sky_sub = (sigma_sky ** 2 * n_ap ** 2) / n_sky_pixels
 
    sigma_total = np.sqrt(var_bkg + var_poisson + var_sky_sub)
    return sigma_total, sigma_bkg, sigma_poisson




def load_psf(psf_file, target_pixel_scale):
    """
    Reads the PSF, resamples it to the pixel scale of the image if needed, trims it to an odd
    (square) size so it has a central pixel, and normalises it to unit total flux.
    """
    with fits.open(psf_file) as psf_hdul:
        psf_data = psf_hdul[0].data.astype(np.float32)
        psf_header = psf_hdul[0].header
        try:
            psf_wcs = WCS(psf_header, naxis=psf_data.ndim)
        except Exception:
            psf_wcs = None
        psf_pixel_scale = get_pixel_scale_from_header(psf_header, psf_wcs)
 
    if target_pixel_scale <= 0 or psf_pixel_scale <= 0:
         raise ValueError(f"Invalid pixel scale detected (target: {target_pixel_scale}, psf: {psf_pixel_scale}).")
 
    if not np.isclose(target_pixel_scale, psf_pixel_scale, rtol=1e-5):
        zoom_factor = psf_pixel_scale / target_pixel_scale
        if not (0.01 < zoom_factor < 100):
            raise ValueError(f"Extreme zoom factor ({zoom_factor:.2f}) calculated. Check FITS headers.")
        print(f"Resampling PSF: Target scale={target_pixel_scale:.4f}\", PSF scale={psf_pixel_scale:.4f}\", Zoom={zoom_factor:.4f}")
        resampled_psf = zoom(psf_data, zoom_factor, order=3) * (zoom_factor**2)
        psf_data = resampled_psf
    else:
        print("PSF and target pixel scales match. No resampling needed.")
 
    # Make the PSF odd-sized so it has a central pixel, then normalise to unit total flux
    psf_data = psf_data[:psf_data.shape[0] - (1 - psf_data.shape[0] % 2), :psf_data.shape[1] - (1 - psf_data.shape[1] % 2)]
    psf_data /= np.sum(psf_data)
    if psf_data.shape[0] != psf_data.shape[1]:
        raise ValueError(f"PSF stamp must be square, got {psf_data.shape}")  
    return psf_data, psf_pixel_scale


def make_light_profile(image, smooth_sigma_pix=20, profile_file=None, profile_hdu=0):
    """
    2D map whose value at each pixel is proportional to the probability of placing a source there
    (FEAST-style placement, so that fake sources follow the light of the image).
 
    If profile_file is given, that 2D image (e.g. a background model; same pixel grid as the science
    image) is used directly. Otherwise the science image is smoothed with a Gaussian of width
    smooth_sigma_pix, ignoring NaN pixels, so that individual stars and clusters are washed out
    and only the large-scale light distribution remains. Negative and NaN values get zero probability.
    """
    if profile_file is not None:
        profile = fits.getdata(profile_file, ext=profile_hdu).astype(np.float32)
        if profile.shape != image.shape:
            raise ValueError(f"profile_file shape {profile.shape} does not match the image shape {image.shape}")
        profile = np.log10(profile)
    else:
        good = np.isfinite(image)
        smoothed = nd.gaussian_filter(np.where(good, image, 0.0).astype(np.float32), smooth_sigma_pix)
        coverage = nd.gaussian_filter(good.astype(np.float32), smooth_sigma_pix)   # fraction of valid pixels
        profile = np.where(coverage > 0.05, smoothed / np.maximum(coverage, 1e-6), 0.0)
    profile = np.where(np.isfinite(profile), profile, 0.0)
    return np.clip(profile, 0, None)


def find_band_column(table, band):  ###
    """Flux column of a band in the cluster table, e.g. 'F200W' -> 'jwst.nircam.F200W' (any case)."""  ###
    matches = [col for col in table.colnames if col.split('.')[-1].lower() == band.lower()]  ###
    if len(matches) != 1:  ###
        raise ValueError(f"Expected one flux column for {band} in the cluster table, found {matches}")  ###
    return matches[0]


def place_in_band(band, ra, dec): 
    """Pixel position of (ra, dec) in this band, sub-pixel offset and stamp footprint.  
    Returns None if the stamp falls off the image or the centre is not on the data."""  
    x_center, y_center = (float(v) for v in band['wcs'].all_world2pix(ra, dec, 0))  
    psf_h, psf_w = band['psf'].shape  
    y_max, x_max = band['data'].shape  
    # Integer pixel for the stamp, sub-pixel offset applied inside the stamp
    x_int, y_int = int(round(x_center)), int(round(y_center))
    x_start, y_start = x_int - psf_w // 2, y_int - psf_h // 2
    x_end, y_end = x_start + psf_w, y_start + psf_h
    if not (0 <= x_start and x_end <= x_max and 0 <= y_start and y_end <= y_max):
        return None  # inject only within the given stamp  
    if not np.isfinite(band['data'][y_int, x_int]):
        return None  # off the data (NaN edge / mosaic gap)  
    return dict(x=x_center, y=y_center, dx=x_center - x_int, dy=y_center - y_int,  
                footprint=(slice(y_start, y_end), slice(x_start, x_end)))  


def inject_from_config(config_file, **overrides):  ###
    """Run inject_sources with the values in the TOML config; keyword arguments override the file."""  ###
    return inject_sources_synthetic(**{**load_config(config_file), **overrides})  ###


def inject_sources_synthetic(bands, image_file, psf_file, num_sources, hdu=0,  ###
                            source_type='point', cluster_profile='moffat',  ###
                            flux_source='distribution', cluster_tables=None, cluster_property_columns=(),  ###
                            cluster_flux_to_mjy=1.0, distance_mpc=None,  ###
                            center_x=None, center_y=None, region_size=None, save_cutout=False,
                            fwhm_min_arcsec=0.03, fwhm_max_arcsec=0.15, moffat_eta=2.5, king_c=30,  ###
                            log_flux_peak=-3.5, log_flux_sigma=2/3,
                            use_light_profile=False, profile_file=None, profile_hdu=0, profile_smooth_sigma_pix=20,
                            output_dir='.', seed=None):  ###
    """
    Injects the same artificial sources (same position on the sky, profile, size and cluster)  ###
    into the image of every filter, and saves each new image plus a table of the injected  ###
    source properties per filter. Rows with the same ID are the same source in every filter.  ###

    Arguments (all set in the config file, see inject_from_config)  ###
    ---------
    filters            : {name: {image, hdu, psf, column, photfnu}}, one entry per filter.  ###
                         image/hdu: science image and the extension with the data; psf: PSF file  ###
                         (resampled to the image pixel scale if needed); column: flux column in the  ###
                         synthetic cluster table; photfnu: optional, for HST images in electrons/s.  ###
                         The FIRST filter is the reference: positions, the region and the light  ###
                         profile are defined on its image.  ###
    num_sources        : number of fake sources to inject
    source_type        : 'point' = instrument PSF, 'cluster' = intrinsic profile convolved with the PSF  ###
    cluster_profile    : 'moffat', 'gaussian' or 'king'  ###
    flux_source        : 'synthetic' = fluxes of a random cluster from the synthetic cluster table,  ###
                         scaled from 10 Mpc to distance_mpc; 'distribution' = log-normal (below),  ###
                         with the same flux in every filter (flat in F_nu)  ###
    cluster_tables     : synthetic cluster file(s), joined column-wise (e.g. parameters + fluxes)  ###
    cluster_property_columns : table columns copied to the output catalogue (e.g. age, mass)  ###
    cluster_flux_to_mjy: factor converting the table fluxes to mJy  ###
    center_x, center_y : optional, centre of the region to inject into (0-based pixels of the  ###
                         reference image; subtract 1 from DS9 values)  ###
    region_size        : optional, side length of the square region in reference-image pixels  ###
                         (center_x, center_y and region_size must all be given, or none)
    save_cutout        : if True, the output images are cropped to the region (WCS updated)  ###
    cluster_fwhm_*     : clusters only. Intrinsic FWHM (arcsec) drawn uniformly between min and max  ###
    moffat_eta, king_c : Moffat eta; King concentration rt/rc  ###
    log_flux_*         : total flux of each source is drawn from a normal distribution in log10(F / mJy),
                         centred on log_flux_peak with width log_flux_sigma (dex). Not truncated. The defaults
                         put the 3-sigma tails at log F = -5.5 and -1.5.
    output_dir, seed   : where to write the files; random seed for reproducible runs
    """
    # Check that the image and PSF files exist  ###
    files = {b: [template.format(band=b, band_lower=b.lower()) for template in (image_file, psf_file)]  ###
             for b in bands}  ###
    for p in [Path(f) for pair in files.values() for f in pair]:  ###
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {p}")

    # Checkt that the source type is either "point" or "cluster"
    source_type = source_type.lower()
    if source_type not in ('point', 'cluster'):
        raise ValueError(f"source_type must be 'point' or 'cluster', got '{source_type}'")
    flux_source = flux_source.lower()  ###
    if flux_source not in ('synthetic', 'distribution'):  ###
        raise ValueError(f"flux_source must be 'synthetic' or 'distribution', got '{flux_source}'")  ###

    # Check whether or not a particular region has been provided to zoom in on
    region_given = [v is not None for v in (center_x, center_y, region_size)]
    if any(region_given) and not all(region_given):
        print("Warning: center_x, center_y, and region_size must all be provided to define a region. Ignoring region parameters.")
    use_region = all(region_given)
    rng = np.random.default_rng(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Open the images and PSFs of all filters; the first filter is the reference  ###
    bands = [load_band(b, *files[b], hdu) for b in bands]  ###
    ref = bands[0]  ###
    psf_h, psf_w = ref['psf'].shape  ###
    y_max, x_max = ref['data'].shape  ###

    # Synthetic cluster table, with a flux column for every filter  ###
    if flux_source == 'synthetic':  ###
        cluster_table = load_cluster_table(cluster_tables)  ###
        columns = {b['name']: find_band_column(cluster_table, b['name']) for b in bands}

    # Allowed range for source centres: whole image, or the requested region
    x_lo, x_hi = psf_w / 2, x_max - psf_w / 2
    y_lo, y_hi = psf_h / 2, y_max - psf_h / 2
    if use_region:
        half = region_size / 2
        x_lo, x_hi = max(x_lo, center_x - half), min(x_hi, center_x + half)
        y_lo, y_hi = max(y_lo, center_y - half), min(y_hi, center_y + half)
    if x_lo >= x_hi or y_lo >= y_hi:
        raise ValueError("Region does not overlap the valid image area")

    # Option to use a light profile to preferentially inject on
    # areas of higher surface brightness in the image
    if use_light_profile:
        profile = make_light_profile(ref['original'], profile_smooth_sigma_pix, profile_file, profile_hdu)  ###
        px0, px1 = int(np.ceil(x_lo)), int(np.floor(x_hi))
        py0, py1 = int(np.ceil(y_lo)), int(np.floor(y_hi))
        profile_sub = profile[py0:py1 + 1, px0:px1 + 1]
        pos_cdf = np.cumsum(profile_sub.ravel(), dtype=float)
        if profile_sub.size == 0 or pos_cdf[-1] <= 0:
            raise ValueError("The light profile is zero everywhere in the allowed region")

    # MAIN LOOP
    records = {b['name']: [] for b in bands}  ###
    sources_added = 0  ###
    for _ in range(num_sources * 5):  ###
        # Condition to break the loop if too many
        # sources are being injected and failing
        if sources_added >= num_sources:
            break

        # Position on the reference image, then on the sky  ###
        if use_light_profile:
            k = np.searchsorted(pos_cdf, rng.random() * pos_cdf[-1], side='right')   # pick a pixel by its light  ###
            iy, ix = divmod(k, profile_sub.shape[1])  ###
            x_center = px0 + ix + rng.uniform(-0.5, 0.5)   # random position within pixel
            y_center = py0 + iy + rng.uniform(-0.5, 0.5)
        else:
            x_center = rng.uniform(x_lo, x_hi)
            y_center = rng.uniform(y_lo, y_hi)
        ra, dec = (float(v) for v in ref['wcs'].all_pix2world(x_center, y_center, 0))  ###

        # The source must land on the data in every filter, otherwise try another position  ###
        placements = [place_in_band(b, ra, dec) for b in bands]  ###
        if any(p is None for p in placements):  ###
            continue  ###

        # Intrinsic shape, drawn once and the same in every filter (size in arcsec)  ###
        fwhm_arcsec = eta = r_eff_arcsec = np.nan  ###
        if source_type == 'cluster':  ###
            fwhm_arcsec = rng.uniform(fwhm_min_arcsec, fwhm_max_arcsec)  ###
            eta = moffat_eta if cluster_profile == 'moffat' else np.nan  ###
            r_eff_arcsec = float(effective_radius(cluster_profile, fwhm_arcsec, eta=eta, c=king_c))  ###

        # Total flux (mJy) in each filter: one synthetic cluster, or one draw from the distribution  ###
        properties = {}  ###
        if flux_source == 'synthetic':  ###
            row = sample_clusters(cluster_table, 1, rng)[0]  ###
            columns = {b['name']: find_band_column(cluster_table, b['name']) for b in bands}
            flux_mjy = {b['name']: cluster_flux(row, columns[b['name']], distance_mpc, cluster_flux_to_mjy) for b in bands}  ###
            properties = {col: row[col] for col in cluster_property_columns}  ###
        else:  ###
            flux = 10 ** rng.normal(log_flux_peak, log_flux_sigma)  ###
            flux_mjy = {b['name']: flux for b in bands}  ###

        # Make the stamp in each filter (its own PSF and pixel scale) and add it to the image  ###
        for b, p in zip(bands, placements):  ###
            fwhm_pix = fwhm_arcsec / b['pixel_scale']  ###
            stamp = make_stamp(b['psf'], source_type, p['dx'], p['dy'], fwhm_pix, eta=eta, c=king_c,  ###
                               profile=cluster_profile, total_flux=flux_mjy[b['name']] * b['to_image'])  ###
            b['data'][p['footprint']] += stamp  ###

            if source_type == 'cluster' and sources_added == 0 and b is ref:   # diagnostic plot  ###
                h, w = b['psf'].shape  ###
                intrinsic = profile_image(cluster_profile, h, (w - 1) / 2 + p['dx'], (h - 1) / 2 + p['dy'],  ###
                                          fwhm_pix, eta=eta, c=king_c)  ###
                # plot_convolution(intrinsic, b['psf'], stamp, Path(output_dir) / "cluster_convolution_example.png")  ###

            # Local sky, measured on the image before injection  ###
            local = b['original'][p['footprint']]  ###
            local = local[np.isfinite(local)]  ###
            sky_val = float(np.median(local)) if local.size else b['global_sky']  ###
            if sky_val <= 0:
                sky_val = b['global_sky_std']  # background-subtracted images can have ~0 or negative median  ###

            records[b['name']].append(dict(  ###
                ID=sources_added, x_center=p['x'], y_center=p['y'], ra=ra, dec=dec,  ###
                FLUX_uJy=flux_mjy[b['name']] * 1e3,            # true total injected flux  ###
                SOURCE_TYPE=source_type, PROFILE=cluster_profile if source_type == 'cluster' else 'psf',  ###
                FWHM_ARCSEC=fwhm_arcsec, ETA=eta,              # intrinsic size (NaN for point sources)  ###
                R_EFF_ARCSEC=r_eff_arcsec, R_EFF_PIX=r_eff_arcsec / b['pixel_scale'],  ###
                LOCAL_SKY=sky_val, FILTER=b['name'], **properties))  ###
        sources_added += 1

    if sources_added == 0:
        raise ValueError("No sources could be injected. Check the region and image coverage.")
    if sources_added < num_sources:
        print(f"Warning: only {sources_added} of {num_sources} sources could be injected.")

    # Write the image and catalogue of each filter  ###
    outputs = {}  ###
    for b in bands:  ###
        tab = Table(rows=records[b['name']])  ###

        # Optionally crop the output to the region (positions below are then in cutout pixels)
        out_data, out_header = b['data'], b['header'].copy()  ###
        x_off = y_off = 0
        if save_cutout and use_region:
            centre = SkyCoord(*ref['wcs'].all_pix2world(center_x, center_y, 0), unit='deg')  ###
            cutout = Cutout2D(b['data'], centre, region_size * ref['pixel_scale'] * u.arcsec, wcs=b['wcs'])  ###
            out_data = cutout.data
            out_header.update(cutout.wcs.to_header(relax=True))
            x_off, y_off = cutout.xmin_original, cutout.ymin_original
        tab['x_center'] -= x_off   # 0-based, in the pixel frame of the output image  ###
        tab['y_center'] -= y_off  ###

        stem = b['path'].stem  ###
        if b['name'].lower() not in stem.lower():   # e.g. one blank image used for every band  ###
            stem = f"{stem}_{b['name']}"  ###
        output_path, catalog_path = output_paths(b['path'], b['name'], source_type, output_dir)
        fits.writeto(output_path, out_data, out_header, overwrite=True)

        tab['FLUX_uJy'].unit = 'uJy'  ###
        tab['FWHM_ARCSEC'].unit = 'arcsec'  ###
        tab['R_EFF_ARCSEC'].unit = 'arcsec'  ###
        tab.meta.update(FILTER=b['name'], FLUXUNIT='uJy', SRCTYPE=source_type, FLUXSRC=flux_source,  ###
                        SKYUNIT=str(b['header'].get('BUNIT', 'MJy/sr')),   # unit of LOCAL_SKY  ###
                        PLACEMNT='light_profile' if use_light_profile else 'uniform')  ###
        catalog_path = Path(output_dir) / f"injected_catalog_{stem}_{source_type}_for_fph.fits"  ###
        tab.write(catalog_path, format='fits', overwrite=True)  ###
        outputs[b['name']] = {"output_fits_file": str(output_path), "output_catalog_file": str(catalog_path)}  ###

    print(f"Successfully injected {sources_added} {source_type} sources into {len(bands)} filters.")  ###
    return outputs  ###



def inject_sources(fits_file, hdu, psf_file, filter_name, num_sources,
                   source_type='point',
                   center_x=None, center_y=None, region_size=None, save_cutout=False,
                   moffat_fwhm_min_arcsec=0.03, moffat_fwhm_max_arcsec=0.15, moffat_eta=2.5,
                   log_flux_peak=-3.5, log_flux_sigma=2/3, 
                   use_light_profile=False, profile_file=None, profile_hdu=0, profile_smooth_sigma_pix=20,
                   output_dir='.', output_filename=None, seed=None):
    """
    Injects artificial sources into a FITS image and saves the new image plus a table of
    the injected source properties.
 
    Arguments
    ---------
    fits_file, hdu     : science image and the extension that holds the image data
    psf_file           : FITS file with the PSF (resampled to the image pixel scale if needed)
    filter_name        : JWST filter, e.g. 'F2100W' (must be in jwst_filters)
    num_sources        : number of fake sources to inject
    source_type        : 'point' = instrument PSF, 'cluster' = Moffat profile convolved with the PSF
    center_x, center_y : optional, centre of the region to inject into (0-based pixels;
                         subtract 1 from DS9 values)
    region_size        : optional, side length of the square region in pixels
                         (center_x, center_y and region_size must all be given, or none)
    save_cutout        : if True, the output image is cropped to the region (WCS updated)
    moffat_*           : clusters only. Intrinsic FWHM is drawn uniformly between
                         moffat_fwhm_min_arcsec and moffat_fwhm_max_arcsec; eta is fixed.
                         The profile is built with moffat_a / render_stamp above
    log_flux_*         : total flux of each source is drawn from a normal distribution in log10(F / mJy),
                         centred on log_flux_peak with width log_flux_sigma (dex). Not truncated. The defaults
                         put the 3-sigma tails at log F = -5.5 and -1.5.
    output_dir, seed   : where to write the files; random seed for reproducible runs
    """
    # Load the fits file and the psf
    fits_path, psf_path = Path(fits_file), Path(psf_file)
    for p in (fits_path, psf_path):
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {p}")
 
    # Checkt that the source type is either "point" or "cluster"
    source_type = source_type.lower()
    if source_type not in ('point', 'cluster'):
        raise ValueError(f"source_type must be 'point' or 'cluster', got '{source_type}'")

    # Check whether or not a particular region has been provided to zoom in on
    region_given = [v is not None for v in (center_x, center_y, region_size)]
    if any(region_given) and not all(region_given):
        print("Warning: center_x, center_y, and region_size must all be provided to define a region. Ignoring region parameters.")
    use_region = all(region_given)
    rng = np.random.default_rng(seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Open the files
    with fits.open(fits_path) as hdul:
        image_data = hdul[hdu].data.astype(np.float32)
        header = hdul[hdu].header
        wcs = WCS(header)
        target_pixel_scale = get_pixel_scale_from_header(header, wcs)

    # Opening the PSF file
    psf_data, psf_pixel_scale = load_psf(psf_path, target_pixel_scale)
    psf_h, psf_w = psf_data.shape
    if psf_h != psf_w:
        raise ValueError(f"PSF stamp must be square, got {psf_data.shape}")  

    # TODO: validate selected filter
    

    # Pixel area, used to convert the total flux of a source from MJy/sr to uJy
    pix_area_sr = header.get('PIXAR_SR', (target_pixel_scale * np.pi / 180 / 3600) ** 2)
    y_max, x_max = image_data.shape
    sources_added = 0
    records = []

    # Allowed range for source centres: whole image, or the requested region
    x_lo, x_hi = psf_w / 2, x_max - psf_w / 2
    y_lo, y_hi = psf_h / 2, y_max - psf_h / 2
    if use_region:
        half = region_size / 2
        x_lo, x_hi = max(x_lo, center_x - half), min(x_hi, center_x + half)
        y_lo, y_hi = max(y_lo, center_y - half), min(y_hi, center_y + half)
    if x_lo >= x_hi or y_lo >= y_hi:
        raise ValueError("Region does not overlap the valid image area")

    # Sky is measured on the image before injection, so earlier fakes don't bias later ones
    original = image_data.copy()
    finite_mask = np.isfinite(image_data)
    global_sky = float(np.nanmedian(image_data[finite_mask])) if np.any(finite_mask) else 0.0
    global_sky_std = float(np.nanstd(image_data[finite_mask])) if np.any(finite_mask) else 0.0

    # Option to use a light profile to preferentially inject on 
    # areas of higher surface brightness in the image
    if use_light_profile:
        profile = make_light_profile(original, profile_smooth_sigma_pix, profile_file, profile_hdu)
        px0, px1 = int(np.ceil(x_lo)), int(np.floor(x_hi))
        py0, py1 = int(np.ceil(y_lo)), int(np.floor(y_hi))
        profile_sub = profile[py0:py1 + 1, px0:px1 + 1]
        pos_cdf = np.cumsum(profile_sub.ravel(), dtype=float)
        if profile_sub.size == 0 or pos_cdf[-1] <= 0:
            raise ValueError("The light profile is zero everywhere in the allowed region")

    # MAIN LOOP
    for i in range(num_sources * 5):
        # Condition to break the loop if too many 
        # sources are being injected and failing
        if sources_added >= num_sources:
            break

        if use_light_profile:
            i = np.searchsorted(pos_cdf, rng.random() * pos_cdf[-1], side='right')   # pick a pixel by its light
            iy, ix = divmod(i, profile_sub.shape[1])
            x_center = px0 + ix + rng.uniform(-0.5, 0.5)   # random position within pixel
            y_center = py0 + iy + rng.uniform(-0.5, 0.5)
        else:
            x_center = rng.uniform(x_lo, x_hi)
            y_center = rng.uniform(y_lo, y_hi)

        # Integer pixel for the stamp, sub-pixel offset applied inside the stamp
        x_int, y_int = int(round(x_center)), int(round(y_center))
        dx, dy = x_center - x_int, y_center - y_int
        x_start, y_start = x_int - psf_w // 2, y_int - psf_h // 2
        x_end, y_end = x_start + psf_w, y_start + psf_h

        if not (0 <= x_start and x_end <= x_max and 0 <= y_start and y_end <= y_max):
            continue # inject only within the given stamp
        if not np.isfinite(image_data[y_int, x_int]):
            continue  # off the data (NaN edge / mosaic gap)

        # Check that pixels in region where source is being injected are finite
        local = original[y_start:y_end, x_start:x_end]
        finite_local = np.isfinite(local)
        if not np.any(finite_local):
            sky_val = global_sky
        else:
            sky_val = float(np.nanmedian(local[finite_local]))
        if sky_val <= 0:
            sky_val = global_sky_std  # background-subtracted images can have ~0 or negative median

        # Make the stamps for the sources
        if source_type == 'point':
            stamp = nd.shift(psf_data, (dy, dx), order=3, mode='constant')
            fwhm_arcsec = np.nan
            eta = np.nan
            r_eff_pix = np.nan
        else:
            fwhm_arcsec = rng.uniform(moffat_fwhm_min_arcsec, moffat_fwhm_max_arcsec)
            fwhm_pix = fwhm_arcsec / target_pixel_scale
            eta = moffat_eta
            a = moffat_a(fwhm_arcsec / target_pixel_scale, eta)   # FWHM converted to pixels
            r_eff_pix = float(moffat_reff(a, eta))                # NaN if eta <= 1
            
            # Moffat stamp centred on the sub-pixel position, then convolved with the PSF
            moffat = make_stamp(psf_data, source_type, dx=0.0, dy=0.0, fwhm_pix=fwhm_pix, eta=eta,
                                total_flux=1.0, profile='moffat', c=None)
            # moffat = make_stamp(a, eta, size=psf_h, x0=(psf_w - 1) / 2 + dx, y0=(psf_h - 1) / 2 + dy)
            stamp = fftconvolve(moffat, psf_data, mode='same')
            if i == 0:
                fig, ax = plt.subplots(1, 3, figsize=(12, 4))
                ax[0].imshow(moffat, origin='lower', cmap='gray_r')
                ax[0].set_title('Cluster Stamp')
                ax[1].imshow(psf_data, origin='lower', cmap='gray_r')
                ax[1].set_title('PSF')
                ax[2].imshow(stamp, origin='lower', cmap='gray_r')
                ax[2].set_title('Convolved Result')
                for j in range(3):
                    # Set the limits to 10x10 pixels around the center for better visibility
                    ax[j].set_xlim((psf_w - 12) / 2, (psf_w + 12) / 2)
                    ax[j].set_ylim((psf_h - 12) / 2, (psf_h + 12) / 2)
                plt.savefig("cluster_convolution_example.png", dpi=150)
                plt.close()
        stamp /= np.sum(stamp)

        # Total flux: draw log10(F/mJy), then convert to MJy/sr summed over the stamp (1 mJy = 1e-9 MJy)
        log_f_mjy = rng.normal(log_flux_peak, log_flux_sigma)
        flux_value = 10 ** log_f_mjy * 1e-9 / pix_area_sr
        image_data[y_start:y_end, x_start:x_end] += stamp * flux_value
        sources_added += 1
        records.append((x_center, y_center, flux_value * pix_area_sr * fluxfac,
                        fwhm_arcsec, eta, sky_val, r_eff_pix))

    if sources_added == 0:
        raise ValueError("No sources could be injected. Check the region and image coverage.")
    if sources_added < num_sources:
        print(f"Warning: only {sources_added} of {num_sources} sources could be injected.")

    xs_arr = np.array([r[0] for r in records])
    ys_arr = np.array([r[1] for r in records])
    ras, decs = wcs.all_pix2world(xs_arr, ys_arr, 0)  # 0-based, consistent with array indexing

    # Optionally crop the output to the region (positions below are then in cutout pixels)
    out_data, out_header = image_data, header.copy()
    x_off = y_off = 0
    if save_cutout and use_region:
        cutout = Cutout2D(image_data, (center_x, center_y),
                            (int(region_size), int(region_size)), wcs=wcs)
        out_data = cutout.data
        out_header.update(cutout.wcs.to_header(relax=True))
        x_off, y_off = cutout.xmin_original, cutout.ymin_original

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if output_filename is None:
        output_filename = f"{Path(fits_file).stem}_with_fakes_{source_type}.fits"
    output_path = Path(output_dir) / output_filename
    fits.writeto(output_path, out_data, out_header, overwrite=True)

    coord_table = Table()
    coord_table['ID'] = np.arange(sources_added)
    coord_table['x_center'] = xs_arr - x_off   # 0-based, in the pixel frame of the output image
    coord_table['y_center'] = ys_arr - y_off
    coord_table['ra'] = ras
    coord_table['dec'] = decs
    coord_table['FLUX_uJy'] = [r[2] for r in records]          # true total injected flux
    coord_table['SOURCE_TYPE'] = [source_type] * sources_added
    coord_table['FWHM_ARCSEC'] = [r[3] for r in records]       # intrinsic Moffat FWHM (NaN for point sources)
    coord_table['ETA'] = [r[4] for r in records]                # Moffat eta (NaN for point sources)
    coord_table['R_EFF_PIX'] = [r[6] for r in records]          # intrinsic half-light radius (NaN if eta <= 1 or point)
    coord_table['LOCAL_SKY_MJysr'] = [r[5] for r in records]
    coord_table['FILTER'] = [str(filter_name)] * sources_added
    coord_table['FLUX_uJy'].unit = 'uJy'
    coord_table['FWHM_ARCSEC'].unit = 'arcsec'
    coord_table['LOCAL_SKY_MJysr'].unit = 'MJy/sr'
    coord_table.meta['FILTER'] = str(filter_name)
    coord_table.meta['FLUXUNIT'] = 'uJy'
    coord_table.meta['SRCTYPE'] = source_type
    coord_table.meta['PLACEMNT'] = 'light_profile' if use_light_profile else 'uniform'
    catalog_filename = f"injected_catalog_{Path(fits_file).stem}_{source_type}_for_fph.fits"
    catalog_path = Path(output_dir) / catalog_filename
    coord_table.write(catalog_path, format='fits', overwrite=True)

    return {
        "message": f"Successfully injected {sources_added} {source_type} sources.",
        "output_fits_file": str(output_path),
        "output_catalog_file": str(catalog_path)
        }
    # except Exception as e:
    #     import traceback
    #     traceback.print_exc()
    #     raise e


def inject_sources_new(fits_file, hdu, psf_file, filter_name, num_sources,
                   source_type='point',
                   center_x=None, center_y=None, region_size=None, save_cutout=False,
                   use_light_profile=False, profile_file=None, profile_hdu=0, profile_smooth_sigma_pix=20,
                   moffat_fwhm_min_arcsec=0.05, moffat_fwhm_max_arcsec=0.3, moffat_eta=2.5,
                   log_flux_peak=-3.5, log_flux_sigma=2/3,
                   output_dir='.', seed=None):
    """
    Injects artificial sources into a FITS image and saves the new image plus a table of
    the injected source properties.
 
    Arguments
    ---------
    fits_file, hdu     : science image and the extension that holds the image data
    psf_file           : FITS file with the PSF (resampled to the image pixel scale if needed)
    filter_name        : JWST filter, e.g. 'F2100W' (must be in jwst_filters)
    num_sources        : number of fake sources to inject
    source_type        : 'point' = instrument PSF, 'cluster' = Moffat profile convolved with the PSF
    center_x, center_y : optional, centre of the region to inject into (0-based pixels;
                         subtract 1 from DS9 values)
    region_size        : optional, side length of the square region in pixels
                         (center_x, center_y and region_size must all be given, or none)
    save_cutout        : if True, the output image is cropped to the region (WCS updated)
    use_light_profile  : if True, positions are drawn with probability proportional to the light of the image
                         (within the region, if one is given) instead of uniformly
    profile_file       : optional 2D FITS image (same shape as the science image, e.g. a background model)
                         to use as that light profile; profile_hdu is its extension
    profile_smooth_sigma_pix : if no profile_file is given, the science image is smoothed with a Gaussian
                         of this width (pixels) to make the light profile
    moffat_*           : clusters only. Intrinsic FWHM is drawn uniformly between
                         moffat_fwhm_min_arcsec and moffat_fwhm_max_arcsec; eta is fixed.
                         The profile is built with moffat_a / render_stamp above
    log_flux_*         : total flux of each source is drawn from a normal distribution in log10(F / mJy),
                         centred on log_flux_peak with width log_flux_sigma (dex). Not truncated. The defaults
                         put the 3-sigma tails at log F = -5.5 and -1.5.
    output_dir, seed   : where to write the files; random seed for reproducible runs
    """
    try:
        fits_path = Path(fits_file)
        psf_path = Path(psf_file)
 
        if not fits_path.is_file():
            raise FileNotFoundError(f"FITS file not found: {fits_file}")
        if not psf_path.is_file():
            raise FileNotFoundError(f"PSF file not found: {psf_file}")
 
        source_type = source_type.lower()
        if source_type not in ('point', 'cluster'):
            raise ValueError(f"source_type must be 'point' or 'cluster', got '{source_type}'")
        region_given = [v is not None for v in (center_x, center_y, region_size)]
        if any(region_given) and not all(region_given):
            raise ValueError("Region needs all of center_x, center_y and region_size")
        use_region = all(region_given)
 
        rng = np.random.default_rng(seed)
 
        with fits.open(fits_path) as hdul:
            image_data = hdul[hdu].data.astype(np.float32)
            header = hdul[hdu].header
            wcs = WCS(header)
            target_pixel_scale = get_pixel_scale_from_header(header, wcs)
 
        # Validate selected filter
        filter_key = (filter_name or '').upper()
        if filter_key not in jwst_filters:
            raise ValueError(f"Unknown or unsupported filter '{filter_name}'. Supported: {', '.join(jwst_filters.keys())}")
 
        psf_data = load_psf(psf_file, target_pixel_scale)
        psf_h, psf_w = psf_data.shape
 
        # Pixel area, used to convert the total flux of a source from MJy/sr to uJy
        pix_area_sr = header.get('PIXAR_SR', (target_pixel_scale * np.pi / 180 / 3600) ** 2)
 
        y_max, x_max = image_data.shape
        sources_added = 0
        records = []
 
        # Allowed range for source centres: whole image, or the requested region
        x_lo, x_hi = psf_w / 2, x_max - psf_w / 2
        y_lo, y_hi = psf_h / 2, y_max - psf_h / 2
        if use_region:
            half = region_size / 2
            x_lo, x_hi = max(x_lo, center_x - half), min(x_hi, center_x + half)
            y_lo, y_hi = max(y_lo, center_y - half), min(y_hi, center_y + half)
        if x_lo >= x_hi or y_lo >= y_hi:
            raise ValueError("Region does not overlap the valid image area")
 
        # Sky is measured on the image before injection, so earlier fakes don't bias later ones
        original = image_data.copy()
        finite_mask = np.isfinite(image_data)
        global_sky = float(np.nanmedian(image_data[finite_mask])) if np.any(finite_mask) else 0.0
        global_sky_std = float(np.nanstd(image_data[finite_mask])) if np.any(finite_mask) else 0.0
 
        # Light-profile placement: cumulative probability over the pixels inside the allowed region
        if use_light_profile:
            profile = make_light_profile(original, profile_smooth_sigma_pix, profile_file, profile_hdu)
            px0, px1 = int(np.ceil(x_lo)), int(np.floor(x_hi))
            py0, py1 = int(np.ceil(y_lo)), int(np.floor(y_hi))
            profile_sub = profile[py0:py1 + 1, px0:px1 + 1]
            pos_cdf = np.cumsum(profile_sub.ravel(), dtype=float)
            if profile_sub.size == 0 or pos_cdf[-1] <= 0:
                raise ValueError("The light profile is zero everywhere in the allowed region")
 
        for _ in range(num_sources * 5):
            if sources_added >= num_sources:
                break
            if use_light_profile:
                i = np.searchsorted(pos_cdf, rng.random() * pos_cdf[-1], side='right')   # pick a pixel by its light
                iy, ix = divmod(i, profile_sub.shape[1])
                x_center = px0 + ix + rng.uniform(-0.5, 0.5)   # random position within that pixel
                y_center = py0 + iy + rng.uniform(-0.5, 0.5)
            else:
                x_center = rng.uniform(x_lo, x_hi)
                y_center = rng.uniform(y_lo, y_hi)
 
            # Integer pixel for the stamp, sub-pixel offset applied inside the stamp
            x_int, y_int = int(round(x_center)), int(round(y_center))
            dx, dy = x_center - x_int, y_center - y_int
            x_start, y_start = x_int - psf_w // 2, y_int - psf_h // 2
            x_end, y_end = x_start + psf_w, y_start + psf_h
 
            if not (0 <= x_start and x_end <= x_max and 0 <= y_start and y_end <= y_max):
                continue
            if not np.isfinite(image_data[y_int, x_int]):
                continue  # off the data (NaN edge / mosaic gap)
 
            local = original[y_start:y_end, x_start:x_end]
            finite_local = np.isfinite(local)
            if not np.any(finite_local):
                sky_val = global_sky
            else:
                sky_val = float(np.nanmedian(local[finite_local]))
            if sky_val <= 0:
                sky_val = global_sky_std  # background-subtracted images can have ~0 or negative median
 
            if source_type == 'point':
                fwhm_arcsec = np.nan
                eta = np.nan
                r_eff_pix = np.nan
                stamp = make_stamp(psf_data, source_type, dx, dy)
            else:
                fwhm_arcsec = rng.uniform(moffat_fwhm_min_arcsec, moffat_fwhm_max_arcsec)
                eta = moffat_eta
                fwhm_pix = fwhm_arcsec / target_pixel_scale                      # FWHM converted to pixels
                r_eff_pix = float(moffat_reff(moffat_a(fwhm_pix, eta), eta))     # NaN if eta <= 1
                stamp = make_stamp(psf_data, source_type, dx, dy, fwhm_pix, eta)
 
            # Total flux: draw log10(F/mJy), then convert to MJy/sr summed over the stamp (1 mJy = 1e-9 MJy)
            log_f_mjy = rng.normal(log_flux_peak, log_flux_sigma)
            flux_value = 10 ** log_f_mjy * 1e-9 / pix_area_sr
            image_data[y_start:y_end, x_start:x_end] += stamp * flux_value
            sources_added += 1
            records.append((x_center, y_center, flux_value * pix_area_sr * fluxfac,
                            fwhm_arcsec, eta, sky_val, r_eff_pix))
 
        if sources_added == 0:
            raise ValueError("No sources could be injected. Check the region and image coverage.")
        if sources_added < num_sources:
            print(f"Warning: only {sources_added} of {num_sources} sources could be injected.")
 
        xs_arr = np.array([r[0] for r in records])
        ys_arr = np.array([r[1] for r in records])
        ras, decs = wcs.all_pix2world(xs_arr, ys_arr, 0)  # 0-based, consistent with array indexing
 
        # Optionally crop the output to the region (positions below are then in cutout pixels)
        out_data, out_header = image_data, header.copy()
        x_off = y_off = 0
        if save_cutout and use_region:
            cutout = Cutout2D(image_data, (center_x, center_y),
                              (int(region_size), int(region_size)), wcs=wcs)
            out_data = cutout.data
            out_header.update(cutout.wcs.to_header(relax=True))
            x_off, y_off = cutout.xmin_original, cutout.ymin_original
 
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_filename = f"{Path(fits_file).stem}_with_fakes_{timestamp}.fits"
        output_path = Path(output_dir) / output_filename
        fits.writeto(output_path, out_data, out_header, overwrite=True)
 
        coord_table = Table()
        coord_table['ID'] = np.arange(sources_added)
        coord_table['X'] = xs_arr - x_off   # 0-based, in the pixel frame of the output image
        coord_table['Y'] = ys_arr - y_off
        coord_table['RA'] = ras
        coord_table['DEC'] = decs
        coord_table['FLUX_uJy'] = [r[2] for r in records]          # true total injected flux
        coord_table['SOURCE_TYPE'] = [source_type] * sources_added
        coord_table['FWHM_ARCSEC'] = [r[3] for r in records]       # intrinsic Moffat FWHM (NaN for point sources)
        coord_table['ETA'] = [r[4] for r in records]                # Moffat eta (NaN for point sources)
        coord_table['R_EFF_PIX'] = [r[6] for r in records]          # intrinsic half-light radius (NaN if eta <= 1 or point)
        coord_table['LOCAL_SKY_MJysr'] = [r[5] for r in records]
        coord_table['FILTER'] = [str(filter_name)] * sources_added
        coord_table['FLUX_uJy'].unit = 'uJy'
        coord_table['FWHM_ARCSEC'].unit = 'arcsec'
        coord_table['LOCAL_SKY_MJysr'].unit = 'MJy/sr'
        coord_table.meta['FILTER'] = str(filter_name)
        coord_table.meta['FLUXUNIT'] = 'uJy'
        coord_table.meta['SRCTYPE'] = source_type
        coord_table.meta['PLACEMNT'] = 'light_profile' if use_light_profile else 'uniform'
        catalog_filename = f"injected_catalog_{Path(fits_file).stem}_{timestamp}.fits"
        catalog_path = Path(output_dir) / catalog_filename
        coord_table.write(catalog_path, format='fits', overwrite=True)
 
        return {
            "message": f"Successfully injected {sources_added} {source_type} sources.",
            "output_fits_file": str(output_path),
            "output_catalog_file": str(catalog_path)
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise e
    
 
def compare_fakes(injected_catalog_file, detected_catalog_file, output_dir='.',
                  min_fake_separation_arcsec=1.5, match_radius_arcsec=0.67,
                  compare_columns=None):
    """
    Uses the injected-source catalog to split your detected catalog into fake-matched and
    real sources, and compares recovered vs. injected properties.
 
    Arguments
    ---------
    injected_catalog_file       : catalog written by inject_sources
    detected_catalog_file       : your photometry catalog (FITS table with RA and DEC columns)
    min_fake_separation_arcsec  : fakes with another fake closer than this are dropped
    match_radius_arcsec         : max distance for a detection to count as a match to a fake
    compare_columns             : dict {column in injected catalog: column in your catalog}
                                  to compare, e.g. {'FLUX_uJy': 'flux_aper', 'FWHM_ARCSEC': 'size'}.
                                  Default: compares flux only (if a flux column is found).
    """
    try:
        fake_path = Path(injected_catalog_file)
        detected_path = Path(detected_catalog_file)
 
        if not fake_path.is_file():
            raise FileNotFoundError(f"Injected catalog not found: {injected_catalog_file}")
        if not detected_path.is_file():
            raise FileNotFoundError(f"Detected catalog not found: {detected_catalog_file}")
 
        fake_table = Table.read(fake_path, format='fits')
        det_table = Table.read(detected_path, format='fits')
        if len(det_table) == 0:
            raise ValueError('Detected catalog is empty')
 
        ra_col = _find_column_case_insensitive(fake_table, ['ra'])
        dec_col = _find_column_case_insensitive(fake_table, ['dec'])
        ra_det_col = _find_column_case_insensitive(det_table, ['ra'])
        dec_det_col = _find_column_case_insensitive(det_table, ['dec'])
        if None in (ra_col, dec_col, ra_det_col, dec_det_col):
            raise ValueError('Could not find RA/DEC columns in both catalogs')
 
        coords_fake_all = SkyCoord(ra=np.array(fake_table[ra_col], dtype=float) * u.deg,
                                   dec=np.array(fake_table[dec_col], dtype=float) * u.deg)
        coords_det = SkyCoord(ra=np.array(det_table[ra_det_col], dtype=float) * u.deg,
                              dec=np.array(det_table[dec_det_col], dtype=float) * u.deg)
 
        # Split detections: a detection is "fake" if it lies within the match radius of any injected source
        _, det_to_fake_d2d, _ = coords_det.match_to_catalog_sky(coords_fake_all)
        is_fake_det = det_to_fake_d2d.arcsec < match_radius_arcsec
 
        # Enforce min fake-fake separation
        fake_table = fake_table.copy()
        coords_fake = coords_fake_all
        if len(coords_fake) > 1:
            _, d2d_nn, _ = coords_fake.match_to_catalog_sky(coords_fake, nthneighbor=2)
            sep_ok = d2d_nn > (min_fake_separation_arcsec * u.arcsec)
            fake_table = fake_table[sep_ok]
            coords_fake = coords_fake[sep_ok]
 
        # For each fake, find the closest detection
        idx_det, d2d_fake, _ = coords_fake.match_to_catalog_sky(coords_det)
        recovered = d2d_fake.arcsec < match_radius_arcsec
 
        rec = fake_table
        rec['DETECTED'] = recovered.astype(int)
        rec['SEP_ARCSEC'] = d2d_fake.arcsec
        rec['DET_INDEX'] = np.where(recovered, idx_det, -1)
 
        # Compare injected vs. recovered properties
        if compare_columns is None:
            det_flux = _get_flux_column(det_table, None)
            compare_columns = {'FLUX_uJy': det_flux} if det_flux else {}
        for in_col, det_col in compare_columns.items():
            in_vals = np.array(rec[in_col], dtype=float)
            det_vals = np.array(det_table[det_col], dtype=float)[idx_det]
            det_vals[~recovered] = np.nan
            rec[f'{in_col}_DET'] = det_vals
            with np.errstate(divide='ignore', invalid='ignore'):
                rec[f'{in_col}_FRAC_DIFF'] = (det_vals - in_vals) / in_vals
 
        # Completeness: logistic fit of detection vs. injected flux
        flux_col = _get_flux_column(rec, 'FLUX_uJy')
        flux = np.array(rec[flux_col], dtype=float)
        good = np.isfinite(flux) & (flux > 0)
        fit_b = fit_c = None
        try:
            popt, _ = curve_fit(_logistic, flux[good], recovered[good].astype(int),
                                p0=[1.0 / max(np.median(flux[good]), 1e-6), np.median(flux[good])], maxfev=5000)
            fit_b, fit_c = float(popt[0]), float(popt[1])
        except Exception:
            print('Logistic fit failed; completeness fit skipped.')
 
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        stem = detected_path.stem
        recovery_path = Path(output_dir) / f"ast_recovery_{stem}_{timestamp}.fits"
        real_path = Path(output_dir) / f"{stem}_no_fakes_{timestamp}.fits"
        print("Recovery path:", recovery_path)
        print("Real path:", real_path)
        # rec.write(recovery_path, format='fits', overwrite=True)
        # det_table[~is_fake_det].write(real_path, format='fits', overwrite=True)
 
        return {
            'num_fake_total': int(len(coords_fake_all)),
            'num_fake_after_filter': int(len(rec)),
            'num_detected': int(np.sum(recovered)),
            'num_detections_matched_to_fakes': int(np.sum(is_fake_det)),
            'num_detections_real': int(np.sum(~is_fake_det)),
            'fit_b': fit_b,
            'fit_c': fit_c,
            'recovery_table_file': str(recovery_path),
            'real_detections_file': str(real_path),
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise e
 

def compute_ast_plot(params):
    try:
        fake_path = Path(params.fakeCatalogFile)
        detected_path = Path(params.detectedCatalogFile)

        if not fake_path.is_file():
            raise FileNotFoundError(f"Fake catalog not found: {params.fakeCatalogFile}")
        if not detected_path.is_file():
            raise FileNotFoundError(f"Detected catalog not found: {params.detectedCatalogFile}")

        fake_table = Table.read(fake_path, format='fits')
        det_table = Table.read(detected_path, format='fits')

        ra_col = _find_column_case_insensitive(fake_table, ['RA'])
        dec_col = _find_column_case_insensitive(fake_table, ['DEC'])
        if ra_col is None or dec_col is None:
            raise ValueError('Could not find RA/DEC columns in fake catalog')

        flux_col = _get_flux_column(fake_table, params.fluxColumn)
        if flux_col is None:
            raise ValueError('Could not determine flux column in fake catalog')

        # Helper that computes AST for provided subset tables
        def compute_for_subset(fake_subset: Table, det_subset: Table, galaxy_name: Optional[str], color_vals: Optional[np.ndarray]):
            ra_fake = np.array(fake_subset[ra_col], dtype=float)
            dec_fake = np.array(fake_subset[dec_col], dtype=float)
            flux_fake_vals = np.array(fake_subset[flux_col], dtype=float)

            coords_fake_all = SkyCoord(ra=ra_fake * u.deg, dec=dec_fake * u.deg)
            ra_det_col = _find_column_case_insensitive(det_subset, ['RA'])
            dec_det_col = _find_column_case_insensitive(det_subset, ['DEC'])
            if ra_det_col is None or dec_det_col is None:
                raise ValueError('Could not find RA/DEC columns in detected catalog')
            coords_det_all = SkyCoord(ra=np.array(det_subset[ra_det_col], dtype=float) * u.deg,
                                      dec=np.array(det_subset[dec_det_col], dtype=float) * u.deg)

            # Overlap filtering
            if len(coords_det_all) > 0 and len(coords_fake_all) > 0:
                _, fake_to_det_d2d, _ = coords_fake_all.match_to_catalog_sky(coords_det_all)
                keep_fake_mask = fake_to_det_d2d < (params.overlapRadiusDeg * u.deg)
                coords_fake = coords_fake_all[keep_fake_mask]
                flux_fake = flux_fake_vals[keep_fake_mask]
                _, det_to_fake_d2d, _ = coords_det_all.match_to_catalog_sky(coords_fake_all)
                keep_det_mask = det_to_fake_d2d < (params.overlapRadiusDeg * u.deg)
                coords_det = coords_det_all[keep_det_mask]
            else:
                coords_fake = coords_fake_all
                flux_fake = flux_fake_vals
                coords_det = coords_det_all

            # Enforce min fake-fake separation
            if len(coords_fake) > 1:
                _, d2d_nn, _ = coords_fake.match_to_catalog_sky(coords_fake, nthneighbor=2)
                sep_ok = d2d_nn > (params.minFakeSeparationArcsec * u.arcsec)
                coords_fake = coords_fake[sep_ok]
                flux_fake = flux_fake[sep_ok]
                color_vals = color_vals[sep_ok] if color_vals is not None else None

            # Detection vector
            if len(coords_fake) == 0:
                return None
            idx_match, d2d_match, _ = coords_det.match_to_catalog_sky(coords_fake)
            detected_vec = np.zeros(len(coords_fake), dtype=int)
            within = d2d_match.arcsec < params.matchRadiusArcsec
            detected_indices = np.unique(idx_match[within])
            detected_vec[detected_indices] = 1

            # Valid flux
            good = np.isfinite(flux_fake) & (flux_fake > 0)
            flux = flux_fake[good]
            detection = detected_vec[good]
            
            color_payload = None
            if color_vals is not None:
                color_payload = color_vals[good].tolist()

            if flux.size == 0:
                return None

            popt, _ = curve_fit(_logistic, flux, detection, p0=[1.0 / max(np.median(flux), 1e-6), np.median(flux)], maxfev=5000)


            b_fit = float(popt[0])
            c_fit = float(popt[1])
            f_sorted = np.sort(flux)
            grid = np.linspace(f_sorted[0], f_sorted[-1], 200) if f_sorted.size > 200 else f_sorted
            curve_y = _logistic(grid, b_fit, c_fit)

            max_scatter = 5000
            if flux.size > max_scatter:
                idxs = np.linspace(0, flux.size - 1, max_scatter, dtype=int)
                flux_payload = flux[idxs].tolist()
                detect_payload = detection[idxs].tolist()
                if color_payload is not None:
                    color_payload = np.array(color_payload)[idxs].tolist()
            else:
                flux_payload = flux.tolist()
                detect_payload = detection.tolist()

            return {
                'galaxy_name': galaxy_name,
                'num_fake_total': int(len(fake_subset)),
                'num_fake_after_filter': int(len(coords_fake)),
                'num_detected': int(np.sum(detected_vec)),
                'fit_b': b_fit,
                'fit_c': c_fit,
                'scatter_flux': flux_payload,
                'scatter_detection': detect_payload,
                'scatter_color': color_payload,
                'curve_flux': grid.tolist(),
                'curve_detection': curve_y.tolist(),
            }

        # If both have galaxy columns, compute per common galaxy; else single group
        galaxy_col_fake = _find_column_case_insensitive(fake_table, ['GALAXY', 'galaxy'])
        galaxy_col_det = _find_column_case_insensitive(det_table, ['GALAXY', 'galaxy'])
        
        color_col = _find_column_case_insensitive(fake_table, [params.colorColumn]) if params.colorColumn else None
        color_data = np.array(fake_table[color_col], dtype=float) if color_col else None

        groups = []
        if galaxy_col_fake and galaxy_col_det:
            fake_gs = set(str(v).strip() for v in fake_table[galaxy_col_fake])
            det_gs = set(str(v).strip() for v in det_table[galaxy_col_det])
            common = sorted(list(fake_gs & det_gs))
            for g in common:
                mask_fake = np.array([str(v).strip() == g for v in fake_table[galaxy_col_fake]], dtype=bool)
                mask_det = np.array([str(v).strip() == g for v in det_table[galaxy_col_det]], dtype=bool)
                
                color_subset = color_data[mask_fake] if color_data is not None else None
                res = compute_for_subset(fake_table[mask_fake], det_table[mask_det], g, color_subset)
                if res is not None:
                    groups.append(res)
        else:
            res = compute_for_subset(fake_table, det_table, None, color_data)
            if res is not None:
                groups.append(res)

        ra_fake = np.array(fake_table[ra_col], dtype=float)
        dec_fake = np.array(fake_table[dec_col], dtype=float)
        flux_fake = np.array(fake_table[flux_col], dtype=float)

        # Coordinates for both catalogs
        coords_fake_all = SkyCoord(ra=ra_fake * u.deg, dec=dec_fake * u.deg)
        ra_det_col = _find_column_case_insensitive(det_table, ['RA'])
        dec_det_col = _find_column_case_insensitive(det_table, ['DEC'])
        if ra_det_col is None or dec_det_col is None:
            raise ValueError('Could not find RA/DEC columns in detected catalog')
        coords_det_all = SkyCoord(ra=np.array(det_table[ra_det_col], dtype=float) * u.deg,
                                  dec=np.array(det_table[dec_det_col], dtype=float) * u.deg)

        # Restrict to overlapping sky regions (within overlapRadiusDeg)
        # Keep only fakes near any detected
        if len(coords_det_all) > 0 and len(coords_fake_all) > 0:
            fake_to_det_idx, fake_to_det_d2d, _ = coords_fake_all.match_to_catalog_sky(coords_det_all)
            keep_fake_mask = fake_to_det_d2d < (params.overlapRadiusDeg * u.deg)
            coords_fake = coords_fake_all[keep_fake_mask]
            flux_fake = flux_fake[keep_fake_mask]
            # Also keep only detected near any fake
            det_to_fake_idx, det_to_fake_d2d, _ = coords_det_all.match_to_catalog_sky(coords_fake_all)
            keep_det_mask = det_to_fake_d2d < (params.overlapRadiusDeg * u.deg)
            coords_det = coords_det_all[keep_det_mask]
        else:
            coords_fake = coords_fake_all
            coords_det = coords_det_all

        # Drop too-close fakes via nearest neighbor distance (on filtered fakes)
        if len(coords_fake) > 1:
            idx_nn, d2d_nn, _ = coords_fake.match_to_catalog_sky(coords_fake, nthneighbor=2)
            sep_ok = d2d_nn > (params.minFakeSeparationArcsec * u.arcsec)
            coords_fake = coords_fake[sep_ok]
            flux_fake = flux_fake[sep_ok]
        # For each detected source, find closest fake
        idx_match, d2d_match, _ = coords_det.match_to_catalog_sky(coords_fake)
        detected = np.zeros(len(coords_fake), dtype=int)
        within = d2d_match.arcsec < params.matchRadiusArcsec
        # The indices in idx_match refer to coords_fake; set those as detected where within threshold
        detected_indices = np.unique(idx_match[within])
        detected[detected_indices] = 1

        # Filter to positive finite flux values
        good = np.isfinite(flux_fake) & (flux_fake > 0)
        flux = flux_fake[good]
        detection = detected[good]
        if flux.size == 0:
            raise ValueError('No valid flux values after filtering')

        # Logistic fit
        popt, _ = curve_fit(_logistic, flux, detection, p0=[1.0 / max(np.median(flux), 1e-6), np.median(flux)], maxfev=5000)


        b_fit = float(popt[0])
        c_fit = float(popt[1])

        # Prepare curve on sorted flux grid
        f_sorted = np.sort(flux)
        # sample at up to 200 points for front-end plotting
        if f_sorted.size > 200:
            grid = np.linspace(f_sorted[0], f_sorted[-1], 200)
        else:
            grid = f_sorted
        curve_y = _logistic(grid, b_fit, c_fit)

        # Limit scatter payload to avoid huge responses
        max_scatter = 5000
        if flux.size > max_scatter:
            idxs = np.linspace(0, flux.size - 1, max_scatter, dtype=int)
            flux_payload = flux[idxs].tolist()
            detect_payload = detection[idxs].tolist()
        else:
            flux_payload = flux.tolist()
            detect_payload = detection.tolist()

        return {
            'flux_column': flux_col,
            'groups': groups,
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise e