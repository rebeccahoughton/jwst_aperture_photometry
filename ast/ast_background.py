import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS

from ast_inject import (load_error_map)



def local_background_stats(data, err_map, x, y, inner_r=10, outer_r=20):
    """Measure local background level and noise in an annulus around (x, y)."""
    ny, nx = data.shape
    yy, xx = np.ogrid[:ny, :nx]
    r = np.sqrt((xx - x)**2 + (yy - y)**2)
    annulus = (r >= inner_r) & (r < outer_r) & np.isfinite(data) & np.isfinite(err_map)
 
    sky_pixels = data[annulus]
    err_pixels = err_map[annulus]
 
    if sky_pixels.size < 10:
        return 0.0, float(np.nanmedian(err_map)), float(np.nanmedian(err_map)), sky_pixels.size
 
    return (float(np.median(sky_pixels)),
            float(np.std(sky_pixels)),
            float(np.median(err_pixels)),
            sky_pixels.size)


def make_background_noise(mode, shape, sigma=None, sky=None, sci=None, err=None, corner=None,
                    cat_x=None, cat_y=None, cat_snr=None, snr_min=10,
                    step=None, seed=1097):
    """
    Make a background image to inject artificial sources into.

    mode : int
        1 = blank (zeros)
        2 = Gaussian noise with a given sigma
        3 = Gaussian noise with sigma measured from an empty region of science image
        4 = a real patch of image containing the fewest high-SNR catalogue sources
        5 = just the error map as a background
    shape   : (ny, nx) of the output image
    sigma   : noise level for mode 2 (same units as your images)
    corner  : (y0, x0) bottom-left pixel of the region to use in sci/err (modes 3, 5)
    cat_x, cat_y, cat_snr : catalogue pixel positions (0-indexed) and SNR (mode 4)
    snr_min : sources above this SNR count as 'high SNR' (mode 4)
    step    : search step in pixels for mode 4 (default: half the patch size)
    """
    rng = np.random.default_rng(seed)
    ny, nx = shape

    # Properly blank
    if mode == 1:
        return np.zeros(shape)

    # Gaussian with given sigma
    if mode == 2:
        if sky == None or sigma == None:
            raise ValueError("Please provide 'sky' (flux in MJy/sr for JWST or Jy for HST) and 'sigma' paramaters to use this mode.")
        return rng.normal(sky, sigma, shape)

    # Gaussian from measured region of sky
    if mode == 3:
        if corner is None:
            corner = find_empty_region(sci, shape, cat_x, cat_y, cat_snr, snr_min, step)
        y0, x0 = corner
        region = sci[y0:y0 + ny, x0:x0 + nx]
        _, med, std = sigma_clipped_stats(region, sigma=3)
        print(f'Mode 3: measured sky = {med:.4g}, sigma = {std:.4g}')
        return rng.normal(med, std, shape)

    if mode == 4:
        if corner is None:
            corner = find_empty_region(sci, shape, cat_x, cat_y, cat_snr, snr_min, step)
        y0, x0 = corner
        return sci[y0:y0 + ny, x0:x0 + nx].copy()

    if mode == 5:
        if corner is None:
            corner = find_empty_region(sci, shape, cat_x, cat_y, cat_snr, snr_min, step)
        y0, x0 = corner
        e = err[y0:y0 + ny, x0:x0 + nx]
        e = np.where(np.isfinite(e), e, 0)  # NaN error -> no noise added there
        return rng.normal(sky, e)

    raise ValueError('mode must be 1 (blank), 2 (Gaussian: random), 3 (Gaussian: from data), 4 (image) or 5 (error map)')



def make_blank_image(output_path, nx, ny, pixel_scale_arcsec, mode=1, noise_sigma=None, sky=0.0,
                     file=None, ra=0.0, dec=0.0, seed=3351):
    """
    Writes a background image in MJy/sr.

    mode : 1 = blank
           2 = Gaussian noise with noise_sigma, around sky
           3 = Gaussian noise with sky and sigma measured from `file` (sigma-clipped)
           4 = the ERR map of `file`
    nx, ny             : image size in pixels (mode 4 uses the size of `file`)
    pixel_scale_arcsec : 0.031 (NIRCam SW), 0.063 (NIRCam LW) or 0.11 (MIRI); modes 3, 4 use `file`'s
    ra, dec            : sky position of the image centre (deg)
    """
    rng = np.random.default_rng(seed)
    data = np.zeros((ny, nx), dtype=np.float32)

    # Check that 'mode' is valid
    if mode not in (1, 2, 3, 4):
        raise ValueError('mode must be 1 (blank), 2 (Gaussian: random), 3 (Gaussian: from data) or 4 (image)')

    if mode in (1, 4):
        noise_sigma, sky = 0, 0  # not used, so don't record them in the header

    if mode in (3, 4):
        # File cannot be none
        if file is None:
            raise ValueError("Please provide a 'file' parameter to use mode 3 (Gaussian noise from data) or 4 (use image error map).")
        sci_data, err_map, wcs, sci_header, pix_area_sr = load_error_map(file, sci_ext='SCI', err_ext='ERR', wht_ext='WHT')
        pixel_scale_arcsec = np.sqrt(pix_area_sr) * 206264.806

    if mode == 2:
        data += rng.normal(sky, noise_sigma or 0, data.shape)

    elif mode == 3:
        good = np.isfinite(sci_data) & (sci_data != 0)  # skip pixels outside the mosaic
        _, sky, noise_sigma = sigma_clipped_stats(sci_data[good], sigma=3, maxiters=None)
        print(f'Measured sky = {sky:.4g}, sigma = {noise_sigma:.4g}')
        data += rng.normal(sky, noise_sigma, data.shape)

    elif mode == 4:
        ny, nx = sci_data.shape
        data = err_map

    # Get the rest of the info for the header
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crpix = [(nx + 1) / 2, (ny + 1) / 2]
    w.wcs.crval = [ra, dec]
    w.wcs.cdelt = [-pixel_scale_arcsec / 3600, pixel_scale_arcsec / 3600]
    w.wcs.cunit = ['deg', 'deg']

    header = w.to_header()
    header['BUNIT'] = 'MJy/sr'
    header['PIXAR_SR'] = (pixel_scale_arcsec / 206264.806) ** 2
    header['BGMODE'] = (mode, '1 blank, 2 gauss, 3 measured, 4 ERR map')
    header['NOISESIG'] = (float(noise_sigma or 0), 'Gaussian noise sigma [MJy/sr]')
    header['BGSKY'] = (float(sky), 'Sky level [MJy/sr]')

    fits.writeto(output_path, np.asarray(data, dtype=np.float32), header, overwrite=True)
    return output_path


def make_blank_image_old(output_path, nx, ny, pixel_scale_arcsec, file=None, noise_sigma=None,
                     ra=0.0, dec=0.0, seed=3351):
    """
    Writes a blank (optionally Gaussian-noise / physical noise) image in MJy/sr.

    nx, ny             : image size in pixels
    pixel_scale_arcsec : 0.031 (NIRCam SW), 0.063 (NIRCam LW) or 0.11 (MIRI)
    noise_sigma        : None or 0 = no noise, otherwise Gaussian sigma in MJy/sr
    ra, dec            : sky position of the image centre (deg)
    """

    data = np.zeros((ny, nx), dtype=np.float32)
    if not file:
        rng = np.random.default_rng(seed)
        if noise_sigma:
            data += rng.normal(0, noise_sigma, data.shape).astype(np.float32)
    else:
        sci_data, err_map, wcs, sci_header, pix_area_sr = load_error_map(file, sci_ext='SCI', err_ext='ERR', wht_ext='WHT')
        nx = np.shape(sci_data)[0]
        ny = np.shape(sci_data)[1]
        data = err_map

    # Get the rest of the info for the header
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crpix = [(nx + 1) / 2, (ny + 1) / 2]
    w.wcs.crval = [ra, dec]
    w.wcs.cdelt = [-pixel_scale_arcsec / 3600, pixel_scale_arcsec / 3600]
    w.wcs.cunit = ['deg', 'deg']

    header = w.to_header()
    header['BUNIT'] = 'MJy/sr'
    header['PIXAR_SR'] = (pixel_scale_arcsec / 206264.806) ** 2
    header['NOISESIG'] = (float(noise_sigma or 0), 'Gaussian noise sigma [MJy/sr]')

    fits.writeto(output_path, data, header, overwrite=True)
    return output_path