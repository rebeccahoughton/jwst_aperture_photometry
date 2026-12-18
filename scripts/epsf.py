# =============================================================================
# PART 1: EMPIRICAL PSF (ePSF) GENERATION
# =============================================================================

import os
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import label

from astropy.io import fits
from astropy.table import Table, vstack
from astropy.stats import SigmaClip
from astropy.stats import sigma_clipped_stats
from astropy.nddata import NDData
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy import units as u

from photutils.background import Background2D, MedianBackground
from photutils.detection import IRAFStarFinder
from photutils.psf import (
    extract_stars,
    EPSFBuilder,
    EPSFStars,
)
from photutils.background import MMMBackground, Background2D

"""
===============================================================================
===============================================================================
                              coordinate helpers
===============================================================================
===============================================================================
"""

# region coordinate helpers


def extract_pixel_coords(all_sources, wcs):
    if wcs is not None:
        neighbor_coords = wcs.world_to_pixel(
            SkyCoord(
                ra=all_sources["PHANGS_RA"], dec=all_sources["PHANGS_DEC"]
            )
        )
        all_sources_x, all_sources_y = (
            neighbor_coords[0],
            neighbor_coords[1],
        )
    else:
        all_sources_x, all_sources_y = (
            all_sources["PHANGS_X"],
            all_sources["PHANGS_Y"],
        )
    return all_sources_x, all_sources_y


def downsample_epsf(epsf, oversampling):
    start_idx = oversampling // 2
    native_epsf_data = epsf.data[
        start_idx::oversampling, start_idx::oversampling
    ]
    return native_epsf_data


def trim_epsf(epsf_data, trim=3):
    trimmed_epsf_data = epsf_data.copy()
    if (
        trimmed_epsf_data.shape[0] > 2 * trim
        and trimmed_epsf_data.shape[1] > 2 * trim
    ):
        trimmed_epsf_data[:trim, :] = 0.0
        trimmed_epsf_data[-trim:, :] = 0.0
        trimmed_epsf_data[:, :trim] = 0.0
        trimmed_epsf_data[:, -trim:] = 0.0
    return trimmed_epsf_data


# endregion

"""
===============================================================================
===============================================================================
                             IO helpers
===============================================================================
===============================================================================
"""

# region IO


def load_data(filepath):
    with fits.open(filepath) as hdul:
        # Locate science image and header (scans for 'SCI' or first non-empty 2D data)
        img = None
        hdr = None
        w = None

        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                if hdu.name and "SCI" in hdu.name.upper():
                    img = np.nan_to_num(hdu.data, nan=0.0)
                    hdr = hdu.header
                    break

            if img is None:
                for hdu in hdul:
                    if hdu.data is not None and hdu.data.ndim == 2:
                        img = np.nan_to_num(hdu.data, nan=0.0)
                        hdr = hdu.header
                        break

            if img is None:
                return None

            w = WCS(hdr)

            # Try to extract the official instrument ERR (error) extension
            err_data = None
            for hdu in hdul:
                if (
                    hdu.name
                    and "ERR" in hdu.name.upper()
                    and hdu.data is not None
                ):
                    err_data = np.nan_to_num(hdu.data, nan=0.0)
                    print(f"Found error extension: {hdu.name}")
                    break
            if err_data is None and len(hdul) > 1:
                # Fallback to check other extensions for 2D error maps
                for hdu in hdul:
                    if (
                        hdu.data is not None
                        and hdu.data.ndim == 2
                        and hdu.name
                        and "ERR" in hdu.name.upper()
                    ):
                        err_data = np.nan_to_num(hdu.data, nan=0.0)
                        print(f"Found error extension: {hdu.name}")
                        break
    return img, err_data, w


def get_fake_wcs(epsf_shape, scale):
    fake_wcs = WCS(naxis=2)
    fake_wcs.wcs.crpix = [
        epsf_shape[1] / 2.0 + 0.5,
        epsf_shape[0] / 2.0 + 0.5,
    ]
    fake_wcs.wcs.crval = [0.0, 0.0]
    fake_wcs.wcs.cdelt = [-scale / 3600.0, scale / 3600.0]
    fake_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return fake_wcs


def get_fake_header(epsf_shape, native_pixel_scale, oversampling_factor=1):
    hdr = fits.Header()
    scale = native_pixel_scale / oversampling_factor
    hdr["PIXSCALE"] = (scale, "Pixel scale in arcsec/pixel")
    fake_wcs = get_fake_wcs(epsf_shape, scale)
    hdr.update(fake_wcs.to_header())
    return hdr


def save_epsf_data(
    epsf,
    native_pixel_scale,
    oversampling_factor=1,
    normalize=False,
    downsample=False,
    filename=None,
):
    if downsample:
        psf = downsample_epsf(epsf, oversampling_factor)
        oversampling_factor = 1  # Reset to 1
    else:
        if isinstance(epsf, np.ndarray):
            psf = epsf.copy()
        else:
            psf = epsf.data.copy()

    if normalize:
        # Normalize the native PSF
        psf = psf / np.sum(psf) if np.sum(psf) > 0 else psf

    hdr = get_fake_header(
        psf.data.shape, native_pixel_scale, oversampling_factor
    )

    fits.writeto(
        filename,
        psf,
        header=hdr,
        overwrite=True,
    )


def save_data(
    final_stars_list,
    best_sources_table,
    source_indices,
    image_name,
    wdir,
):
    base_name = os.path.splitext(os.path.basename(image_name))[0]

    # Save cutouts to FITS HDUList
    hdul = fits.HDUList()
    primary_hdu = fits.PrimaryHDU()
    primary_hdu.header["IMSRC"] = (
        os.path.basename(image_name),
        "Source Science Image",
    )
    hdul.append(primary_hdu)

    for idx, star in enumerate(final_stars_list):
        data_hdu = fits.ImageHDU(star.data, name=f"STAR_{idx}_DATA")
        if star.mask is not None:
            mask_hdu = fits.ImageHDU(
                star.mask.astype(np.uint8), name=f"STAR_{idx}_MASK"
            )
        else:
            mask_hdu = fits.ImageHDU(
                np.zeros_like(star.data, dtype=np.uint8),
                name=f"STAR_{idx}_MASK",
            )
        hdul.append(data_hdu)
        hdul.append(mask_hdu)

    fits_out_name = os.path.join(wdir, f"{base_name}_masked_cutouts.fits")
    hdul.writeto(fits_out_name, overwrite=True)
    print(f"Saved final masked cutouts to: {fits_out_name}")

    # Save corresponding rows of the best_sources table
    matched_table = best_sources_table[source_indices]
    table_out_name = os.path.join(
        wdir, f"{base_name}_best_sources_matched.fits"
    )
    matched_table.write(table_out_name, format="fits", overwrite=True)
    print(f"Saved corresponding matched sources to: {table_out_name}")


# endregion

"""
===============================================================================
===============================================================================
                             star sample selection
===============================================================================
===============================================================================
"""

# region Stars sample selection


# The following function should be replaced by the detection function implemented in Rebecca and Remy's github photometry repo, or
# in the case of bands having dolphot runs we can work from the dolphot PSF star list (with pruning, as I have previously done)
# Classification stuff is new and supports which stars to stack, which to mask, what to ignore.
# Parameters would need to be tuned if we ever use this for production.
def detect_and_classify_sources(
    image_data,
    err_data=None,
    wcs=None,
    min_snr=5.0,
    bright_flux_limit=45000.0,
    faint_flux_limit=5.0,
):
    """
    Detects sources using photutils IRAFStarFinder and classifies them into three categories:
    1) Prime point sources for stacking (ideal flux range, clean, point-like).
    2) Quality point sources used for masking (too bright/faint, or slightly crowded).
    3) Extended sources, artifacts, and everything else.

    Incorporates position-dependent background and empirical local noise estimates,
    and utilizes the 'ERR' array when available to compute a local S/N.
    """
    # Compute a 2D position-dependent background and empirical noise map
    sigma_clip = SigmaClip(sigma=3.0)
    bkg_estimator = MedianBackground()
    bkg2d = Background2D(
        image_data,
        box_size=(64, 64),
        filter_size=(3, 3),
        sigma_clip=sigma_clip,
        bkg_estimator=bkg_estimator,
    )

    bkg_map = bkg2d.background
    rms_noise_map = bkg2d.background_rms

    del bkg2d

    # For detection threshold, use a representative global threshold but we will filter dynamically using 2D maps later
    global_threshold = np.median(bkg_map) + (
        min_snr * np.median(rms_noise_map)
    )

    # Subtract 2D background
    bkg_sub = image_data - bkg_map

    del bkg_map

    # Use IRAFStarFinder to detect candidates
    daofind = IRAFStarFinder(
        fwhm=2.5, threshold=global_threshold, roundness_range=(-0.5, 0.5)
    )
    sources = daofind(bkg_sub)

    del bkg_sub

    if sources is None or len(sources) == 0:
        return Table(), Table(), Table()
    else:
        print(f"Found {len(sources)} sources")

    # Create PHANGS-DR5-style coordinates
    sources["PHANGS_X"] = (
        sources["x_centroid"]
        if "x_centroid" in sources.colnames
        else sources["xcentroid"]
    )
    sources["PHANGS_Y"] = (
        sources["y_centroid"]
        if "y_centroid" in sources.colnames
        else sources["ycentroid"]
    )

    if wcs is not None:
        sources["PHANGS_RA"], sources["PHANGS_DEC"] = (
            wcs.pixel_to_world_values(sources["PHANGS_X"], sources["PHANGS_Y"])
        )
    else:
        sources["PHANGS_RA"], sources["PHANGS_DEC"] = (
            sources["PHANGS_X"],
            sources["PHANGS_Y"],
        )

    # add units of degrees to PHANGS_RA and PHANGS_DEC
    sources["PHANGS_RA"].unit = u.deg
    sources["PHANGS_DEC"].unit = u.deg

    # Extract position coordinates
    x_coords = (
        sources["x_centroid"]
        if "x_centroid" in sources.colnames
        else sources["xcentroid"]
    )
    y_coords = (
        sources["y_centroid"]
        if "y_centroid" in sources.colnames
        else sources["ycentroid"]
    )
    coords = np.column_stack((x_coords, y_coords))

    # Calculate distances to nearest neighbors for crowding evaluation using cKDTree for O(N) memory
    tree = cKDTree(coords)
    dists, _ = tree.query(
        coords, k=[2]
    )  # k=2 gets the nearest neighbor distance (excluding self)
    nearest_dist = dists.flatten()

    # Query 2D noise maps and ERR extensions at source centroids
    iy = np.clip(np.round(y_coords).astype(int), 0, image_data.shape[0] - 1)
    ix = np.clip(np.round(x_coords).astype(int), 0, image_data.shape[1] - 1)

    local_rms = rms_noise_map[iy, ix]

    del rms_noise_map

    if err_data is not None:
        # Combine the empirical background noise and instrument 'ERR' extension in quadrature
        local_err = np.sqrt(
            local_rms**2 + np.nan_to_num(err_data[iy, ix], nan=0.0) ** 2
        )
    else:
        local_err = local_rms

    # Compute local, position-dependent S/N ratio
    local_snr = sources["peak"] / local_err

    # Add local_snr directly to the sources table
    sources["local_snr"] = local_snr

    # Evaluate robust sharpness median within the clean flux bounds to guide point-like selection
    peak_fluxes = sources["peak"]
    in_flux_window = (peak_fluxes >= faint_flux_limit) & (
        peak_fluxes <= bright_flux_limit
    )

    if np.any(in_flux_window):
        robust_median_sharp = np.median(sources["sharpness"][in_flux_window])
    else:
        robust_median_sharp = (
            0.7  # Reasonable fallback if no sources fall within limits
        )

    # Point-like selection based on robust sharpness +/- 0.05 around the median, and SNR
    is_point = (np.abs(sources["sharpness"] - robust_median_sharp) <= 0.05) & (
        local_snr >= min_snr
    )
    # Cut on nearest neighbor distance
    is_uncrowded = (
        nearest_dist > 5.0
    )  # safe distance buffer for a clean cutout

    # Classify sources
    cat1_mask = (
        is_point
        & is_uncrowded
        & (sources["peak"] < bright_flux_limit)
        & (sources["peak"] > faint_flux_limit)
    )
    cat2_mask = is_point & (~cat1_mask)
    cat3_mask = ~is_point

    cat1_sources = sources[cat1_mask]
    cat2_sources = sources[cat2_mask]
    cat3_sources = sources[cat3_mask]

    # Filter Category 1 sources: exclude if they lie within 15 pixels of a Category 3 contaminant
    if len(cat1_sources) > 0 and len(cat3_sources) > 0:
        c1_x = (
            cat1_sources["x_centroid"]
            if "x_centroid" in cat1_sources.colnames
            else cat1_sources["xcentroid"]
        )
        c1_y = (
            cat1_sources["y_centroid"]
            if "y_centroid" in cat1_sources.colnames
            else cat1_sources["ycentroid"]
        )
        c3_x = (
            cat3_sources["x_centroid"]
            if "x_centroid" in cat3_sources.colnames
            else cat3_sources["xcentroid"]
        )
        c3_y = (
            cat3_sources["y_centroid"]
            if "y_centroid" in cat3_sources.colnames
            else cat3_sources["ycentroid"]
        )

        c1_coords = np.column_stack((c1_x, c1_y))
        c3_coords = np.column_stack((c3_x, c3_y))

        # Use cKDTree here as well to avoid N*M distance matrix memory consumption
        tree_bad = cKDTree(c3_coords)
        min_dist_to_bad, _ = tree_bad.query(c1_coords, k=1)

        clean_cat1_mask = min_dist_to_bad > 15.0
        cat1_sources = cat1_sources[clean_cat1_mask]

    print(
        f"Detected {len(sources)} sources: Cat 1 (Prime Stacking)={len(cat1_sources)}, Cat 2 (Clean/Other)={len(cat2_sources)}, Cat 3 (Extended/Artifacts)={len(cat3_sources)}"
    )
    return cat1_sources, cat2_sources, cat3_sources


def prepare_stars_for_extraction(img, err_data, w, band):
    # Detect and categorize point sources on the image with ERR data if available
    cat1, cat2, cat3 = detect_and_classify_sources(
        img, err_data=err_data, wcs=w
    )

    if len(cat1) == 0:
        return None
    # Concatenate Cat 1 and Cat 2 together for masking purposes during ePSF build
    all_clean_sources = vstack([cat1, cat2, cat3], join_type="outer")
    # Standardize the coordinate key for photutils to lowercase 'skycoord'
    positions = SkyCoord(
        ra=all_clean_sources["PHANGS_RA"],
        dec=all_clean_sources["PHANGS_DEC"],
    )
    all_clean_sources["skycoord"] = positions

    # Now for the cat1 sources being used for the epsf stack
    star_coords = cat1.copy()
    positions = SkyCoord(
        ra=star_coords["PHANGS_RA"], dec=star_coords["PHANGS_DEC"]
    )
    star_coords["skycoord"] = positions
    valid_sources = star_coords.copy()
    valid_sources.sort("peak")
    valid_sources.reverse()
    # Take at most 250 sources for stacking
    best_sources = valid_sources[:250]
    star_coords = Table()
    star_coords["skycoord"] = best_sources["skycoord"]
    return star_coords, all_clean_sources, best_sources, len(cat1)


# endregion

"""
===============================================================================
===============================================================================
                             star cutout preprocessing
===============================================================================
===============================================================================
"""

# region Star cutout preprocessing


def subtract_background(image_data, cutout_size):
    bkg_estimator = MMMBackground()
    bkg = Background2D(
        image_data,
        (round(cutout_size / 3.0), round(cutout_size / 3.0)),
        filter_size=(3, 3),
        bkg_estimator=bkg_estimator,
    )

    bkg_sub_data = image_data - bkg.background
    return bkg_sub_data


def filter_invalid_stars(stars):
    # Filter out heavily saturated stars
    valid_stars_list = [s for s in stars if np.max(s.data) < 50000]
    if not valid_stars_list:
        raise ValueError(
            "No valid stars found after filtering for saturation."
        )

    # Filter out any stars that have exactly 0.0 values anywhere in their cutout
    valid_stars_list = [s for s in valid_stars_list if np.any(s.data > 0.0)]
    if not valid_stars_list:
        raise ValueError(
            "No valid stars found after filtering for zero values."
        )

    return valid_stars_list


# endregion

"""
===============================================================================
===============================================================================
                             neighbor masking
===============================================================================
===============================================================================
"""

# region Neighbor masking


def get_epsf_segment(epsf_data, threshold_fraction):
    """
    Returns a boolean mask of the ePSF segment containing the peak and
    neighboring contiguous pixels down to threshold_fraction of the peak.
    """
    peak = np.max(epsf_data)
    threshold = peak * threshold_fraction
    mask = epsf_data >= threshold

    # Find contiguous regions
    labeled_array, num_features = label(mask)

    # Find the label of the peak pixel (more robust than geometric center)
    py, px = np.unravel_index(np.argmax(epsf_data), epsf_data.shape)
    center_label = labeled_array[py, px]

    if center_label == 0:
        return mask  # Fallback if peak is somehow below threshold

    return labeled_array == center_label


def mask_neighbors(
    s_target,
    cutout_size,
    dy_seg,
    dx_seg,
    all_sources_x,
    all_sources_y,
):
    cutout_data = s_target.data.copy()
    cutout_x, cutout_y = (
        s_target.center[0],
        s_target.center[1],
    )  # center in original image

    # Mask neighbors using pixel coordinates computed from skycoords via WCS
    dist = np.hypot(all_sources_x - cutout_x, all_sources_y - cutout_y)
    distance_mask = (dist > 2) & (dist < cutout_size)
    selected_sources_x = all_sources_x[distance_mask]
    selected_sources_y = all_sources_y[distance_mask]

    mask = np.zeros_like(cutout_data, dtype=bool)
    # Neighbor found inside or near cutout.
    for sx, sy in zip(selected_sources_x, selected_sources_y):
        # Shift the epsf segment mask to this neighbor's position relative to cutout center
        dx, dy = int(round(sx - cutout_x)), int(round(sy - cutout_y))

        center_y_cutout = cutout_data.shape[0] // 2
        center_x_cutout = cutout_data.shape[1] // 2

        neighbor_y = center_y_cutout + dy
        neighbor_x = center_x_cutout + dx

        mask_y = neighbor_y + dy_seg
        mask_x = neighbor_x + dx_seg

        valid_mask_idx = (
            (mask_y >= 0)
            & (mask_y < cutout_data.shape[0])
            & (mask_x >= 0)
            & (mask_x < cutout_data.shape[1])
        )
        mask[mask_y[valid_mask_idx], mask_x[valid_mask_idx]] = True

    return mask


def update_star_mask(s, mask):
    weights = np.ones_like(s.data) if s.weights is None else s.weights.copy()
    weights[mask] = 0.0
    new_star = deepcopy(s)
    new_star.weights = weights
    new_star.mask = weights <= 0.0
    new_star.flux = new_star.estimate_flux()
    return new_star


def validate_star(star_obj):
    if np.sum(star_obj.weights) > 0:
        star_mask = (
            star_obj.mask
            if star_obj.mask is not None
            else np.zeros_like(star_obj.data, dtype=bool)
        )
        # Prevent QhullError
        cy, cx = (
            star_obj.data.shape[0] // 2,
            star_obj.data.shape[1] // 2,
        )
        if (
            not star_mask[cy, cx]
            and np.sum(~star_mask) >= 0.3 * star_obj.data.size
        ):
            return True
    return False


def define_star_mask(epsf, oversampling, threshold_fraction):
    # Downsample the oversampled ePSF to native resolution for masking
    native_epsf_data = downsample_epsf(epsf, oversampling)
    # Trim the outer three pixels from the current epsf before determining the epsf_segment_mask
    trimmed_epsf_data = trim_epsf(native_epsf_data, trim=3)
    # Get the central segment of the trimmed native ePSF
    epsf_segment_mask = get_epsf_segment(trimmed_epsf_data, threshold_fraction)
    # Reference the mask coordinates to the peak pixel instead of strictly the center

    epsf_segment_y, epsf_segment_x = np.where(epsf_segment_mask)
    py, px = np.unravel_index(
        np.argmax(native_epsf_data), native_epsf_data.shape
    )

    dy_seg = epsf_segment_y - py
    dx_seg = epsf_segment_x - px
    return dy_seg, dx_seg


# endregion

"""
===============================================================================
===============================================================================
                             Postprocessing
===============================================================================
===============================================================================
"""

# region Postprocessing


def subtract_bkg_from_epsf(epsf, native_pixel_scale, oversampling_factor):
    native_psf = downsample_epsf(epsf, oversampling_factor)
    pixel_scale_arcsec = native_pixel_scale

    cy, cx = (
        native_psf.shape[0] / 2.0 - 0.5,
        native_psf.shape[1] / 2.0 - 0.5,
    )
    y_grid, x_grid = np.mgrid[0 : native_psf.shape[0], 0 : native_psf.shape[1]]
    dist_arcsec = np.hypot(x_grid - cx, y_grid - cy) * pixel_scale_arcsec

    # 20 WFC3 pixels here
    outer_mask = dist_arcsec > (20.0 * 0.03962)
    if np.any(outer_mask):
        bkg_mean, _, _ = sigma_clipped_stats(
            native_psf[outer_mask], sigma=3.0, maxiters=10
        )
        native_psf_bkgsub = native_psf - bkg_mean
    else:
        native_psf_bkgsub = native_psf.copy()

    # re-establish unity-sum following sky removal
    bkgsub_sum = np.sum(native_psf_bkgsub)
    if bkgsub_sum != 0:
        native_psf_bkgsub /= bkgsub_sum

    return native_psf_bkgsub


# endregion

"""
===============================================================================
===============================================================================
                                 EPSF Builder
===============================================================================
===============================================================================
"""

# region EPSF Builder


class CustomEPSFBuilder:
    def __init__(
        self,
        filepath,
        star_coords,
        all_clean_sources,
        best_sources,
        img,
        err_data,
        w,
        cutout_size=25,
        native_pixel_scale=0.063,
        oversampling_factor=4,
        band=None,
        galaxy=None,
        wdir=os.getcwd(),
        keep_history=False,
    ):
        self.filepath = filepath
        self.star_coords = star_coords
        self.all_clean_sources = all_clean_sources
        self.best_sources = best_sources
        self.img = img
        self.err_data = err_data
        self.wcs = w
        self.cutout_size = cutout_size
        self.native_pixel_scale = native_pixel_scale
        self.oversampling_factor = oversampling_factor
        self.native_psf_bkgsub = None
        self.epsf = None
        self.galaxy = None
        self.band = band
        self.galaxy = galaxy
        self.wdir = wdir
        self.history = []
        self.keep_history = keep_history

    @classmethod
    def from_file(
        cls,
        filepath,
        cutout_size=25,
        native_pixel_scale=0.063,
        band=None,
        galaxy=None,
        wdir=os.getcwd(),
        oversampling_factor=4,
        keep_history=False,
    ):
        result = load_data(filepath)
        if result is None:
            print(f"Could not find 2D image data in {filepath}. Skipping.")
            return None
        img, err_data, wcs = result

        result = prepare_stars_for_extraction(img, err_data, wcs, band)
        if result is None:
            print(
                f"No suitable point sources found for stacking in {band}. Skipping."
            )
            return None
        else:
            print(
                f"Found {result[-1]} suitable point sources for stacking in {band}."
            )
        star_coords, all_clean_sources, best_sources, _ = result
        return cls(
            filepath,
            star_coords,
            all_clean_sources,
            best_sources,
            img,
            err_data,
            wcs,
            cutout_size=cutout_size,
            native_pixel_scale=native_pixel_scale,
            band=band,
            galaxy=galaxy,
            wdir=wdir,
            oversampling_factor=oversampling_factor,
            keep_history=keep_history,
        )

    def _do_iteration(
        self,
        oversampling,
        threshold_fraction,
        iteration,
        epsf,
        epsf_builder,
        valid_stars_list,
        all_sources,
        cutout_size,
        bkg_sub_data,
        wcs,
    ):
        print(
            f"Iteration {iteration}: Masking neighbors with threshold {threshold_fraction}x peak..."
        )

        # define the epsf segment mask for neighbor masking
        dy_seg, dx_seg = define_star_mask(
            epsf, oversampling, threshold_fraction
        )

        new_valid_stars_list = []
        source_indices = []

        # find pixel coordinates of all sources for masking
        all_sources_x, all_sources_y = extract_pixel_coords(all_sources, wcs)

        for s_idx, s in enumerate(valid_stars_list):
            updated_mask = mask_neighbors(
                s,
                cutout_size,
                dy_seg,
                dx_seg,
                all_sources_x=all_sources_x,
                all_sources_y=all_sources_y,
            )
            star_obj = update_star_mask(s, updated_mask)
            valid = validate_star(star_obj)
            if valid:
                new_valid_stars_list.append(star_obj)
                source_indices.append(s_idx)

        if not new_valid_stars_list:
            print("All stars were completely masked out! Stopping iterations.")
            return None

        final_stars_list = new_valid_stars_list

        # Re-run EPSF Builder with the new masked stars
        try:
            epsf, fitted_stars = epsf_builder(EPSFStars(new_valid_stars_list))
        except Exception as e:
            print(
                f"EPSFBuilder failed on iteration {iteration} with error: {e}. Stopping."
            )
            return None

        # plt.show()
        return epsf, fitted_stars, final_stars_list, source_indices

    def _build_epsf(
        self,
        image_data,
        star_coords,
        all_sources,
        best_sources_table=None,
        image_name="image",
        wcs=None,
        cutout_size=25,
        maxiters=10,
        oversampling=4,
        wdir=os.getcwd(),
        initial_threshold_fraction=0.25,
        max_masking_iters=4,
        convergence_threshold=0.0015,
    ):
        """
        Extracts cutouts at specified coordinates (either pixel or skycoord),
        performs background subtraction, iteratively builds an ePSF with some neighbor masking, saves final
        masked cutouts and corresponding source table rows to disk.
        """

        print(f"Extracting {len(star_coords)} potential PSF stars...")

        # Initialize NDData with WCS information so photutils can resolve 'skycoord' columns
        nddata = NDData(data=image_data, wcs=wcs)
        stars = extract_stars(nddata, star_coords, size=cutout_size)
        valid_stars_list = filter_invalid_stars(stars)
        valid_ids = {s.id_label for s in valid_stars_list}

        # Re-initialize NDData with bkg_sub_data
        bkg_sub_data = subtract_background(image_data, cutout_size)
        nddata = NDData(data=bkg_sub_data, wcs=wcs)
        stars = extract_stars(nddata, star_coords, size=cutout_size)
        valid_stars_list = [s for s in stars if s.id_label in valid_ids]

        # Plot all the valid stars
        all_sources_x, all_sources_y = extract_pixel_coords(all_sources, wcs)

        print("Iteration 0: Initial ePSF build...")
        sigclip = SigmaClip(sigma=2.5, maxiters=5)
        epsf_builder = EPSFBuilder(
            oversampling=oversampling,
            maxiters=maxiters,
            sigma_clip=sigclip,
            progress_bar=False,
            smoothing_kernel="quadratic",
            recentering_boxsize=(3, 3),
            recentering_maxiters=1,
        )
        epsf, fitted_stars = epsf_builder(EPSFStars(valid_stars_list))

        self._record(0, epsf, valid_stars_list)
        self.plot_context = {
            "all_sources_x": all_sources_x,
            "all_sources_y": all_sources_y,
            "cutout_size": cutout_size,
        }
        # pre-iteration setup
        threshold_fraction = initial_threshold_fraction
        prev_epsf_data = epsf.data.copy()
        # Keep track of which input stars map to final built stars
        final_stars_list = valid_stars_list

        for iteration in range(1, max_masking_iters + 1):
            result = self._do_iteration(
                oversampling=oversampling,
                threshold_fraction=threshold_fraction,
                iteration=iteration,
                epsf=epsf,
                valid_stars_list=valid_stars_list,
                all_sources=all_sources,
                cutout_size=cutout_size,
                bkg_sub_data=bkg_sub_data,
                wcs=wcs,
                epsf_builder=epsf_builder,
            )
            if result is None:
                break

            epsf, fitted_stars, final_stars_list, source_indices = result

            # Check convergence
            peak = np.max(epsf.data)
            max_diff = np.max(np.abs(epsf.data - prev_epsf_data))

            self._record(
                iteration,
                epsf,
                final_stars_list,
                threshold_fraction=threshold_fraction,
                rel_change=max_diff / np.max(epsf.data),
            )

            if max_diff < convergence_threshold * peak:
                print("Convergence reached: max change < 0.0015 of peak.")
                break

            prev_epsf_data = epsf.data.copy()
            threshold_fraction /= 2.0

        # --- SAVE FINAL MASKED CUTOUTS AND BEST_SOURCES ROWS TO DISK ---
        if final_stars_list and best_sources_table is not None:
            save_data(
                final_stars_list,
                best_sources_table,
                source_indices,
                image_name,
                wdir,
            )

        return epsf, fitted_stars

    def build_epsf(self):
        self.epsf, _ = self._build_epsf(
            self.img,
            self.star_coords,
            self.all_clean_sources,
            best_sources_table=self.best_sources,
            image_name=self.filepath,
            wcs=self.wcs,
            cutout_size=self.cutout_size,
            oversampling=self.oversampling_factor,
            wdir=self.wdir,
        )
        print(f"Computing background-subtracted native PSF for {self.band}...")
        self.native_psf_bkgsub = subtract_bkg_from_epsf(
            self.epsf, self.native_pixel_scale, self.oversampling_factor
        )

    def _record(
        self, iteration, epsf, stars, threshold_fraction=None, **extra
    ):
        if not self.keep_history:
            return
        self.history.append(
            {
                "iteration": iteration,
                "epsf_data": epsf.data.astype(np.float32),
                "stars": list(stars),
                "n_stars": len(stars),
                "threshold_fraction": threshold_fraction,
                **extra,
            }
        )

    def save_results(self):
        print(f"Saving {self.band} oversampled ePSF...")
        save_epsf_data(
            self.epsf,
            self.native_pixel_scale,
            self.oversampling_factor,
            filename=os.path.join(
                self.wdir,
                f"{self.galaxy}_epsf_{self.band}_oversampled{self.oversampling_factor}.fits",
            ),
        )

        print(f"Saving {self.band} ePSF downsampled to native resolution...")

        save_epsf_data(
            self.epsf,
            self.native_pixel_scale,
            oversampling_factor=self.oversampling_factor,
            normalize=True,
            downsample=True,
            filename=os.path.join(
                self.wdir, f"{self.galaxy}_epsf_{self.band}_native.fits"
            ),
        )

        print(
            f"Saving {self.band} bkg-sub ePSF downsampled to native resolution..."
        )
        save_epsf_data(
            self.native_psf_bkgsub,
            self.native_pixel_scale,
            oversampling_factor=1,  # Already downsampled
            filename=os.path.join(
                self.wdir, f"{self.galaxy}_epsf_{self.band}_native_bkgsub.fits"
            ),
        )


# endregion


if __name__ == "__main__":
    # Example usage of the CustomEPSFBuilder class
    # filepath = "path_to_your_image.fits"  # Replace with your FITS file path
    # builder = CustomEPSFBuilder(filepath, band="F160W", galaxy="NGC1234")
    # builder.build_epsf()
    # builder.save_results()
    pass
    # endregion
