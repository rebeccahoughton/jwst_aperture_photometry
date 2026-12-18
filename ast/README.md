# Artificial star cluster tests in PHANGS galaxies

A Python package for performing artificial cluster tests. Inject artifial clusters into HST (in progress)/JWST images (either blank, noisy, or science), run aperture photometry using `rphot` on them, and measure how well the clusters are recovered.

## Overview

## Synthetic cluster properties

The clusters used for this work come from Tanchon et al. (in preparation). The cluster database contains masses, ages, metallicities, attenuation, and synthetic photometry for a grid of 10,000 star clusters, with ages from 100 to 10^6 Myr. All cluster fluxes in this database were computed at a distance of 10 Mpc.

This cluster grid is randomly sampled to obtain the sample of sources to inject. Each cluster is drawn only once, and is injected self-consistently across all bands defined in the config file (i.e. with the same coordinates, profile, intrinsic size, and physical properties). 

## Repository structure

## Usage

1. Set the paths in ast_local.toml and the parameters in inject_config.toml.
2. python run_injection.py: makes the blank images, the injected images and catalogues, and the QA plots.
3. Run python run_and_recover.py to make the photometry catalogues, recovery tables and plots.

### Modifying the config files

Similarly to rphot, the ACT module uses two config files to pass parameters to the script: act_config.toml and act_local.toml. The variables set in each of these files include, but are not limited to:

act_config.toml
- Bands for which to run the injection and recovery, 
- Input parameters for the cluster properties and profiles, 
- Paths to the synthetic cluster tables (**might move to local**),
- Region parameters, for zooming in on a specific subsection of the image, for example, centers, 
- Placement of clusters in the image (i.e. whether they should follow a set light profile or be injected randomly),
- The output directory (**again, should probably move to local**),
- The mode and noise properties of the image, if creating and injecting into blanks.

act_local.toml
- Directories (ast, output, PSFs, science files, photometry configs)

### Injecting clusters into blank images



Injecting into a blank image has four modes:
- **Mode 1:** Creates a completely blank file to use.
- **Mode 2:** Adds Gaussian noise distributed around `sky` (mean) with `sigma` (standard deviation)
- **Mode 3:** Adds Gaussian noise distributed around the sigma clipped mean of a science image given as an argument, with a standard deviation also computed from the science image. 
- **Mode 4:** Uses the error map of a science image. 

### Injecting clusters into science data

The first step is to inject the clusters into an image. 

From a terminal, run

```python run_injection.py```

This will produce one fits file containing the image with injected clusters, and one table of the injected source properties (including position, flux, profile, FWHM, effective radius, mass, age, attenuation, metallicity). 

### Comparative photometry and recovery

We then perform photometry on the image before injecting artificial clusters and after injecting artificial clusters.

To do this, run

```python run_recovery.py```

**Recovery**: a fake source is recovered only if:
1. The detection lies within `MATCH_RADIUS_ARCSEC` of its injectded position, 
2. The detection appears in the image with injected clusters, but not in the original image, 
3. Its SNR is at least `MIN_SNR` (cut applied to both before and after detections),
4. |m_measured − m_injected| ≤ `MAX_DMAG`.

Each fake cluster gets assigned a status `recovered`, `no new detection`, or `flux mismatch`.

## Outputs (all in `out_dir`)
 
| File | Contents |
|---|---|
| `<image>_with_fakes_<type>.fits` | Injected image, one per band |
| `injected_catalog_<image>_<type>_for_fph.fits` | Injected clusters, one per band. Includes `ID`, `x_center`/`y_center` (0-based pixels of that band), `ra`/`dec`, `FLUX_uJy`, size, profile, and synthetic properties (age, mass, ...) |
| `photcat_<image>.fits` | Photometry catalogues, before and after injection |
| `recovery_<galaxy>_<band>_<type>.fits` | Injected catalogue with the recovery status of each fake |
| `*.png` | QA plots (below) |

### Completeness metrics

### QA plots

- **Injection:**
  - Original and injected images.
  - Effective radius in pc.
  - Age–mass and colour–magnitude diagrams over contours of the whole synthetic table.
- **Recovery:**
  - Detections before and new after injection.
  - Completeness curves with the 50% limit.
  - Measured vs injected flux and residuals.
  - Outlier cutouts.
  - Flux vs SNR.
  - Residual vs position.
  - Measured vs injected colour.

## Notes
 
- **Crowding.** Injecting many clusters at once adds crowding of its own. For crowded fields, inject
  fewer per image and repeat with different seeds.
- **Image edges.** Sources stay at least half a PSF stamp from the edges. Set `psf_size_arcsec` to
  trim large PSFs and inject closer to the edges.
- **Noiseless blanks (mode 1).** The RMS, the errors and the SNR are all zero or meaningless. Use these
  for flux checks only; use a mode with noise for completeness.
- **No Poisson noise.** Injected clusters have none, so photometric errors of bright fakes are slightly
  underestimated.

## TBD

- Minor re-write of rphot/main so that it can be used with the ACTs directly.

## Requirements
 
numpy, scipy, matplotlib, astropy, and rphot (`pip install -e /path/to/rphot`, or add it to the Python path).
