import os
from scripts.epsf import CustomEPSFBuilder
from scripts.epsf_qa import run_qa
from scripts.epsf_config import wdir, drive_dir

from astropy.io import fits
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import tarfile
import shutil


def handle_previous_run(wdir, galaxy):
    # Remove any existing epsf output files
    wipefiles = glob.glob(os.path.join(wdir, f"*{galaxy}*epsf*"))
    for f in wipefiles:
        os.remove(f)


def unpack_files(band_patterns, galaxy, wdir):
    missing_any = False
    for pattern in list(band_patterns.values()):
        if not [
            f
            for f in glob.glob(pattern)
            if "epsf" not in os.path.basename(f).lower()
            and "ecluster" not in os.path.basename(f).lower()
            and "best_sources_matched" not in os.path.basename(f).lower()
            and "masked_cutouts" not in os.path.basename(f).lower()
        ]:
            missing_any = True
            break

    if missing_any:
        print("Unpacking tar files from Drive...")
        tar_file = os.path.join(wdir, f"{galaxy}_2107_jwst_images.tar.gz")
        if os.path.exists(tar_file):
            os.system(f"cd {wdir} && tar -xf {tar_file}")


def get_band_file(pattern):
    files = [
        f
        for f in glob.glob(pattern)
        if "epsf" not in os.path.basename(f).lower()
        and "ecluster" not in os.path.basename(f).lower()
        and "best_sources_matched" not in os.path.basename(f).lower()
        and "masked_cutouts" not in os.path.basename(f).lower()
    ]
    if files:
        return files[0]
    return


def get_configuration(band):
    nircam_sw_filters = [
        "F070W",
        "F090W",
        "F115W",
        "F140M",
        "F150W",
        "F150W2",
        "F162M",
        "F164N",
        "F182M",
        "F187N",
        "F200W",
        "F210M",
        "F212N",
    ]
    nircam_lw_filters = [
        "F250M",
        "F277W",
        "F300M",
        "F322W2",
        "F323N",
        "F335M",
        "F356W",
        "F360M",
        "F405N",
        "F410M",
        "F430M",
        "F444W",
        "F460M",
        "F466N",
        "F470N",
        "F480M",
    ]
    cutout_size = 31 if band in nircam_sw_filters else 19
    native_pixel_scale = 0.031 if band in nircam_sw_filters else 0.063
    return cutout_size, native_pixel_scale


def plot_espf_model(epsf_data, basename):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left Panel: Linear Min-Max Scaling
    vmin_lin = np.nanmin(epsf_data)
    vmax_lin = np.nanmax(epsf_data)
    im1 = axes[0].imshow(
        epsf_data,
        origin="lower",
        cmap="viridis",
        vmin=vmin_lin,
        vmax=vmax_lin,
    )
    axes[0].set_title(f"{basename}\nLinear Min-Max Scaling")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    # Right Panel: Log Scaling
    # We must ensure the minimum value is strictly positive for LogNorm.
    vmax_log = vmax_lin
    vmin_log = max(vmax_log * 1e-4, 1e-8)  # Limit dynamic range safely above 0

    im2 = axes[1].imshow(
        epsf_data,
        origin="lower",
        cmap="viridis",
        norm=LogNorm(vmin=vmin_log, vmax=vmax_log),
    )
    axes[1].set_title(f"{basename}\nLog Scaling")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()


def process_band(band, pattern, galaxy, wdir, oversampling_factor=2):
    cutout_size, native_pixel_scale = get_configuration(band)
    filepath = get_band_file(pattern)
    if not filepath:
        return 0

    print(f"\nProcessing {band} with point-source detection...")
    try:
        builder = CustomEPSFBuilder.from_file(
            filepath,
            cutout_size=cutout_size,
            native_pixel_scale=native_pixel_scale,
            oversampling_factor=oversampling_factor,
            band=band,
            galaxy=galaxy,
            wdir=wdir,
            keep_history=True,
        )
        if builder is None:
            return 0
        builder.build_epsf()
        builder.save_results()
        run_qa(builder, wdir)
    except Exception as e:
        print(f"Error processing {band} for {galaxy}: {e}")
    return 1


def process_galaxy(galaxy):
    pass


if __name__ == "__main__":
    tar_filename = "all_epsf_files.tar.gz"
    local_tar_path = os.path.join(wdir, f"content/")
    if not os.path.exists(local_tar_path):
        os.makedirs(local_tar_path, exist_ok=True)
    local_tar_path = os.path.join(local_tar_path, tar_filename)
    # First19 galaxies
    first19_galaxies = [
        "ic5332",
        # "ngc0628",
        # "ngc1087",
        # "ngc1300",
        # "ngc1365",
        # "ngc1385",
        # "ngc1433",
        # "ngc1512",
        # "ngc1566",
        # "ngc1672",
        # "ngc2835",
        # "ngc3351",
        # "ngc3627",
        # "ngc4254",
        # "ngc4303",
        # "ngc4321",
        # "ngc4535",
        # "ngc5068",
        # "ngc7496",
    ]

    oversampling_factor = 2
    band_pattern_ini = {
        "F200W": os.path.join(wdir, "*{}*[Ff]200[Ww]*.fits"),
        "F300M": os.path.join(wdir, "*{}*[Ff]300[Mm]*.fits"),
        "F335M": os.path.join(wdir, "*{}*[Ff]335[Mm]*.fits"),
    }

    for galaxy in first19_galaxies:
        # TODO: Dangerous behavior
        handle_previous_run(wdir, galaxy)

        print(f"\n========================================")
        print(f"Processing galaxy: {galaxy}")
        print(f"========================================\n")
        # format the band patterns with the current galaxy name
        band_patterns = {
            band: pattern.format(galaxy)
            for band, pattern in band_pattern_ini.items()
        }
        # Unpack images if missing
        unpack_files(band_patterns, galaxy, wdir)

        for band, pattern in list(band_patterns.items()):
            process_band(
                band,
                pattern,
                galaxy,
                wdir,
                oversampling_factor=oversampling_factor,
            )

    # Find all oversampled epsf files
    epsf_files = sorted(
        glob.glob(os.path.join(wdir, "*_epsf_*_oversampled*.fits"))
    )

    if not epsf_files:
        print("No oversampled ePSF files found.")

    for f in epsf_files:
        basename = os.path.basename(f)
        # Load the 2D array from the built ePSF model file
        epsf_data = fits.getdata(f)

        # Plot the ePSF model
        plot_espf_model(
            epsf_data,
            basename=basename,
        )

    # Identify all ePSF fits files
    epsf_files = glob.glob(os.path.join(wdir, "*_epsf*.fits"))

    if not epsf_files:
        print("No *epsf*.fits files found to tar.")
    else:
        print(f"Found {len(epsf_files)} ePSF files. Creating tarball...")

        # 1. Create the tarfile in /content/
        with tarfile.open(local_tar_path, "w:gz") as tar:
            for f in epsf_files:
                tar.add(f)
        print(f"Successfully created local tarfile: {local_tar_path}")

        # 2. Copy to the Drive destination

        os.makedirs(drive_dir, exist_ok=True)
        drive_tar_path = os.path.join(drive_dir, tar_filename)

        print(f"Copying to Drive: {drive_tar_path}")
        shutil.copy2(local_tar_path, drive_tar_path)
        print("Done!")
    plt.show()
