"""utilsQACubePlots

QA plots of a single cube (or map), run by the QA handler
(handlerQA.QAHandler) on the imaging, postprocessed and derived
products.

These are ported from the per-stage QA modules of the PHANGS-ALMA QA
pipeline (phangs_alma_qa_pipeline) written by Daizhong Liu:
    modules/imaging/imaging_plots.py
    modules/postprocess/postprocess_plots.py
    modules/derived/derived_plots.py
The versions of each plot for the different stages differ only in
details (which curves are drawn, unit labels, extra text), so each is
ported here as one function with a stage argument.

Every plot is saved together with the plotted data as an astropy
Table (see utilsQA.save_qa_plot), so that the output can be
compared numerically with the original package.

This module is pure Python and does not require CASA.

Example:
    from phangsPipeline import utilsQACubePlots as qacp

    qacp.plot_cube_statistics(
        infile='ngc1097_12m+7m+tp_co21_pbcorr_trimmed_k.fits',
        outfile_root='/path/to/qa/cube_statistics',
        stage='postprocess')
"""

import contextlib
import logging
import os
import warnings

import numpy as np
from astropy.io import fits
from astropy.table import Table

from . import utilsQA

logger = logging.getLogger(__name__)

# Stages handled by the plots in this module. The beam plot is also
# made for the derived products.

QA_MODULE_STAGES = ['imaging', 'postprocess']

BEAM_INFO_STAGES = ['imaging', 'postprocess', 'derived']


##############################################################
# Reading cubes
##############################################################

@contextlib.contextmanager
def open_qa_cube(infile=None):
    """
    Open a 3D FITS cube for the QA plots, memory mapped, and yield
    (header, data) from the primary HDU. Read single channels with
    data[ichan] inside the with block.

    As in the original package, the data are read from the primary
    HDU and the number of channels is NAXIS3. The pipeline writes 3D
    cubes (exportfits with dropstokes and dropdeg), and the original
    code indexes data[ichan], which only works for a 3D cube, so
    anything else raises a ValueError.

    Only the channels that are indexed are read from disk. This
    assumes floating-point data, as written by the pipeline: for
    integer data with BSCALE/BZERO, astropy scales, and so reads,
    the whole cube on first access.

    Args:
        infile (str): Name of the FITS cube.

    Yields:
        tuple: (header, data), the primary HDU header and the memory
        mapped data array (nchan, ny, nx). Both are only valid inside
        the with block; copy what is needed after it.

    Raises:
        ValueError: If the primary HDU does not hold a 3D cube with
            at least one channel.
        OSError: If the file is missing, empty or not a FITS file
            (raised by astropy). The callers check for a missing file
            first and return None.

    Errors are raised, not returned, so that the QA handler records
    them as failed with the reason.

    Example:
        with open_qa_cube(infile) as (header, data):
            plane = np.array(data[0])
    """

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fits.open(infile, memmap=True) as hdulist:

            header = hdulist[0].header
            data = hdulist[0].data

            if data is None or data.ndim != 3:
                raise ValueError("Expected a 3D cube in the primary HDU of " + infile)

            if header.get('NAXIS3', 0) == 0:
                raise ValueError("No channels in cube " + infile)

            yield (header, data)


##############################################################
# Statistics
##############################################################

def compute_plane_statistics(data=None):
    """
    Compute basic statistics of one channel (or any array), using only
    the finite pixels.

    Ported from compute_statistics in Daizhong Liu's
    modules/{imaging,postprocess}/{imaging,postprocess}_utils.py,
    keeping only the fields used by the plots. The numpy calls are
    the same so that the numbers match exactly.

    Args:
        data (numpy.ndarray): Input array.

    Returns:
        dict: n_valid, mean, median, std, min, max. All NaN (and
        n_valid = 0) if there are no finite pixels.
    """

    if data is None:
        logger.error("Need data.")
        return (None)

    valid_data = data[np.isfinite(data)]

    if len(valid_data) == 0:
        stats = {
            'n_valid': 0,
            'mean': np.nan,
            'median': np.nan,
            'std': np.nan,
            'min': np.nan,
            'max': np.nan,
        }
        return (stats)

    # Note that "std" is the standard deviation about the mean. It is
    # labelled "RMS" in the original plots, and no mask is applied, so
    # it includes the line emission (QA port note, issue #5).

    stats = {
        'n_valid': len(valid_data),
        'mean': float(np.nanmean(valid_data)),
        'median': float(np.nanmedian(valid_data)),
        'std': float(np.nanstd(valid_data)),
        'min': float(np.nanmin(valid_data)),
        'max': float(np.nanmax(valid_data)),
    }

    return (stats)


def compute_cube_statistics(infile=None):
    """
    Compute the statistics of each channel of a 3D FITS cube.

    As in the original package, the data are read from the primary HDU,
    the number of channels is NAXIS3 and the channel index starts at 0.
    The cube is memory mapped and read one channel at a time.

    Args:
        infile (str): Name of the FITS cube.

    Returns:
        dict: channels, mean, median, std, min, max, each an array of
        length NAXIS3, or None (with an error logged) if infile is
        None or the file does not exist.

    Raises:
        ValueError, OSError: from open_qa_cube, if the file is not a
            readable 3D FITS cube.
    """

    if infile is None:
        logger.error("Need an input file.")
        return (None)

    if not os.path.isfile(infile):
        logger.error("Input file not found: " + infile)
        return (None)

    stat_names = ['mean', 'median', 'std', 'min', 'max']

    with open_qa_cube(infile=infile) as (header, data):

        nchan = header.get('NAXIS3', 0)

        stats_dict = {}
        for this_name in stat_names:
            stats_dict[this_name] = []

        for ichan in range(nchan):
            this_plane = np.array(data[ichan])
            this_stats = compute_plane_statistics(this_plane)
            for this_name in stat_names:
                stats_dict[this_name].append(this_stats[this_name])

    stats_dict['channels'] = np.arange(nchan)
    for this_name in stat_names:
        stats_dict[this_name] = np.array(stats_dict[this_name])

    return (stats_dict)


##############################################################
# Beam
##############################################################

def get_beam_info(infile=None):
    """
    Read the beam and pixel size from the primary header of a FITS
    file.

    Ported from the beam fields of extract_cube_info in Daizhong Liu's
    modules/{imaging,postprocess}/{imaging,postprocess}_utils.py and
    extract_image_info in modules/derived/derived_utils.py. Only the
    header is read (the original also reads the data); the values are
    the same.

    Notes kept from the original (QA port, issue #6; not changed):
        - Only the single-beam keywords BMAJ, BMIN and BPA are read.
          A cube with per-channel beams (BEAMS table extension, no
          BMAJ keyword) has no beam here (issue #8).
        - A missing or non-positive BMAJ/BMIN gives 0.

    Args:
        infile (str): Name of the FITS file.

    Returns:
        dict: bmaj_arcsec, bmin_arcsec, bpa_deg, cdelt1_deg, cdelt2_deg,
        or None (with an error logged) if infile is None or the file
        does not exist. A header without beam gives 0 (see above); the
        caller decides whether that means the check is skipped.

    Raises:
        OSError: if the file exists but is not a readable FITS file
            (raised by astropy).
    """

    if infile is None:
        logger.error("Need an input file.")
        return (None)

    if not os.path.isfile(infile):
        logger.error("Input file not found: " + infile)
        return (None)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        header = fits.getheader(infile)

    bmaj = header.get('BMAJ', 0.0)
    bmin = header.get('BMIN', 0.0)
    bpa = header.get('BPA', 0.0)

    beam_info = {
        'bmaj_arcsec': bmaj * 3600.0 if bmaj > 0 else 0.0,
        'bmin_arcsec': bmin * 3600.0 if bmin > 0 else 0.0,
        'bpa_deg': bpa,
        'cdelt1_deg': header.get('CDELT1', 0.0),
        'cdelt2_deg': header.get('CDELT2', 0.0),
    }

    return (beam_info)


def compute_beam_area_pix(
        bmaj_arcsec=None,
        bmin_arcsec=None,
        cdelt1_deg=None,
        cdelt2_deg=None,
):
    """
    Area of a Gaussian beam, pi * bmaj * bmin / (4 ln 2), in pixels.

    Ported from plot_beam_info in Daizhong Liu's
    modules/imaging/imaging_plots.py, with the same arithmetic so
    that the numbers match exactly.

    Note kept from the original (QA port, issue #6; not changed,
    issue #7): if the header has no CDELT1/CDELT2 (e.g. only a CD
    matrix), get_beam_info returns 0 for them, as the original does,
    and the area is inf.

    Args:
        bmaj_arcsec (float): Beam major axis (FWHM) in arcsec.
        bmin_arcsec (float): Beam minor axis (FWHM) in arcsec.
        cdelt1_deg (float): Pixel size along axis 1 in degrees.
        cdelt2_deg (float): Pixel size along axis 2 in degrees.

    Returns:
        float: Beam area in pixels.
    """

    beam_area = np.pi * bmaj_arcsec * bmin_arcsec / (4 * np.log(2))
    beam_area_pix = beam_area / (abs(cdelt1_deg * 3600) * abs(cdelt2_deg * 3600))

    return (beam_area_pix)


##############################################################
# Plots
##############################################################

def plot_cube_statistics(
        infile=None,
        outfile_root=None,
        stage=None,
        dpi=utilsQA.QA_DPI,
        overwrite=False,
):
    """
    Plot the mean, RMS and maximum of each channel of a cube against
    channel index, in a 2x2 figure.

    Ported from plot_cube_statistics in Daizhong Liu's
    modules/imaging/imaging_plots.py (stage = 'imaging') and
    modules/postprocess/postprocess_plots.py (stage = 'postprocess').
    The imaging version also plots the median and the minimum.

    Notes kept from the original (QA port, issue #5; not changed):
        - "RMS" is the standard deviation about the mean.
        - The unit labels are fixed per stage (Jy/beam for imaging, K
          for postprocess), not read from BUNIT.
        - The x-axis is channel index (from 0), not velocity.
        - No mask is applied, so in channels with line emission the
          "RMS" is not a noise estimate.

    Args:
        infile (str): Name of the FITS cube.
        outfile_root (str): Full path of the output files, without
            extension (e.g. {outdir}/cube_statistics).
        stage (str): 'imaging' or 'postprocess'.
        dpi (int, optional): Resolution of the PNG. Defaults to
            utilsQA.QA_DPI (200, as in the original package).
        overwrite (bool, optional): If False and the outputs already
            exist, raise utilsQA.QACheckSkipped (recorded as skipped by
            the QA handler). Defaults to False.

    Returns:
        str: Name of the PNG file, or None if nothing was made
        (e.g. unknown stage, missing input file, or the outputs could
        not be saved).

    Raises:
        utilsQA.QACheckSkipped: if the outputs exist and overwrite is
            False.
        ValueError: if the input is not a 3D cube (see open_qa_cube).

    Output files:
        {outfile_root}.png
        {outfile_root}.ecsv, an astropy Table with columns channels,
        mean, std, max, and for the imaging stage also median and min.
        The stage and input file are stored in the table metadata.
    """

    if stage not in QA_MODULE_STAGES:
        logger.error("stage %s not recognised" % stage)
        return (None)

    # Check for existing output before reading the cube, which is slow
    # for large cubes. Raises utilsQA.QACheckSkipped if it exists.

    png_file, table_file = utilsQA.check_existing_qa_output(
        outfile_root=outfile_root, overwrite=overwrite)
    if png_file is None:
        return (None)

    stats_dict = compute_cube_statistics(infile=infile)
    if stats_dict is None:
        return (None)

    channels = stats_dict['channels']
    means = stats_dict['mean']
    medians = stats_dict['median']
    stds = stats_dict['std']
    maxs = stats_dict['max']
    mins = stats_dict['min']

    import matplotlib
    import matplotlib.pyplot as plt

    # Use the matplotlib settings of the original package for this
    # plot only

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Close the figure also if something fails before it is saved
        # (save_qa_plot closes it once it is called), so that a
        # failing cube does not keep it in memory

        saved = False
        try:
            if stage == 'imaging':

                axes[0, 0].plot(channels, means, 'b-', label='Mean', linewidth=1)
                axes[0, 0].plot(channels, medians, 'g-', label='Median', linewidth=1)
                axes[0, 0].set_xlabel('Channel')
                axes[0, 0].set_ylabel('Flux (Jy/beam)')
                axes[0, 0].set_title('Mean/Median per Channel')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)

                axes[0, 1].plot(channels, stds, 'r-', label='Std Dev', linewidth=1)
                axes[0, 1].set_xlabel('Channel')
                axes[0, 1].set_ylabel('RMS (Jy/beam)')
                axes[0, 1].set_title('RMS per Channel')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)

                axes[1, 0].plot(channels, maxs, 'b-', label='Max', linewidth=1)
                axes[1, 0].plot(channels, mins, 'r-', label='Min', linewidth=1)
                axes[1, 0].set_xlabel('Channel')
                axes[1, 0].set_ylabel('Flux (Jy/beam)')
                axes[1, 0].set_title('Min/Max per Channel')
                axes[1, 0].legend()
                axes[1, 0].grid(True, alpha=0.3)

                axes[1, 1].semilogy(channels, np.abs(maxs), 'b-', label='|Max|', linewidth=1)
                axes[1, 1].semilogy(channels, stds, 'r-', label='RMS', linewidth=1)
                axes[1, 1].set_xlabel('Channel')
                axes[1, 1].set_ylabel('Flux (Jy/beam)')
                axes[1, 1].set_title('Peak/RMS per Channel (log)')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)

                columns = {
                    'channels': channels,
                    'mean': means,
                    'median': medians,
                    'std': stds,
                    'min': mins,
                    'max': maxs,
                }

            if stage == 'postprocess':

                axes[0, 0].plot(channels, means, 'b-', linewidth=1)
                axes[0, 0].set_xlabel('Channel')
                axes[0, 0].set_ylabel('Mean (K)')
                axes[0, 0].set_title('Mean per Channel')
                axes[0, 0].grid(True, alpha=0.3)

                axes[0, 1].plot(channels, stds, 'r-', linewidth=1)
                axes[0, 1].set_xlabel('Channel')
                axes[0, 1].set_ylabel('RMS (K)')
                axes[0, 1].set_title('RMS per Channel')
                axes[0, 1].grid(True, alpha=0.3)

                axes[1, 0].plot(channels, maxs, 'b-', linewidth=1)
                axes[1, 0].set_xlabel('Channel')
                axes[1, 0].set_ylabel('Max (K)')
                axes[1, 0].set_title('Max per Channel')
                axes[1, 0].grid(True, alpha=0.3)

                axes[1, 1].semilogy(channels, np.abs(maxs), 'b-', label='|Max|', linewidth=1)
                axes[1, 1].semilogy(channels, stds, 'r-', label='RMS', linewidth=1)
                axes[1, 1].set_xlabel('Channel')
                axes[1, 1].set_ylabel('(K)')
                axes[1, 1].set_title('Peak/RMS (log)')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)

                columns = {
                    'channels': channels,
                    'mean': means,
                    'std': stds,
                    'max': maxs,
                }

            fig.tight_layout()

            table = Table(columns)
            table.meta['stage'] = stage
            table.meta['infile'] = infile

            saved = utilsQA.save_qa_plot(
                fig=fig, outfile_root=outfile_root, table=table, dpi=dpi)
        finally:
            plt.close(fig)

    # Nothing was written: the QA handler records this as failed

    if not saved:
        return (None)

    return (png_file)


def get_channel_map_indices(nchan=None, n_channels=16):
    """
    Channels shown in the channel maps.

    Ported from plot_channel_maps in Daizhong Liu's
    modules/{imaging,postprocess}/{imaging,postprocess}_plots.py.

    Note kept from the original (QA port, issue #10; not changed):
    the step is nchan // n_channels and only the first n_channels
    indices are kept, so the last channels are never shown (e.g.
    channels 211-235 of a 236-channel cube, issue #11).

    Args:
        nchan (int): Number of channels in the cube.
        n_channels (int, optional): Maximum number of channels to
            show. Defaults to 16, as in the original package.

    Returns:
        list of int: Indices of the channels to show.

    Raises:
        ValueError: If n_channels is smaller than 1.
    """

    if n_channels is None or n_channels < 1:
        raise ValueError("n_channels must be at least 1, got " + str(n_channels))

    chan_step = max(1, nchan // n_channels)
    channel_indices = list(range(0, nchan, chan_step))[:n_channels]

    return (channel_indices)


def get_channel_map_velocity(header=None, ichan=None, stage=None):
    """
    Velocity (km/s) shown in the title of each channel map.

    Ported from plot_channel_maps in Daizhong Liu's
    modules/imaging/imaging_plots.py (stage = 'imaging') and
    modules/postprocess/postprocess_plots.py (stage = 'postprocess'),
    with the same arithmetic so that the numbers match exactly.

    Notes kept from the original (QA port, issue #10; not changed,
    fixed in issue #11):
        - imaging: (CRVAL3 - (CRVAL3 + i * CDELT3)) / 1e3, i.e. the
          offset from channel 0 with the sign flipped, not the
          channel velocity.
        - postprocess: (CRVAL3 + i * CDELT3) / 1e3, correct only for
          a velocity axis in m/s with CRPIX3 = 1.
        - Both ignore CRPIX3, CTYPE3 and CUNIT3.

    Args:
        header (astropy.io.fits.Header): Header of the cube.
        ichan (int): Channel index (0-based).
        stage (str): 'imaging' or 'postprocess'.

    Returns:
        float: The value shown in the panel title, in km/s for a
        velocity axis in m/s.
    """

    crval3 = header.get('CRVAL3', 0.0)
    cdelt3 = header.get('CDELT3', 0.0)

    if stage == 'imaging':
        freq = crval3 + ichan * cdelt3
        vel = (crval3 - freq) / 1e3
        return (vel)

    vel = crval3 + ichan * cdelt3
    vel_km_s = vel / 1e3

    return (vel_km_s)


def plot_channel_maps(
        infile=None,
        outfile_root=None,
        stage=None,
        n_channels=16,
        dpi=utilsQA.QA_DPI,
        overwrite=False,
):
    """
    Plot up to n_channels channel maps of a cube on a 4-column grid,
    with WCS axes and the channel velocity in each title.

    Ported from plot_channel_maps in Daizhong Liu's
    modules/imaging/imaging_plots.py (stage = 'imaging') and
    modules/postprocess/postprocess_plots.py (stage = 'postprocess').
    The two differ only in the velocity in the panel titles (see
    get_channel_map_velocity). Only the plotted channels are read
    (the original reads the whole cube); the values are the same.

    Notes kept from the original (QA port, issue #10; not changed):
        - The panel velocities are wrong for the imaging stage and
          the last channels are never shown (issue #11).
        - Each panel has its own 5-95 percentile colour stretch, so
          brightness can't be compared between channels.
        - No colour bar, no axis labels, no beam.

    Args:
        infile (str): Name of the FITS cube.
        outfile_root (str): Full path of the output files, without
            extension (e.g. {outdir}/channel_maps).
        stage (str): 'imaging' or 'postprocess'.
        n_channels (int, optional): Maximum number of channels to
            plot. Defaults to 16, as in the original package.
        dpi (int, optional): Resolution of the PNG. Defaults to
            utilsQA.QA_DPI (200, as in the original package).
        overwrite (bool, optional): If False and the outputs already
            exist, raise utilsQA.QACheckSkipped (recorded as skipped by
            the QA handler). Defaults to False.

    Returns:
        str: Name of the PNG file, or None if nothing was made
        (e.g. unknown stage, missing input file, or the outputs could
        not be saved).

    Raises:
        utilsQA.QACheckSkipped: if the outputs exist and overwrite is
            False.
        ValueError: if the input is not a 3D cube (see open_qa_cube).

    Output files:
        {outfile_root}.png
        {outfile_root}.ecsv, an astropy Table with one row per panel
        and columns channel, velocity_kms (the value in the title),
        vmin and vmax (the colour stretch). The stage, input file and
        n_channels are stored in the table metadata.
    """

    if stage not in QA_MODULE_STAGES:
        logger.error("stage %s not recognised" % stage)
        return (None)

    # Check for existing output before reading the cube, which is slow
    # for large cubes. Raises utilsQA.QACheckSkipped if it exists.

    png_file, table_file = utilsQA.check_existing_qa_output(
        outfile_root=outfile_root, overwrite=overwrite)
    if png_file is None:
        return (None)

    if infile is None or not os.path.isfile(infile):
        logger.error("Input file not found: " + str(infile))
        return (None)

    # Read only the channels that are plotted

    with open_qa_cube(infile=infile) as (header, data):

        header = header.copy()
        nchan = header.get('NAXIS3', 0)

        channel_indices = get_channel_map_indices(nchan=nchan, n_channels=n_channels)

        planes = []
        for ichan in channel_indices:
            planes.append(np.array(data[ichan]))

    import matplotlib
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        wcs = WCS(header, naxis=2)

    n_cols = 4
    n_rows = (len(channel_indices) + n_cols - 1) // n_cols

    velocities = []
    vmins = []
    vmaxs = []

    # Use the matplotlib settings of the original package for this
    # plot only

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):

        fig = plt.figure(figsize=(3.5 * n_cols, 3.5 * n_rows))

        # Close the figure also if something fails before it is saved
        # (save_qa_plot closes it once it is called), so that a
        # failing cube does not keep it in memory

        saved = False
        try:
            for i, ichan in enumerate(channel_indices):
                ax = fig.add_subplot(n_rows, n_cols, i + 1, projection=wcs)

                channel_data = planes[i]

                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    vmin = np.nanpercentile(channel_data, 5)
                    vmax = np.nanpercentile(channel_data, 95)

                ax.imshow(channel_data, origin='lower', cmap='viridis',
                          vmin=vmin, vmax=vmax)

                ax.coords[0].set_major_formatter('hh:mm:ss.s')
                ax.coords[1].set_major_formatter('dd:mm:ss')

                vel = get_channel_map_velocity(header=header, ichan=ichan, stage=stage)

                ax.set_title('Ch %d (%.1f km/s)' % (ichan, vel), fontsize=8)
                ax.set_xlabel('')
                ax.set_ylabel('')

                velocities.append(vel)
                vmins.append(float(vmin))
                vmaxs.append(float(vmax))

            fig.tight_layout()

            table = Table({
                'channel': np.array(channel_indices, dtype=int),
                'velocity_kms': np.array(velocities, dtype=float),
                'vmin': np.array(vmins, dtype=float),
                'vmax': np.array(vmaxs, dtype=float),
            })
            table.meta['stage'] = stage
            table.meta['infile'] = infile
            table.meta['n_channels'] = n_channels

            saved = utilsQA.save_qa_plot(
                fig=fig, outfile_root=outfile_root, table=table, dpi=dpi)
        finally:
            plt.close(fig)

    # Nothing was written: the QA handler records this as failed

    if not saved:
        return (None)

    return (png_file)


def plot_beam_info(
        infile=None,
        outfile_root=None,
        stage=None,
        res_tag=None,
        dpi=utilsQA.QA_DPI,
        overwrite=False,
):
    """
    Plot the beam as an ellipse, with the beam size and position
    angle in the title and in a text box.

    Ported from plot_beam_info in Daizhong Liu's
    modules/imaging/imaging_plots.py (stage = 'imaging'),
    modules/postprocess/postprocess_plots.py (stage = 'postprocess')
    and modules/derived/derived_plots.py (stage = 'derived'). The
    three are identical apart from the beam area in pixels, which only
    the imaging version shows.

    For the derived stage the original makes this plot for every 2D
    derived map. The QA handler instead calls it once per resolution,
    on the derived cube at that resolution, whose beam the moment
    maps inherit (QA port deviation, issue #6).

    Notes kept from the original (QA port, issue #6; not changed):
        - The ellipse (width BMIN, height BMAJ, in arcsec) is centred
          at (0.5, 0.5) on fixed 0-1 axes labelled "Offset (arcsec)",
          so beams larger than about 1 arcsec run off the panel
          (issue #7).
        - The imaging text box ends its lines with an escaped
          backslash-n, so it shows a literal backslash-n and the
          lines run together (issue #7).
        - The ellipse is drawn with angle = -BPA (issue #9).
        - Per-channel beams are not supported (issue #8).

    Args:
        infile (str): Name of the FITS file.
        outfile_root (str): Full path of the output files, without
            extension (e.g. {outdir}/beam_info).
        stage (str): 'imaging', 'postprocess' or 'derived'.
        res_tag (str, optional): For the derived stage, the
            resolution tag of the cube (e.g. '1as', '90pc'), or None
            for the native resolution. Stored in the table metadata.
        dpi (int, optional): Resolution of the PNG. Defaults to
            utilsQA.QA_DPI (200, as in the original package).
        overwrite (bool, optional): If False and the outputs already
            exist, raise utilsQA.QACheckSkipped (recorded as skipped by
            the QA handler). Defaults to False.

    Returns:
        str: Name of the PNG file, or None if nothing was made
        (e.g. unknown stage, missing input file, or the outputs could
        not be saved).

    Raises:
        utilsQA.QACheckSkipped: if the outputs exist and overwrite is
            False, or if the header has no valid single beam (the
            original makes no plot in this case).

    Output files:
        {outfile_root}.png
        {outfile_root}.ecsv, an astropy Table with one row and columns
        bmaj_arcsec, bmin_arcsec, bpa_deg, and for the imaging stage
        also beam_area_pix. The stage and input file, and for the
        derived stage the resolution tag (res_tag, None for native),
        are stored in the table metadata.
    """

    if stage not in BEAM_INFO_STAGES:
        logger.error("stage %s not recognised" % stage)
        return (None)

    # Check for existing output before reading the cube, which is slow
    # for large cubes. Raises utilsQA.QACheckSkipped if it exists.

    png_file, table_file = utilsQA.check_existing_qa_output(
        outfile_root=outfile_root, overwrite=overwrite)
    if png_file is None:
        return (None)

    beam_info = get_beam_info(infile=infile)
    if beam_info is None:
        return (None)

    bmaj = beam_info['bmaj_arcsec']
    bmin = beam_info['bmin_arcsec']
    bpa = beam_info['bpa_deg']

    if bmaj <= 0 or bmin <= 0:
        raise utilsQA.QACheckSkipped(
            "No valid beam information (no BMAJ/BMIN > 0 in the primary header, "
            "e.g. per-channel beams, see issue #8)")

    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    # Use the matplotlib settings of the original package for this
    # plot only

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):

        fig, ax = plt.subplots(figsize=(6, 6))

        # Close the figure also if something fails before it is saved
        # (save_qa_plot closes it once it is called), so that a
        # failing cube does not keep it in memory

        saved = False
        try:
            beam = Ellipse((0.5, 0.5), width=bmin, height=bmaj, angle=-bpa,
                           facecolor='gray', edgecolor='black', linewidth=2,
                           alpha=0.5)

            ax.add_patch(beam)

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect('equal')

            ax.set_xlabel('Offset (arcsec)')
            ax.set_ylabel('Offset (arcsec)')
            ax.set_title('Beam Shape\nBmajor=%.3f", Bminor=%.3f", PA=%.1f\u00b0' % (bmaj, bmin, bpa))

            columns = {
                'bmaj_arcsec': [bmaj],
                'bmin_arcsec': [bmin],
                'bpa_deg': [bpa],
            }

            if stage == 'imaging':

                beam_area_pix = compute_beam_area_pix(
                    bmaj_arcsec=bmaj, bmin_arcsec=bmin,
                    cdelt1_deg=beam_info['cdelt1_deg'],
                    cdelt2_deg=beam_info['cdelt2_deg'])

                # The escaped '\\n' is kept from the original (issue #7)

                stats_text = 'Beam major: %.3f"\\n' % bmaj
                stats_text += 'Beam minor: %.3f"\\n' % bmin
                stats_text += 'Beam PA: %.1f\u00b0\\n' % bpa
                stats_text += 'Beam area: %.1f pix' % beam_area_pix

                columns['beam_area_pix'] = [beam_area_pix]

            else:

                stats_text = 'Beam major: %.3f"\n' % bmaj
                stats_text += 'Beam minor: %.3f"\n' % bmin
                stats_text += 'Beam PA: %.1f\u00b0' % bpa

            props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', bbox=props)

            fig.tight_layout()

            table = Table(columns)
            table.meta['stage'] = stage
            table.meta['infile'] = infile
            if stage == 'derived':
                table.meta['res_tag'] = res_tag

            saved = utilsQA.save_qa_plot(
                fig=fig, outfile_root=outfile_root, table=table, dpi=dpi)
        finally:
            plt.close(fig)

    # Nothing was written: the QA handler records this as failed

    if not saved:
        return (None)

    return (png_file)
