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

class _ChannelReader(object):
    """
    Read single channels of a FITS cube without reading the rest: a
    thin wrapper around astropy's hdu.section (issue #52). Indexing
    (reader[ichan], or any other slice) reads only the requested part
    from disk, with BSCALE/BZERO applied, and returns a numpy array.
    shape and ndim come from the header, so they don't touch the data.

    It is not an array: converting it to one (np.asarray(reader), or a
    numpy function on the whole reader such as np.nanmedian(reader))
    raises a TypeError, instead of quietly reading the whole cube
    channel by channel into memory, which is what issue #52 avoids.
    """

    def __init__(self, hdu, shape):
        self._hdu = hdu
        self.shape = shape
        self.ndim = len(shape)

    def __getitem__(self, key):
        return self._hdu.section[key]

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        raise TypeError("The QA cube reader is not an array: read channels with "
                        "data[ichan] (issue #52), not the whole cube.")


@contextlib.contextmanager
def open_qa_cube(infile=None):
    """
    Open a 3D FITS cube for the QA plots and yield (header, data)
    from the primary HDU. Read single channels with data[ichan]
    inside the with block: each one is read from disk on its own.

    As in the original package, the data are read from the primary
    HDU and the number of channels is NAXIS3. The pipeline writes 3D
    cubes (exportfits with dropstokes and dropdeg), and the original
    code indexes data[ichan], which only works for a 3D cube, so
    anything else raises a ValueError.

    The cube is opened without a memory map and data is a reader on
    astropy's hdu.section (issue #52): each data[ichan] reads that
    channel with a file seek, so only the channels in use are in
    memory. With a memory map, the pages already read count in the
    memory of the process, which then grows towards the size of the
    file (NGC 1097 imaging cube: 52.9 instead of 1.3 GiB peak, see
    the benchmark on issue #25). Integer data with BSCALE/BZERO are
    scaled one channel at a time, too. hdu.data is never touched,
    since that would read the whole cube.

    Args:
        infile (str): Name of the FITS cube.

    Yields:
        tuple: (header, data), the primary HDU header and a reader
        with shape (nchan, ny, nx), whose items are numpy arrays read
        from disk. Both are only valid inside the with block; copy
        what is needed after it.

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
        with fits.open(infile, memmap=False, lazy_load_hdus=True) as hdulist:

            hdu = hdulist[0]
            header = hdu.header

            naxis = int(header.get('NAXIS', 0))
            if naxis != 3:
                raise ValueError("Expected a 3D cube in the primary HDU of " + infile)

            if header.get('NAXIS3', 0) == 0:
                raise ValueError("No channels in cube " + infile)

            # numpy order (nchan, ny, nx)
            shape = tuple(int(header['NAXIS%d' % k]) for k in range(naxis, 0, -1))

            yield (header, _ChannelReader(hdu, shape))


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
    The cube is read one channel at a time (see open_qa_cube).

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
    Read the beam and pixel size of a FITS file: the beam from the
    primary header, or from the BEAMS table of a cube with per-channel
    beams.

    Ported from the beam fields of extract_cube_info in Daizhong Liu's
    modules/{imaging,postprocess}/{imaging,postprocess}_utils.py and
    extract_image_info in modules/derived/derived_utils.py. Only the
    header is read (the original also reads the data); the values are
    the same.

    Fixed in issue #8: a cube with per-channel beams (a BEAMS table
    extension, as CASA writes for imaging cubes, and no BMAJ keyword
    in the primary header) gets the largest-area beam of its valid
    channel beams (radio_beam Beams.largest_beam; as
    utilsQACubeShow.get_beam_from_header and the original's
    cube_show_stats). The original reads only BMAJ, BMIN and BPA, so
    such a cube has no beam and its beam_info plot is never made.

    Note kept from the original (QA port, issue #6; not changed):
        - Without a beam (no BMAJ/BMIN > 0 and no valid BEAMS row), the
          beam is 0.

    Fixed in issue #7: the pixel size comes from the celestial WCS
    (astropy proj_plane_pixel_scales, as in scCubeRoutines), so a
    header with a CD matrix instead of CDELT1/CDELT2 works. The
    original reads CDELT1/CDELT2 and sets them to 0 if missing.

    Args:
        infile (str): Name of the FITS file.

    Returns:
        dict: bmaj_arcsec, bmin_arcsec, bpa_deg, pix1_arcsec,
        pix2_arcsec (pixel size along the two celestial axes, NaN if
        the header has no celestial WCS), beam_source ('header',
        'BEAMS table' or 'none') and n_beams (number of valid channel
        beams in the BEAMS table, 1 for a header beam, 0 without
        beam), or None (with an error
        logged) if infile is None or the file does not exist. A header
        without beam gives 0 (see above); the caller decides whether
        that means the check is skipped.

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

    pix1_arcsec, pix2_arcsec = get_pixel_scales_arcsec(header=header)

    beam_info = {
        'bmaj_arcsec': bmaj * 3600.0 if bmaj > 0 else 0.0,
        'bmin_arcsec': bmin * 3600.0 if bmin > 0 else 0.0,
        'bpa_deg': bpa,
        'pix1_arcsec': pix1_arcsec,
        'pix2_arcsec': pix2_arcsec,
        'beam_source': 'header' if (bmaj > 0 and bmin > 0) else 'none',
        'n_beams': 1 if (bmaj > 0 and bmin > 0) else 0,
    }

    # Per-channel beams (issue #8): only if the header has no beam

    if beam_info['beam_source'] == 'none':
        largest = get_largest_channel_beam(infile=infile)
        if largest is not None:
            beam_info.update(largest)

    return (beam_info)


def get_largest_channel_beam(infile=None):
    """
    The largest-area beam of the BEAMS table extension of a cube with
    per-channel beams (issue #8), read with radio_beam
    (Beams.from_fits_bintable, Beams.largest_beam). Channels with a
    non-finite or non-positive beam are left out.

    BPA is taken in degrees whatever its TUNIT says, as radio_beam does:
    CASA (6.7.5, sdintimaging; NGC 1097 joint cube) writes BPA in
    degrees but labels the column 'rad' (values 83.80-83.89). The
    original's cube_show_stats converts with the label and gets a PA of
    about 4805 deg (issue #79).

    Args:
        infile (str): Name of the FITS file.

    Returns:
        dict: bmaj_arcsec, bmin_arcsec, bpa_deg, beam_source
        ('BEAMS table') and n_beams (number of valid channel beams),
        or None if the file has no BEAMS table, it can't be read, or
        it has no valid beam (logged).
    """

    from astropy import units as u
    from radio_beam import Beams

    try:
        with fits.open(infile) as hdul:
            if 'BEAMS' not in hdul:
                return (None)
            beams = Beams.from_fits_bintable(hdul['BEAMS'])
    except Exception as e:
        logger.warning("Could not read the BEAMS table of %s: %s" % (infile, str(e)))
        return (None)

    n_beams = int(np.sum(beams.isfinite))
    if n_beams == 0:
        logger.warning("No valid beam in the BEAMS table of " + infile)
        return (None)

    largest = beams.largest_beam()

    return ({
        'bmaj_arcsec': float(largest.major.to(u.arcsec).value),
        'bmin_arcsec': float(largest.minor.to(u.arcsec).value),
        'bpa_deg': float(largest.pa.to(u.deg).value),
        'beam_source': 'BEAMS table',
        'n_beams': n_beams,
    })


def get_pixel_scales_arcsec(header=None):
    """
    Pixel size along the two celestial axes, in arcsec, from the
    celestial WCS of a header (astropy proj_plane_pixel_scales, which
    handles CDELT as well as CD and PC matrices).

    Added in issue #7.

    Args:
        header (astropy.io.fits.Header): Header of the cube or map.

    Returns:
        tuple: (pix1_arcsec, pix2_arcsec), or (NaN, NaN) if the header
        has no celestial WCS.
    """

    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            wcs_cel = WCS(header).celestial
            if not wcs_cel.has_celestial:
                return (np.nan, np.nan)
            scales = proj_plane_pixel_scales(wcs_cel)
    except Exception as e:
        logger.warning("Could not read the celestial WCS: " + str(e))
        return (np.nan, np.nan)

    return (float(scales[0] * 3600.0), float(scales[1] * 3600.0))


def compute_beam_area_pix(
        bmaj_arcsec=None,
        bmin_arcsec=None,
        pix1_arcsec=None,
        pix2_arcsec=None,
):
    """
    Area of a Gaussian beam, pi * bmaj * bmin / (4 ln 2), in pixels.

    Ported from plot_beam_info in Daizhong Liu's
    modules/imaging/imaging_plots.py, with the same formula.

    Fixed in issue #7: the pixel size is passed in arcsec, from the
    celestial WCS (see get_pixel_scales_arcsec). Without a pixel size
    (NaN or 0) the area is NaN; the original gives inf when the
    header has no CDELT1/CDELT2.

    Args:
        bmaj_arcsec (float): Beam major axis (FWHM) in arcsec.
        bmin_arcsec (float): Beam minor axis (FWHM) in arcsec.
        pix1_arcsec (float): Pixel size along axis 1 in arcsec.
        pix2_arcsec (float): Pixel size along axis 2 in arcsec.

    Returns:
        float: Beam area in pixels, or NaN if the pixel size is not
        known.
    """

    pix_area = abs(pix1_arcsec) * abs(pix2_arcsec)
    if not np.isfinite(pix_area) or pix_area <= 0:
        return (np.nan)

    beam_area = np.pi * bmaj_arcsec * bmin_arcsec / (4 * np.log(2))
    beam_area_pix = beam_area / pix_area

    return (beam_area_pix)


##############################################################
# Plots
##############################################################

def plot_cube_statistics(
        infile=None,
        outfile_root=None,
        stage=None,
        dpi=utilsQA.QA_DPI,
        overwrite=True,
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
        overwrite (bool, optional): If True, existing outputs are
            remade. If False and the outputs already exist, raise
            utilsQA.QACheckSkipped (recorded as skipped by the QA
            handler). Must be True to replace older plots. Defaults
            to True.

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
    Channels shown in the channel maps: up to n_channels channels,
    evenly spaced over the whole cube, always including the first
    and the last channel.

    Fixed in issue #11. The original (plot_channel_maps in Daizhong
    Liu's modules/{imaging,postprocess}/{imaging,postprocess}_plots.py)
    uses a step of nchan // n_channels and keeps the first n_channels
    indices, so the last channels are never shown (e.g. channels
    211-235 of a 236-channel cube, or 16-30 of a 31-channel cube).

    Args:
        nchan (int): Number of channels in the cube.
        n_channels (int, optional): Maximum number of channels to
            show. Defaults to 16, as in the original package.

    Returns:
        list of int: Indices of the channels to show, in increasing
        order, without repeats (all channels if nchan <= n_channels).

    Raises:
        ValueError: If n_channels is smaller than 1.
    """

    if n_channels is None or n_channels < 1:
        raise ValueError("n_channels must be at least 1, got " + str(n_channels))

    if nchan is None or nchan < 1:
        return ([])

    indices = np.unique(np.round(np.linspace(0, nchan - 1, min(nchan, n_channels))).astype(int))

    return ([int(i) for i in indices])


def get_channel_map_velocities(header=None, channel_indices=None):
    """
    Velocity (km/s) of each channel shown in the channel maps, from
    the spectral WCS of the cube.

    Fixed in issue #11. The original (plot_channel_maps in Daizhong
    Liu's modules/imaging/imaging_plots.py and
    modules/postprocess/postprocess_plots.py) computes the velocity
    from CRVAL3 and CDELT3 only, ignoring CRPIX3, CTYPE3 and CUNIT3:
    the imaging stage shows (CRVAL3 - (CRVAL3 + i * CDELT3)) / 1e3,
    the offset from channel 0 with the sign flipped; the postprocess
    stage shows (CRVAL3 + i * CDELT3) / 1e3, right only for a
    velocity axis in m/s with CRPIX3 = 1. Both stages now use the
    same code.

    A velocity axis (e.g. VRAD, VOPT) is converted to km/s as it is.
    A frequency or wavelength axis is converted to radio velocity
    with the rest frequency of the header (RESTFRQ or RESTFREQ).

    Args:
        header (astropy.io.fits.Header): Header of the cube.
        channel_indices (list of int): Channel indices (0-based).

    Returns:
        numpy.ndarray: Velocity of each channel in km/s, or NaN for
        all channels if the header has no spectral axis, or a
        frequency or wavelength axis without a rest frequency.
    """

    import astropy.units as u
    from astropy.wcs import WCS

    channel_indices = np.asarray(channel_indices, dtype=float)
    no_velocity = np.full(len(channel_indices), np.nan)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            wcs_spec = WCS(header).sub(['spectral'])
            if wcs_spec.naxis != 1:
                logger.warning("No spectral axis in the header: channel velocities not shown")
                return (no_velocity)
            spec = wcs_spec.pixel_to_world(channel_indices)
    except Exception as e:
        logger.warning("Could not read the spectral axis: " + str(e))
        return (no_velocity)

    spec = u.Quantity(spec)

    if spec.unit.is_equivalent(u.m / u.s):
        return (np.atleast_1d(spec.to(u.km / u.s).value))

    restfreq = header.get('RESTFRQ', header.get('RESTFREQ', 0.0))
    if restfreq is None or restfreq <= 0:
        logger.warning("No rest frequency in the header: channel velocities not shown")
        return (no_velocity)

    vel = spec.to(u.km / u.s, equivalencies=u.doppler_radio(restfreq * u.Hz))

    return (np.atleast_1d(vel.value))


def plot_channel_maps(
        infile=None,
        outfile_root=None,
        stage=None,
        n_channels=16,
        dpi=utilsQA.QA_DPI,
        overwrite=True,
):
    """
    Plot up to n_channels channel maps of a cube on a 4-column grid,
    with WCS axes and the channel velocity in each title.

    Ported from plot_channel_maps in Daizhong Liu's
    modules/imaging/imaging_plots.py (stage = 'imaging') and
    modules/postprocess/postprocess_plots.py (stage = 'postprocess').
    Only the plotted channels are read (the original reads the whole
    cube); the values are the same.

    Fixed in issue #11 (bugs of the original, kept in the port of
    issue #10): the channels now span the whole cube, including the
    last one (see get_channel_map_indices), and the velocity in the
    titles is the channel velocity from the spectral WCS, the same
    for both stages (see get_channel_map_velocities). A channel
    without a velocity is titled with its index only.

    Notes kept from the original (QA port, issue #10; not changed):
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
        overwrite (bool, optional): If True, existing outputs are
            remade. If False and the outputs already exist, raise
            utilsQA.QACheckSkipped (recorded as skipped by the QA
            handler). Must be True to replace older plots. Defaults
            to True.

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
        and columns channel, velocity_kms (the channel velocity in
        the title, NaN if not known), vmin and vmax (the colour
        stretch). The stage, input file, n_channels and the
        definition of velocity_kms ('velocity', added in issue #11;
        tables from before have no such key and hold the values of
        the original) are stored in the table metadata.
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

        velocities = get_channel_map_velocities(header=header, channel_indices=channel_indices)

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

                vel = velocities[i]

                if np.isfinite(vel):
                    ax.set_title('Ch %d (%.1f km/s)' % (ichan, vel), fontsize=8)
                else:
                    ax.set_title('Ch %d' % ichan, fontsize=8)
                ax.set_xlabel('')
                ax.set_ylabel('')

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
            table.meta['velocity'] = ('channel velocity from the spectral WCS, km/s; '
                                      'radio convention for a frequency axis (issue #11)')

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
        overwrite=True,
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

    Fixed in issues #7 and #9 (bugs of the original, kept in the
    port of issue #6):
        - The ellipse is centred at (0, 0) and the axes span
          +-0.75 BMAJ, so beams of any size fit. The original centres
          it at (0.5, 0.5) on fixed 0-1 axes, so beams larger than
          about 1 arcsec run off the panel.
        - The axes are sky offsets, RA offset (east to the left) and
          Dec offset (north up), and the ellipse follows the FITS
          convention: BPA is the angle of the major axis from north
          towards east, i.e. counter-clockwise on the plot, as in
          radio_beam.Beam.ellipse_to_plot. The original draws it
          with angle = -BPA on unlabelled "Offset" axes, so an
          elongated beam appears mirrored (issue #9).
        - The imaging text box uses real line breaks. The original
          ends its lines with an escaped backslash-n, so it shows a
          literal backslash-n and the lines run together.
        - The beam area in pixels uses the pixel size from the
          celestial WCS, and is left out if there is none (see
          compute_beam_area_pix).

    Fixed in issue #8: a cube with per-channel beams (BEAMS table, no
    BMAJ in the header) is plotted with the largest-area channel beam
    (see get_beam_info), said in the title and the text box. The
    original makes no plot for such a cube.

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
        overwrite (bool, optional): If True, existing outputs are
            remade. If False and the outputs already exist, raise
            utilsQA.QACheckSkipped (recorded as skipped by the QA
            handler). Must be True to replace older plots. Defaults
            to True.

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
        also beam_area_pix (NaN without a celestial WCS). The stage,
        input file, beam_source ('header' or 'BEAMS table') and
        n_beams, and for the derived stage the resolution tag
        (res_tag, None for native), are stored in the table metadata.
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
            "No valid beam information (no BMAJ/BMIN > 0 in the primary header "
            "and no valid beam in a BEAMS table)")

    # Per-channel beams: the largest one is shown (issue #8)

    if beam_info['beam_source'] == 'BEAMS table':
        beam_note = 'largest of %d channel beams' % beam_info['n_beams']
    else:
        beam_note = None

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
            # x is the RA offset (east positive, plotted to the left),
            # y the Dec offset (north up). BPA is measured from north
            # towards east, so the major axis is at 90 - BPA degrees
            # from the +x (east) axis (issue #9)

            beam = Ellipse((0.0, 0.0), width=bmaj, height=bmin, angle=90.0 - bpa,
                           facecolor='gray', edgecolor='black', linewidth=2,
                           alpha=0.5)

            ax.add_patch(beam)

            # Axes from the beam size, east to the left (issue #7)

            half_width = 0.75 * bmaj
            ax.set_xlim(half_width, -half_width)
            ax.set_ylim(-half_width, half_width)
            ax.set_aspect('equal')

            ax.set_xlabel('RA offset (arcsec, east to the left)')
            ax.set_ylabel('Dec offset (arcsec)')
            title = 'Beam Shape\nBmajor=%.3f", Bminor=%.3f", PA=%.1f\u00b0' % (bmaj, bmin, bpa)
            if beam_note is not None:
                title += '\n(' + beam_note + ')'
            ax.set_title(title)

            columns = {
                'bmaj_arcsec': [bmaj],
                'bmin_arcsec': [bmin],
                'bpa_deg': [bpa],
            }

            if stage == 'imaging':

                beam_area_pix = compute_beam_area_pix(
                    bmaj_arcsec=bmaj, bmin_arcsec=bmin,
                    pix1_arcsec=beam_info['pix1_arcsec'],
                    pix2_arcsec=beam_info['pix2_arcsec'])

                stats_text = 'Beam major: %.3f"\n' % bmaj
                stats_text += 'Beam minor: %.3f"\n' % bmin
                stats_text += 'Beam PA: %.1f\u00b0' % bpa
                if np.isfinite(beam_area_pix):
                    stats_text += '\nBeam area: %.1f pix' % beam_area_pix

                columns['beam_area_pix'] = [beam_area_pix]

            else:

                stats_text = 'Beam major: %.3f"\n' % bmaj
                stats_text += 'Beam minor: %.3f"\n' % bmin
                stats_text += 'Beam PA: %.1f\u00b0' % bpa

            if beam_note is not None:
                stats_text += '\n' + beam_note[0].upper() + beam_note[1:]

            props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', bbox=props)

            fig.tight_layout()

            table = Table(columns)
            table.meta['stage'] = stage
            table.meta['infile'] = infile
            table.meta['beam_source'] = beam_info['beam_source']
            table.meta['n_beams'] = beam_info['n_beams']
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


def get_summary_info(infile=None, stage=None):
    """
    Header values shown in the cube summary.

    Ported from extract_cube_info in Daizhong Liu's
    modules/imaging/imaging_utils.py and
    modules/postprocess/postprocess_utils.py (the fields used by the
    summary). The beam comes from get_beam_info (issue #6), which
    reads the same keywords with the same conversion. Only the header
    is read (the original also reads the whole data cube, about 28 GB
    for the NGC 1097 imaging cube); the values are the same.

    As in the original, a file that cannot be read gives an empty
    dict, so the summary shows the defaults (N/A and 0) instead of
    failing. A primary HDU without data (NAXIS = 0) is treated the
    same way (QA port deviation: the original then reads the first
    extension with data, which pipeline cubes do not have).

    Args:
        infile (str): Name of the FITS cube.
        stage (str): 'imaging' or 'postprocess'. Not used; kept so
            that all the summary helpers take the same arguments.

    Returns:
        dict: object, telename, date, nx, ny, nchan, beam_maj_arcsec,
        beam_min_arcsec, beam_pa_deg, bunit and restfreq (Hz), with
        the keys of the original, plus beam_source and n_beams (see
        get_beam_info; issue #8: a cube with per-channel beams shows
        its largest channel beam), or an empty dict.
    """

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            header = fits.getheader(infile)
    except Exception as e:
        logger.warning("Could not read the header of " + str(infile) + ": " + str(e))
        return ({})

    if header.get('NAXIS', 0) == 0:
        logger.warning("No data in the primary HDU of " + str(infile))
        return ({})

    beam_info = get_beam_info(infile=infile)

    info = {
        'nx': header.get('NAXIS1', 0),
        'ny': header.get('NAXIS2', 0),
        'nchan': header.get('NAXIS3', 0),
        'bunit': header.get('BUNIT', '').strip(),
        'object': header.get('OBJECT', '').strip(),
        'date': header.get('DATE-OBS', '').strip(),
        'telename': header.get('TELESCOP', '').strip(),
        'restfreq': header.get('RESTFRQ', 0.0),
        'beam_maj_arcsec': beam_info['bmaj_arcsec'],
        'beam_min_arcsec': beam_info['bmin_arcsec'],
        'beam_pa_deg': beam_info['bpa_deg'],
        'beam_source': beam_info['beam_source'],
        'n_beams': beam_info['n_beams'],
    }

    return (info)


def get_summary_associated_files(infile=None, stage=None, associated_files=None):
    """
    Files listed in the "Associated Files" box of the cube summary:
    the cube itself, then the files expected next to it.

    Fixed in issue #15. The original (find_associated_files in Daizhong
    Liu's modules/imaging/imaging_utils.py and
    modules/postprocess/postprocess_utils.py) guesses the names from
    the cube name, and its postprocess patterns never match the pb
    file that handlerPostprocess writes ({t}_{c}_{p}_trimmed_pb.fits).
    Here the expected files are given by the caller: QAHandler takes
    them from its _fname_dict, which follows the names the imaging and
    postprocess handlers write (including the sdintimaging _joint_cube
    names, issue #3). For imaging these are the same six files as in
    the original (residual, mask, pb, model, psf, weight).

    Args:
        infile (str): Name of the FITS cube.
        stage (str): 'imaging' or 'postprocess'; the key of the cube.
        associated_files (dict, optional): key -> full file name of
            each expected file (e.g. residual, mask, pb), in the order
            to list them; None for a file that is not written for this
            cube (listed as N/A). Defaults to None (only the cube is
            listed).

    Returns:
        dict: key -> file name, the cube first (key = stage). Every
        expected file is listed, whether it exists or not.
    """

    associated = {stage: infile}

    if associated_files is not None:
        for key, val in associated_files.items():
            associated[key] = val

    return (associated)


def get_summary_text(infile=None, info=None, associated=None, stage=None):
    """
    Text of the header box and of the associated-files box of the
    cube summary.

    Ported from plot_imaging_summary in Daizhong Liu's
    modules/imaging/imaging_plots.py (stage = 'imaging') and
    plot_postprocess_summary in modules/postprocess/postprocess_plots.py
    (stage = 'postprocess'), with the same formats.

    Fixed in issue #15 (bugs of the original, kept in the port of
    issue #14):
        - postprocess: the original reads the minor axis with the key
          'beam_minor_arcsec', which extract_cube_info does not set,
          so it is always shown as 0. Both stages now show
          beam_min_arcsec.
        - The original lists only files that were found, so its
          missing-file mark is never shown. Every file is now listed,
          with a check mark if it exists and a cross if not. A file
          given as None (not written for this cube, e.g. the weight
          for sdintimaging) is listed as N/A, without a mark.

    As in the original, the rest frequency is shown only if it is
    greater than 0.

    Args:
        infile (str): Name of the FITS cube.
        info (dict): Output of get_summary_info.
        associated (dict): Output of get_summary_associated_files.
        stage (str): 'imaging' or 'postprocess'.

    Returns:
        tuple: (summary_text, associated_text, shown), where shown is
        a dict of the values in the header box.
    """

    if stage == 'imaging':
        title = 'Imaging Cube Summary'
    else:
        title = 'Postprocess Cube Summary'

    shown = {
        'object': info.get('object', 'N/A'),
        'telescope': info.get('telename', 'N/A'),
        'date': info.get('date', 'N/A'),
        'nx': info.get('nx', 0),
        'ny': info.get('ny', 0),
        'nchan': info.get('nchan', 0),
        'bmaj_arcsec': info.get('beam_maj_arcsec', 0),
        'bmin_arcsec': info.get('beam_min_arcsec', 0),
        'bpa_deg': info.get('beam_pa_deg', 0),
        'bunit': info.get('bunit', 'N/A'),
        'restfreq': info.get('restfreq', 0),
    }

    summary_text = title + '\n\n'
    summary_text += 'File: %s\n\n' % os.path.basename(infile)
    summary_text += 'Object: %s\n' % shown['object']
    summary_text += 'Telescope: %s\n' % shown['telescope']
    summary_text += 'Date: %s\n\n' % shown['date']
    summary_text += 'Cube Size: %d x %d x %d\n' % (
        shown['nx'], shown['ny'], shown['nchan'])
    summary_text += 'Beam: %.3f" x %.3f" @ %.1f°' % (
        shown['bmaj_arcsec'], shown['bmin_arcsec'], shown['bpa_deg'])
    if info.get('beam_source') == 'BEAMS table':
        # Per-channel beams: the largest one (issue #8)
        summary_text += ' (largest of %d channel beams)' % info['n_beams']
    summary_text += '\n'
    summary_text += 'Unit: %s\n' % shown['bunit']

    if shown['restfreq'] > 0:
        summary_text += 'Rest Freq: %.3f GHz\n' % (shown['restfreq'] / 1e9)

    associated_text = 'Associated Files:\n\n'
    for key, val in associated.items():
        if val is None:
            associated_text += '%s: N/A\n' % key
            continue
        status = '✓' if (val and os.path.isfile(val)) else '✗'
        associated_text += '%s: %s %s\n' % (key, status, os.path.basename(val) if val else 'N/A')

    return (summary_text, associated_text, shown)


def plot_summary(
        infile=None,
        outfile_root=None,
        stage=None,
        associated_files=None,
        dpi=utilsQA.QA_DPI,
        overwrite=True,
):
    """
    Plot a text-only summary of a cube: header values and the
    associated files expected next to it.

    Ported from plot_imaging_summary in Daizhong Liu's
    modules/imaging/imaging_plots.py (stage = 'imaging') and
    plot_postprocess_summary in modules/postprocess/postprocess_plots.py
    (stage = 'postprocess'). The two differ in the title, the panel
    layout and the fixed text.

    Fixed in issue #15 (bugs of the original, kept in the port of
    issue #14): the postprocess minor axis is no longer always 0, the
    associated files are the ones the pipeline writes (so the
    postprocess pb file is found), and missing files are listed (see
    get_summary_associated_files and get_summary_text).

    Notes kept from the original (QA port, issue #14; not changed):
        - The fixed text panels carry no information.
        - A cube with per-channel beams shows a beam of 0 (issue #8).

    Args:
        infile (str): Name of the FITS cube.
        outfile_root (str): Full path of the output files, without
            extension (e.g. {outdir}/summary).
        stage (str): 'imaging' or 'postprocess'.
        associated_files (dict, optional): key -> full file name of
            each file expected next to the cube (QAHandler passes
            residual, mask, pb, model, psf and weight for imaging, pb
            for postprocess).
            Defaults to None (only the cube is listed).
        dpi (int, optional): Resolution of the PNG. Defaults to
            utilsQA.QA_DPI (200, as in the original package).
        overwrite (bool, optional): If True, existing outputs are
            remade. If False and the outputs already exist, raise
            utilsQA.QACheckSkipped (recorded as skipped by the QA
            handler). Must be True to replace older plots. Defaults
            to True.

    Returns:
        str: Name of the PNG file, or None if nothing was made
        (e.g. unknown stage, missing input file, or the outputs could
        not be saved).

    Raises:
        utilsQA.QACheckSkipped: if the outputs exist and overwrite is
            False.

    Output files:
        {outfile_root}.png
        {outfile_root}.ecsv, an astropy Table with one row and the
        values shown: file, object, telescope, date, nx, ny, nchan,
        bmaj_arcsec, bmin_arcsec, bpa_deg, bunit, restfreq_ghz (shown
        only if > 0), and for each associated-file key a column
        assoc_<key> with the file name listed in the box and a column
        assoc_<key>_found (True if the file exists). The stage and
        input file are stored in the table metadata.
    """

    if stage not in QA_MODULE_STAGES:
        logger.error("stage %s not recognised" % stage)
        return (None)

    # Raises utilsQA.QACheckSkipped if the outputs exist

    png_file, table_file = utilsQA.check_existing_qa_output(
        outfile_root=outfile_root, overwrite=overwrite)
    if png_file is None:
        return (None)

    if infile is None or not os.path.isfile(infile):
        logger.error("Input file not found: " + str(infile))
        return (None)

    info = get_summary_info(infile=infile, stage=stage)
    associated = get_summary_associated_files(
        infile=infile, stage=stage, associated_files=associated_files)

    summary_text, associated_text, shown = get_summary_text(
        infile=infile, info=info, associated=associated, stage=stage)

    import matplotlib
    import matplotlib.pyplot as plt

    # Use the matplotlib settings of the original package for this
    # plot only

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):

        fig = plt.figure(figsize=(14, 10))

        # Close the figure also if something fails before it is saved
        # (save_qa_plot closes it once it is called), so that a
        # failing cube does not keep it in memory

        saved = False
        try:
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

            ax1 = fig.add_subplot(gs[0, :])
            ax1.axis('off')
            ax1.text(0.05, 0.95, summary_text, transform=ax1.transAxes, fontsize=11,
                     verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

            if stage == 'imaging':
                ax2 = fig.add_subplot(gs[1, 0])
            else:
                ax2 = fig.add_subplot(gs[1, :])
            ax2.axis('off')
            ax2.text(0.05, 0.95, associated_text, transform=ax2.transAxes, fontsize=9,
                     verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

            if stage == 'imaging':

                ax3 = fig.add_subplot(gs[1, 1:])
                ax3.axis('off')
                ax3.text(0.5, 0.5, 'Channel maps and statistics\nwill be generated separately',
                         ha='center', va='center', fontsize=12)

                ax4 = fig.add_subplot(gs[2, :])
                ax4.axis('off')
                ax4.text(0.5, 0.7, 'PHANGS ALMA QA - Imaging Quality Assessment',
                         ha='center', va='center', fontsize=14, fontweight='bold')
                ax4.text(0.5, 0.3, 'Run complete QA analysis for detailed diagnostics',
                         ha='center', va='center', fontsize=11)

            else:

                ax3 = fig.add_subplot(gs[2, :])
                ax3.axis('off')
                ax3.text(0.5, 0.7, 'PHANGS ALMA QA - Postprocess Quality Assessment',
                         ha='center', va='center', fontsize=14, fontweight='bold')

            columns = {
                'file': [os.path.basename(infile)],
                'object': [shown['object']],
                'telescope': [shown['telescope']],
                'date': [shown['date']],
                'nx': [shown['nx']],
                'ny': [shown['ny']],
                'nchan': [shown['nchan']],
                'bmaj_arcsec': [float(shown['bmaj_arcsec'])],
                'bmin_arcsec': [float(shown['bmin_arcsec'])],
                'bpa_deg': [float(shown['bpa_deg'])],
                'bunit': [shown['bunit']],
                'restfreq_ghz': [shown['restfreq'] / 1e9],
            }
            for key, val in associated.items():
                columns['assoc_' + key] = [os.path.basename(val) if val else '']
                columns['assoc_' + key + '_found'] = [bool(val) and os.path.isfile(val)]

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
