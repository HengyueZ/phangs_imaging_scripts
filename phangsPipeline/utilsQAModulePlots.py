"""utilsQAModulePlots

QA plots of a single cube, run by the QA handler (handlerQA.QAHandler)
on the imaging, postprocessed and derived products.

These are ported from the "module" plots of the PHANGS-ALMA QA
pipeline (phangs_alma_qa_pipeline) written by Daizhong Liu:
    modules/imaging/imaging_plots.py
    modules/postprocess/postprocess_plots.py
    modules/derived/derived_plots.py
The versions of each plot for the different stages differ only in
details (which curves are drawn, unit labels, extra text), so each is
ported here as one function with a stage argument.

Every plot is saved together with the plotted data as an astropy
Table (see utilsQA.save_qa_plot), so that the output can be compared numerically
with the original package.

This module is pure Python and does not require CASA.

Example:
    from phangsPipeline import utilsQAModulePlots as qamp

    qamp.plot_cube_statistics(
        infile='ngc1097_12m+7m+tp_co21_pbcorr_trimmed_k.fits',
        outfile_root='/path/to/qa/cube_statistics',
        stage='postprocess')
"""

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
        length NAXIS3.
    """

    if infile is None:
        logger.error("Need an input file.")
        return (None)

    if not os.path.isfile(infile):
        logger.error("Input file not found: " + infile)
        return (None)

    stat_names = ['mean', 'median', 'std', 'min', 'max']

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fits.open(infile, memmap=True) as hdulist:

            header = hdulist[0].header
            data = hdulist[0].data

            # The pipeline writes 3D cubes (exportfits with dropstokes
            # and dropdeg). The original code indexes data[ichan] for
            # ichan < NAXIS3, which only works for a 3D cube.

            if data is None or data.ndim != 3:
                raise ValueError("Expected a 3D cube in the primary HDU of " + infile)

            nchan = header.get('NAXIS3', 0)
            if nchan == 0:
                raise ValueError("No channels in cube " + infile)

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
        dict: bmaj_arcsec, bmin_arcsec, bpa_deg, cdelt1_deg, cdelt2_deg.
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
            exist, do nothing. Defaults to False.

    Returns:
        str: Name of the PNG file, or None if nothing was made.

    Output files:
        {outfile_root}.png
        {outfile_root}.ecsv, an astropy Table with columns channels,
        mean, std, max, and for the imaging stage also median and min.
        The stage and input file are stored in the table metadata.
    """

    if stage not in QA_MODULE_STAGES:
        logger.error("stage %s not recognised" % stage)
        return (None)

    png_file, table_file = utilsQA.get_qa_plot_filenames(outfile_root=outfile_root)
    if png_file is None:
        return (None)

    # Check for existing output before reading the cube, which is slow
    # for large cubes.

    if os.path.isfile(png_file) and os.path.isfile(table_file) and not overwrite:
        logger.info("Found existing statistics plot: " + png_file)
        return (png_file)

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

        utilsQA.save_qa_plot(
            fig=fig, outfile_root=outfile_root, table=table,
            dpi=dpi, overwrite=True)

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
            exist, do nothing. Defaults to False.

    Returns:
        str: Name of the PNG file, or None if nothing was made.

    Raises:
        utilsQA.QACheckSkipped: if the header has no valid single beam
            (the original makes no plot in this case).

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

    png_file, table_file = utilsQA.get_qa_plot_filenames(outfile_root=outfile_root)
    if png_file is None:
        return (None)

    if os.path.isfile(png_file) and os.path.isfile(table_file) and not overwrite:
        logger.info("Found existing beam info plot: " + png_file)
        return (png_file)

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
        # (save_qa_plot closes it after a successful save), so that a
        # failing cube does not keep it in memory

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

            utilsQA.save_qa_plot(
                fig=fig, outfile_root=outfile_root, table=table,
                dpi=dpi, overwrite=True)
        finally:
            plt.close(fig)

    return (png_file)
