"""utilsQAMapPlots

QA plots of a single derived map (moment map, peak intensity, noise,
...), run by the QA handler (handlerQA.QAHandler) on each derived map
at each resolution. The per-cube plots are in utilsQACubePlots.

These are ported from the derived QA module of the PHANGS-ALMA QA
pipeline (phangs_alma_qa_pipeline) written by Daizhong Liu:
    modules/derived/derived_plots.py
    modules/derived/derived_utils.py

In the original package each plot reads the map from disk on its
own (plot_image reads it three times). Here each plot reads it once
with read_qa_map.

Every plot is saved together with the plotted data as an astropy
Table (see utilsQA.save_qa_plot), so that the output can be
compared numerically with the original package.

This module is pure Python and does not require CASA.

Example:
    from phangsPipeline import utilsQAMapPlots as qamp

    infile = 'ngc1097_12m+7m+tp_co21_1as_broad_mom0.fits'
    qamp.plot_derived_image(infile=infile, outfile_root='/path/to/qa/image')
    qamp.plot_derived_histogram(infile=infile,
                                outfile_root='/path/to/qa/histogram')
    qamp.plot_derived_summary(infile=infile,
                              outfile_root='/path/to/qa/derived_summary')
"""

import logging
import os
import warnings

import numpy as np
from astropy.io import fits
from astropy.table import Table

from . import utilsQA
from . import utilsQACubePlots

logger = logging.getLogger(__name__)


##############################################################
# Reading maps
##############################################################

def read_qa_map(infile=None):
    """
    Read a derived map for the QA plots and return (data, header,
    input_ndim).

    As in the original package (read_fits_image in Daizhong Liu's
    modules/derived/derived_utils.py), the data are read with
    astropy.io.fits.getdata, and an input with more than 2
    dimensions (e.g. the noise cube) is averaged over its first axis
    (numpy.nanmean over axis 0) before it is plotted.

    The whole file is read into memory. The derived maps are small;
    the noise cube is read in full, as in the original.

    Cleanup candidate (QA port, issue #20): overlaps with
    utilsTestImagingPlots._read_image_data.

    Args:
        infile (str): Name of the FITS file.

    Returns:
        tuple: (data, header, input_ndim), where data is the 2D
        array that is plotted, header the FITS header and input_ndim
        the number of dimensions of the data in the file.
    """

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        data, header = fits.getdata(infile, header=True)

    input_ndim = data.ndim

    if data.ndim > 2:
        with warnings.catch_warnings():
            # All-NaN pixels give a RuntimeWarning and NaN, as in the
            # original
            warnings.simplefilter('ignore')
            data = np.nanmean(data, axis=0)

    return (data, header, input_ndim)


##############################################################
# Product type
##############################################################

def determine_product_type(infile=None):
    """
    Return the type of a derived product (e.g. 'moment_0'), from its
    file name. The type is shown in the plot titles and chooses the
    colour range of masks.

    Ported unchanged from determine_product_type in Daizhong Liu's
    modules/derived/derived_utils.py, including its bugs (QA port,
    issue #20, fixed in issue #23; not changed here):
        - '_tpeak12p5' and '_etpeak12p5' are tested after '_tpeak'
          and '_etpeak', so they give 'peak_intensity' and
          'error_peak_intensity'.
        - The pipeline masks are named _strictmask, _broadmask and
          _flatstrictmask (no '_mask'), so they give 'unknown'.

    Cleanup candidate: the QA handler knows the moment name and its
    extension from the moment key, which could give the type
    directly.

    Args:
        infile (str): Name (or path) of the FITS file.

    Returns:
        str: The product type, or 'unknown'.
    """

    basename = os.path.basename(infile)

    if '_mom0' in basename:
        return ('moment_0')
    elif '_mom1' in basename:
        return ('moment_1')
    elif '_mom2' in basename:
        return ('moment_2')
    elif '_emom0' in basename:
        return ('error_moment_0')
    elif '_emom1' in basename:
        return ('error_moment_1')
    elif '_emom2' in basename:
        return ('error_moment_2')
    elif '_tpeak' in basename:
        return ('peak_intensity')
    elif '_etpeak' in basename:
        return ('error_peak_intensity')
    elif '_tpeak12p5' in basename:
        return ('peak_intensity_12p5')
    elif '_etpeak12p5' in basename:
        return ('error_peak_intensity_12p5')
    elif '_mask' in basename:
        if '_strict' in basename:
            return ('mask_strict')
        elif '_broad' in basename:
            return ('mask_broad')
        return ('mask')
    elif '_coverage' in basename:
        return ('coverage')
    elif '_noise' in basename:
        return ('noise')
    elif '_ew' in basename:
        return ('equivalent_width')
    elif '_eew' in basename:
        return ('error_equivalent_width')
    else:
        return ('unknown')


##############################################################
# Image of the map
##############################################################

def plot_derived_image(
        infile=None,
        outfile_root=None,
        stage='derived',
        res_tag=None,
        dpi=utilsQA.QA_DPI,
        overwrite=True,
):
    """
    Plot a derived map as an image, with WCS axes, a colour bar
    labelled with BUNIT, the object and product type in the title and
    the minimum, maximum and mean of the map in a text box.

    Ported from plot_image in Daizhong Liu's
    modules/derived/derived_plots.py. The colour range is the 5th to
    95th percentile of the map, or 0 to 1 if the product type
    contains 'mask'. A 3D input (the noise cube) is averaged over its
    first axis (see read_qa_map). The original saves the plot as
    image_{product type}.png; here it is {outfile_root}.png, in a
    directory per map (see handlerQA), so that two maps with the same
    product type (e.g. broad_mom0 and strict_mom0, both 'moment_0')
    do not overwrite each other.

    Notes kept from the original (QA port, issue #20; not changed):
        - The product type comes from the file name and is wrong for
          some pipeline maps (see determine_product_type, issue #23).
        - A linear 5-95 percentile stretch, which hides both the
          faint emission and the peaks of moment-0 maps.
        - The fallback to plain pixel axes never runs: astropy's WCS
          accepts any header, so a map without a celestial WCS fails
          (ValueError from the RA/Dec tick formatters; recorded as
          failed by the QA handler). The pipeline maps always have
          one. Issue #23.

    Args:
        infile (str): Name of the FITS map.
        outfile_root (str): Full path of the output files, without
            extension (e.g. {outdir}/image).
        stage (str, optional): Only 'derived'. Passed by the QA
            handler and stored in the table metadata.
        res_tag (str, optional): Resolution of the map (e.g. '1as',
            None for the native resolution), stored in the table
            metadata.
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
        {outfile_root}.ecsv, an astropy Table with one row and
        columns product_type, bunit, nx, ny, vmin and vmax (the
        colour range), and min, max and mean (the values in the
        text box). The stage, res_tag, input file and the number of
        dimensions of the input are stored in the table metadata.
    """

    if stage != 'derived':
        logger.error("stage %s not recognised" % stage)
        return (None)

    # Check for existing output before reading the map. Raises
    # utilsQA.QACheckSkipped if it exists.

    png_file, table_file = utilsQA.check_existing_qa_output(
        outfile_root=outfile_root, overwrite=overwrite)
    if png_file is None:
        return (None)

    if infile is None or not os.path.isfile(infile):
        logger.error("Input file not found: " + str(infile))
        return (None)

    data, header, input_ndim = read_qa_map(infile=infile)

    product_type = determine_product_type(infile=infile)

    # Header values as in extract_image_info of the original

    bunit = header.get('BUNIT', '').strip()
    object_name = header.get('OBJECT', '').strip()

    import matplotlib
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            wcs = WCS(header, naxis=2)
        has_wcs = True
    except Exception:
        has_wcs = False

    with warnings.catch_warnings():
        # An all-NaN map gives NaN, as in the original
        warnings.simplefilter('ignore')
        vmin = np.nanpercentile(data, 5)
        vmax = np.nanpercentile(data, 95)
        data_min = np.nanmin(data)
        data_max = np.nanmax(data)
        data_mean = np.nanmean(data)

    # The original also has a branch for 'moment' types, with the
    # same colour map

    if 'mask' in product_type:
        vmin = 0
        vmax = 1

    # Use the matplotlib settings of the original package for this
    # plot only

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):

        fig = plt.figure(figsize=(10, 8))

        # Close the figure also if something fails before it is saved
        # (save_qa_plot closes it once it is called)

        saved = False
        try:
            if has_wcs:
                ax = fig.add_subplot(111, projection=wcs)
            else:
                ax = fig.add_subplot(111)

            im = ax.imshow(data, origin='lower', cmap='viridis', vmin=vmin, vmax=vmax)

            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(bunit)

            if has_wcs:
                ax.coords[0].set_major_formatter('hh:mm:ss.s')
                ax.coords[1].set_major_formatter('dd:mm:ss')

            ax.set_xlabel('RA')
            ax.set_ylabel('Dec')
            ax.set_title('%s\n%s' % (object_name, product_type))

            stats_text = 'Min: %.3e\n' % data_min
            stats_text += 'Max: %.3e\n' % data_max
            stats_text += 'Mean: %.3e' % data_mean

            props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', bbox=props)

            fig.tight_layout()

            table = Table({
                'product_type': [product_type],
                'bunit': [bunit],
                'nx': np.array([data.shape[-1]], dtype=int),
                'ny': np.array([data.shape[-2]], dtype=int),
                'vmin': np.array([vmin], dtype=float),
                'vmax': np.array([vmax], dtype=float),
                'min': np.array([data_min], dtype=float),
                'max': np.array([data_max], dtype=float),
                'mean': np.array([data_mean], dtype=float),
            })
            table.meta['stage'] = stage
            table.meta['res_tag'] = res_tag
            table.meta['infile'] = infile
            table.meta['input_ndim'] = int(input_ndim)

            saved = utilsQA.save_qa_plot(
                fig=fig, outfile_root=outfile_root, table=table, dpi=dpi)
        finally:
            plt.close(fig)

    # Nothing was written: the QA handler records this as failed

    if not saved:
        return (None)

    return (png_file)


##############################################################
# Histogram of the pixel values
##############################################################

def plot_derived_histogram(
        infile=None,
        outfile_root=None,
        stage='derived',
        res_tag=None,
        dpi=utilsQA.QA_DPI,
        overwrite=True,
):
    """
    Plot the histogram of the finite pixel values of a derived map,
    with the number of pixels, mean, median and standard deviation in
    a text box.

    Ported from plot_histogram in Daizhong Liu's
    modules/derived/derived_plots.py. The number of bins is
    min(100, int(sqrt(N))) for N finite pixels, or the bins [0, 1, 2]
    (ticks at 0 and 1) if the product type contains 'mask'. A 3D
    input (the noise cube) is averaged over its first axis (see
    read_qa_map). The original saves the plot as histogram.png; here
    it is {outfile_root}.png, in a directory per map (see handlerQA).

    The statistics in the text box are those of
    utilsQACubePlots.compute_plane_statistics, which uses the same
    numpy calls on the finite pixels as the original.

    Notes kept from the original (QA port, issue #21; not changed):
        - The mask branch never applies to the pipeline masks, whose
          product type is 'unknown' (see determine_product_type,
          issue #23).
        - Linear counts: for the skewed moment-0 and peak-intensity
          maps most pixels fall in one bin.
        - Std is the population standard deviation (ddof = 0).

    Args:
        infile (str): Name of the FITS map.
        outfile_root (str): Full path of the output files, without
            extension (e.g. {outdir}/histogram).
        stage (str, optional): Only 'derived'. Passed by the QA
            handler and stored in the table metadata.
        res_tag (str, optional): Resolution of the map (e.g. '1as',
            None for the native resolution), stored in the table
            metadata.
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
            False, or if the map has no finite pixels (the original
            makes no plot then).

    Output files:
        {outfile_root}.png
        {outfile_root}.ecsv, an astropy Table with one row per bar and
        columns bin_lo, bin_hi and count (the values returned by
        matplotlib's hist, i.e. exactly the bars drawn). The text box
        values (n_pixels, mean, median, std), product_type, bunit,
        stage, res_tag and input file are stored in the table
        metadata.
    """

    if stage != 'derived':
        logger.error("stage %s not recognised" % stage)
        return (None)

    # Check for existing output before reading the map. Raises
    # utilsQA.QACheckSkipped if it exists.

    png_file, table_file = utilsQA.check_existing_qa_output(
        outfile_root=outfile_root, overwrite=overwrite)
    if png_file is None:
        return (None)

    if infile is None or not os.path.isfile(infile):
        logger.error("Input file not found: " + str(infile))
        return (None)

    data, header, input_ndim = read_qa_map(infile=infile)

    valid_data = data[np.isfinite(data)]

    if len(valid_data) == 0:
        raise utilsQA.QACheckSkipped("No finite pixels in " + str(infile))

    product_type = determine_product_type(infile=infile)
    bunit = header.get('BUNIT', '').strip()

    stats = utilsQACubePlots.compute_plane_statistics(data=valid_data)

    import matplotlib
    import matplotlib.pyplot as plt

    # Use the matplotlib settings of the original package for this
    # plot only

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):

        fig, ax = plt.subplots(figsize=(10, 6))

        # Close the figure also if something fails before it is saved
        # (save_qa_plot closes it once it is called)

        saved = False
        try:
            if 'mask' in product_type:
                bins = [0, 1, 2]
                counts, edges, _ = ax.hist(valid_data, bins=bins, edgecolor='black', alpha=0.7)
                ax.set_xticks([0, 1])
            else:
                n_bins = min(100, int(np.sqrt(len(valid_data))))
                counts, edges, _ = ax.hist(valid_data, bins=n_bins, edgecolor='black', alpha=0.7)

            ax.set_xlabel('Pixel Value (%s)' % bunit)
            ax.set_ylabel('Count')
            ax.set_title('Pixel Value Distribution\n%s' % os.path.basename(infile))
            ax.grid(True, alpha=0.3)

            stats_text = 'N pixels: %d\n' % stats['n_valid']
            stats_text += 'Mean: %.3e\n' % stats['mean']
            stats_text += 'Median: %.3e\n' % stats['median']
            stats_text += 'Std: %.3e' % stats['std']

            props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', horizontalalignment='right', bbox=props)

            fig.tight_layout()

            edges = np.asarray(edges, dtype=float)
            table = Table({
                'bin_lo': edges[:-1],
                'bin_hi': edges[1:],
                'count': np.asarray(counts, dtype=float),
            })
            table.meta['n_pixels'] = int(stats['n_valid'])
            table.meta['mean'] = stats['mean']
            table.meta['median'] = stats['median']
            table.meta['std'] = stats['std']
            table.meta['product_type'] = product_type
            table.meta['bunit'] = bunit
            table.meta['stage'] = stage
            table.meta['res_tag'] = res_tag
            table.meta['infile'] = infile
            table.meta['input_ndim'] = int(input_ndim)

            saved = utilsQA.save_qa_plot(
                fig=fig, outfile_root=outfile_root, table=table, dpi=dpi)
        finally:
            plt.close(fig)

    # Nothing was written: the QA handler records this as failed

    if not saved:
        return (None)

    return (png_file)


##############################################################
# Text summary of the map
##############################################################

def get_derived_summary_text(infile=None, info=None, stats=None):
    """
    Text of the two boxes of the derived map summary, and the values
    shown in them.

    Ported from the text lines of plot_derived_summary in Daizhong
    Liu's modules/derived/derived_plots.py, with the same defaults for
    missing values (an unreadable file shows 'unknown', N/A and 0).

    Notes kept from the original (QA port, issue #22; not changed):
        - The minor axis is always 0: the original reads the key
          'beam_minor_arcsec', but extract_image_info stores
          'beam_min_arcsec' (issue #23; the same bug as the
          postprocess summary, issue #15).

    Args:
        infile (str): Name of the FITS map (only its base name is
            shown).
        info (dict): Header values from utilsQACubePlots.get_summary_info
            (an empty dict if the file could not be read), plus
            'product_type'.
        stats (dict): Statistics from
            utilsQACubePlots.compute_plane_statistics (an empty dict if
            the file could not be read).

    Returns:
        tuple: (summary_text, stats_text, shown), the text of the
        header box and of the statistics box, and a dict of the values
        shown.
    """

    if info is None:
        info = {}
    if stats is None:
        stats = {}

    shown = {
        'file': os.path.basename(infile),
        'product_type': info.get('product_type', 'unknown'),
        'object': info.get('object', 'N/A'),
        'telescope': info.get('telename', 'N/A'),
        'date': info.get('date', 'N/A'),
        'nx': info.get('nx', 0),
        'ny': info.get('ny', 0),
        'bmaj_arcsec': info.get('beam_maj_arcsec', 0),
        # Bug kept from the original: wrong key, always 0 (issue #23)
        'bmin_arcsec': info.get('beam_minor_arcsec', 0),
        'bpa_deg': info.get('beam_pa_deg', 0),
        'bunit': info.get('bunit', 'N/A'),
        'n_valid': stats.get('n_valid', 0),
        'mean': stats.get('mean', 0),
        'median': stats.get('median', 0),
        'std': stats.get('std', 0),
        'min': stats.get('min', 0),
        'max': stats.get('max', 0),
    }

    summary_text = 'Derived Product Summary\n\n'
    summary_text += 'File: %s\n\n' % shown['file']
    summary_text += 'Product Type: %s\n' % shown['product_type']
    summary_text += 'Object: %s\n' % shown['object']
    summary_text += 'Telescope: %s\n' % shown['telescope']
    summary_text += 'Date: %s\n\n' % shown['date']
    summary_text += 'Image Size: %d x %d\n' % (shown['nx'], shown['ny'])
    summary_text += 'Beam: %.3f" x %.3f" @ %.1f°\n' % (
        shown['bmaj_arcsec'], shown['bmin_arcsec'], shown['bpa_deg'])
    summary_text += 'Unit: %s\n' % shown['bunit']

    stats_text = 'Statistics:\n\n'
    stats_text += 'N valid pixels: %d\n' % shown['n_valid']
    stats_text += 'Mean: %.4e\n' % shown['mean']
    stats_text += 'Median: %.4e\n' % shown['median']
    stats_text += 'Std: %.4e\n' % shown['std']
    stats_text += 'Min: %.4e\n' % shown['min']
    stats_text += 'Max: %.4e' % shown['max']

    return (summary_text, stats_text, shown)


def plot_derived_summary(
        infile=None,
        outfile_root=None,
        stage='derived',
        res_tag=None,
        dpi=utilsQA.QA_DPI,
        overwrite=True,
):
    """
    Plot a text-only summary of a derived map: header values (file,
    product type, object, telescope, date, size, beam, unit) and the
    statistics of the finite pixels (number, mean, median, standard
    deviation, minimum, maximum).

    Ported from plot_derived_summary in Daizhong Liu's
    modules/derived/derived_plots.py. The header values come from
    utilsQACubePlots.get_summary_info (issue #14) and the statistics
    from utilsQACubePlots.compute_plane_statistics (issue #5), which
    read the same keywords and use the same numpy calls as the
    original. A 3D input (the noise cube) is averaged over its first
    axis (see read_qa_map). The original saves the plot as
    derived_summary.png; here it is {outfile_root}.png, in a directory
    per map (see handlerQA).

    As in the original, a file that cannot be read still gives a
    summary, with the defaults ('unknown', N/A and 0), and a map
    without finite pixels shows N valid pixels 0 and NaN statistics.

    Notes kept from the original (QA port, issue #22; not changed):
        - The minor axis is always 0 (see get_derived_summary_text,
          issue #23).
        - The product type is wrong for some pipeline maps (see
          determine_product_type, issue #23).
        - The fixed text panel carries no information, and the
          original also looks up associated files (only the map
          itself) without showing them; that lookup is not ported.

    Args:
        infile (str): Name of the FITS map.
        outfile_root (str): Full path of the output files, without
            extension (e.g. {outdir}/derived_summary).
        stage (str, optional): Only 'derived'. Passed by the QA
            handler and stored in the table metadata.
        res_tag (str, optional): Resolution of the map (e.g. '1as',
            None for the native resolution), stored in the table
            metadata.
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
        values shown: file, product_type, object, telescope, date, nx,
        ny, bmaj_arcsec, bmin_arcsec (as shown, i.e. 0), bpa_deg,
        bunit, n_valid, mean, median, std, min and max. The stage,
        res_tag and input file are stored in the table metadata.
    """

    if stage != 'derived':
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

    # Header values. As in the original, the product type is only set
    # if the file can be read.

    info = utilsQACubePlots.get_summary_info(infile=infile, stage=stage)
    if len(info) > 0:
        info['product_type'] = determine_product_type(infile=infile)

    # Statistics of the map, or none if it cannot be read

    try:
        data, header, input_ndim = read_qa_map(infile=infile)
        stats = utilsQACubePlots.compute_plane_statistics(data=data)
    except Exception as e:
        logger.warning("Could not read the data of " + str(infile) + ": " + str(e))
        stats = {}

    summary_text, stats_text, shown = get_derived_summary_text(
        infile=infile, info=info, stats=stats)

    import matplotlib
    import matplotlib.pyplot as plt

    # Use the matplotlib settings of the original package for this
    # plot only

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):

        fig = plt.figure(figsize=(14, 10))

        # Close the figure also if something fails before it is saved
        # (save_qa_plot closes it once it is called)

        saved = False
        try:
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

            ax1 = fig.add_subplot(gs[0, :])
            ax1.axis('off')
            ax1.text(0.05, 0.95, summary_text, transform=ax1.transAxes, fontsize=11,
                     verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

            ax2 = fig.add_subplot(gs[1, :])
            ax2.axis('off')
            ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes, fontsize=10,
                     verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

            ax3 = fig.add_subplot(gs[2, :])
            ax3.axis('off')
            ax3.text(0.5, 0.7, 'PHANGS ALMA QA - Derived Product Quality Assessment',
                     ha='center', va='center', fontsize=14, fontweight='bold')

            columns = {}
            for key in ['file', 'product_type', 'object', 'telescope', 'date', 'bunit']:
                columns[key] = [str(shown[key])]
            for key in ['nx', 'ny', 'n_valid']:
                columns[key] = np.array([shown[key]], dtype=int)
            for key in ['bmaj_arcsec', 'bmin_arcsec', 'bpa_deg', 'mean', 'median', 'std', 'min', 'max']:
                columns[key] = np.array([shown[key]], dtype=float)

            table = Table(columns)
            table.meta['stage'] = stage
            table.meta['res_tag'] = res_tag
            table.meta['infile'] = infile

            saved = utilsQA.save_qa_plot(
                fig=fig, outfile_root=outfile_root, table=table, dpi=dpi)
        finally:
            plt.close(fig)

    # Nothing was written: the QA handler records this as failed

    if not saved:
        return (None)

    return (png_file)
