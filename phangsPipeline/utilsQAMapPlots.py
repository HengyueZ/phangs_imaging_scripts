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
    qamp.plot_derived_histogram(infile=infile, outfile_root='/path/to/qa/histogram')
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
