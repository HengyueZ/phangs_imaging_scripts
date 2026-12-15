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

The signal masks (strict, broad and flat masks) are new output, not
in the original (issue #41): a 3D mask is shown as its mask depth,
the number of masked channels at each pixel, with the fraction of
the field of view that has at least one masked channel.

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
import re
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

def read_qa_map(infile=None, fov_file=None):
    """
    Read a derived map for the QA plots and return (data, header,
    input_ndim).

    A signal mask (product type containing 'mask') is read with
    read_mask_map instead: a 3D mask gives its mask depth, and the
    pixels outside the field of view of fov_file are blanked (issue
    #41). Other maps are read as below and fov_file is ignored.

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
        fov_file (str, optional): For a mask, the derived cube whose
            field of view is used (see read_mask_map).

    Returns:
        tuple: (data, header, input_ndim), where data is the 2D
        array that is plotted, header the FITS header and input_ndim
        the number of dimensions of the data in the file.
    """

    if is_mask_type(determine_product_type(infile=infile)):
        return (read_mask_map(infile=infile, fov_file=fov_file))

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
# Signal masks (issue #41; not in the original package)
##############################################################

def is_mask_type(product_type=None):
    """
    True if the product type is a signal mask ('mask', 'mask_strict'
    or 'mask_broad', see determine_product_type).
    """

    return ('mask' in str(product_type))


def get_fov_footprint(cube_file=None):
    """
    Return the field of view of a cube as a 2D boolean array: True
    where at least one channel is finite.

    The pipeline writes the masks as 0/1 integers without NaN, so a
    mask alone can't tell a pixel outside the field of view from a
    pixel without signal. The footprint of the cube at the same
    resolution (handlerDerived makes the mask from it) gives the
    field of view. The cube is read one channel at a time
    (utilsQACubePlots.open_qa_cube).

    Args:
        cube_file (str): Name of the FITS cube.

    Returns:
        numpy.ndarray: 2D boolean array (ny, nx).
    """

    with utilsQACubePlots.open_qa_cube(cube_file) as (header, data):
        footprint = np.zeros(data.shape[1:], dtype=bool)
        for ichan in range(data.shape[0]):
            footprint |= np.isfinite(np.asarray(data[ichan]))

    return (footprint)


def read_mask_map(infile=None, fov_file=None):
    """
    Read a signal mask for the QA plots and return (data, header,
    input_ndim), like read_qa_map.

    New in the QA (issue #41): the original package plots no pipeline
    mask (its product types don't match the pipeline mask names).

    - A 3D mask (the pipeline writes all its masks as cubes: strict,
      broad and flat masks) gives its mask depth: the
      number of masked channels (value > 0) at each pixel, summed
      over the channels and read one channel at a time. It is not the
      mean over the channels used for other cubes (read_qa_map).
    - A 2D mask (e.g. a mask file made outside the pipeline) is read
      as it is, as float.
    - If fov_file is given, pixels outside the field of view of that
      cube (see get_fov_footprint) are NaN, so that they are left out
      of the plots and of the masked fraction (get_mask_fraction).
      A footprint with a different shape from the mask is not used
      (warning).

    Args:
        infile (str): Name of the FITS mask.
        fov_file (str, optional): Derived cube at the same resolution
            as the mask. Defaults to None (all pixels used).

    Returns:
        tuple: (data, header, input_ndim), where data is the 2D mask
        depth (3D mask) or the mask (2D mask).
    """

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        header = fits.getheader(infile)

    input_ndim = int(header.get('NAXIS', 0))

    if input_ndim > 2:
        with utilsQACubePlots.open_qa_cube(infile) as (header, data):
            header = header.copy()
            depth = np.zeros(data.shape[1:], dtype=float)
            for ichan in range(data.shape[0]):
                depth += (np.nan_to_num(np.asarray(data[ichan], dtype=float)) > 0)
        data = depth
    else:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = np.asarray(fits.getdata(infile), dtype=float)

    if fov_file is not None:
        footprint = get_fov_footprint(cube_file=fov_file)
        if footprint.shape == data.shape:
            data[~footprint] = np.nan
        else:
            logger.warning(
                "Field of view of %s has shape %s, mask %s has %s; not used"
                % (fov_file, footprint.shape, infile, data.shape))

    return (data, header, input_ndim)


def get_mask_fraction(data=None):
    """
    Return (n_fov, n_masked, fraction) for a mask or mask depth map
    (see read_mask_map): the number of finite pixels (the field of
    view, if it was given), the number of those with at least one
    masked channel (value > 0), and their ratio (NaN without finite
    pixels).
    """

    finite = np.isfinite(data)
    n_fov = int(np.count_nonzero(finite))
    n_masked = int(np.count_nonzero(data[finite] > 0))
    fraction = n_masked / n_fov if n_fov > 0 else np.nan

    return (n_fov, n_masked, fraction)


def get_mask_fraction_text(data=None, input_ndim=None):
    """
    One line with the masked fraction of a mask (see
    get_mask_fraction), for the text boxes of the plots.
    """

    n_fov, n_masked, fraction = get_mask_fraction(data=data)

    if input_ndim is not None and input_ndim > 2:
        what = 'with >= 1 masked channel'
    else:
        what = 'masked'

    return ('Pixels %s: %d / %d (%.1f%%)' % (what, n_masked, n_fov, 100. * fraction))


def add_mask_columns(table=None, data=None, input_ndim=None, fov_file=None):
    """
    Add the masked fraction (n_fov, n_masked, masked_fraction, see
    get_mask_fraction) to the metadata of the QA table of a mask,
    with the definition of the mask depth for a 3D mask and the cube
    that gave the field of view (issue #41).
    """

    n_fov, n_masked, fraction = get_mask_fraction(data=data)
    table.meta['n_fov'] = n_fov
    table.meta['n_masked'] = n_masked
    table.meta['masked_fraction'] = float(fraction)
    table.meta['fov_file'] = fov_file
    if input_ndim is not None and input_ndim > 2:
        table.meta['map_definition'] = MASK_DEPTH_DEFINITION

    return (table)


MASK_DEPTH_DEFINITION = (
    'mask depth: number of masked channels per pixel; NaN outside the '
    'field of view (issue #41)')


##############################################################
# Product type
##############################################################

def determine_product_type(infile=None):
    """
    Return the type of a derived product (e.g. 'moment_0'), from its
    file name. The type is shown in the plot titles and chooses the
    colour range of masks.

    Ported from determine_product_type in Daizhong Liu's
    modules/derived/derived_utils.py, with two bugs fixed (issue #23):
        - '_tpeak12p5' and '_etpeak12p5' are now tested before
          '_tpeak' and '_etpeak'. The original tests them after, so
          they gave 'peak_intensity' and 'error_peak_intensity'.
        - The pipeline mask names (_strictmask, _broadmask,
          _flatstrictmask, _flatbroadmask) are now recognised. The
          original only matches '_mask', so they gave 'unknown'.

    Added (issue #41; not in the original): the velocity at the
    peak ('_vpeak', 'velocity_peak') and from the quadratic fit
    ('_vquad', 'velocity_quadratic'), and their error maps. They
    were 'unknown' before; only the titles and tables change.

    The type is taken from the file name, not from the moment key,
    so that the plot functions also work on a file alone; the key
    could not tell the two peak intensities apart either (both have
    algorithm 'tpeak').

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
    elif '_tpeak12p5' in basename:
        return ('peak_intensity_12p5')
    elif '_etpeak12p5' in basename:
        return ('error_peak_intensity_12p5')
    elif '_tpeak' in basename:
        return ('peak_intensity')
    elif '_etpeak' in basename:
        return ('error_peak_intensity')
    elif '_vpeak' in basename:
        return ('velocity_peak')
    elif '_evpeak' in basename:
        return ('error_velocity_peak')
    elif '_vquad' in basename:
        return ('velocity_quadratic')
    elif '_evquad' in basename:
        return ('error_velocity_quadratic')
    elif ('_mask' in basename
          or re.search(r'_(flat)?(strict|broad)mask', basename) is not None):
        if '_strict' in basename or 'strictmask' in basename:
            return ('mask_strict')
        elif '_broad' in basename or 'broadmask' in basename:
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
        fov_file=None,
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

    Signal masks (issue #41; new, the original plots no pipeline
    mask): a 3D mask is shown as its mask depth (see read_mask_map),
    with the colour range 0 to the largest depth and the colour bar
    labelled 'Masked channels'; a 2D mask keeps the range 0 to 1.
    Pixels outside the field of view of fov_file are blank, and the
    text box adds the masked fraction (see get_mask_fraction).

    Fixed from the original (issue #23): a map without a celestial
    WCS is drawn with pixel axes. The original's fallback never ran,
    because astropy's WCS accepts any header, so such a map failed on
    the RA/Dec tick formatters. The pipeline maps always have one.

    Notes kept from the original (QA port, issue #20; not changed):
        - A linear 5-95 percentile stretch, which hides both the
          faint emission and the peaks of moment-0 maps.

    Args:
        infile (str): Name of the FITS map.
        outfile_root (str): Full path of the output files, without
            extension (e.g. {outdir}/image).
        stage (str, optional): Only 'derived'. Passed by the QA
            handler and stored in the table metadata.
        res_tag (str, optional): Resolution of the map (e.g. '1as',
            None for the native resolution), stored in the table
            metadata.
        fov_file (str, optional): For a signal mask, the derived
            cube whose field of view is used (see read_mask_map);
            ignored for other maps. Passed by the QA handler.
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
        dimensions of the input are stored in the table metadata; for
        a mask also n_fov, n_masked, masked_fraction and fov_file,
        and map_definition for a 3D mask (see add_mask_columns).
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

    data, header, input_ndim = read_qa_map(infile=infile, fov_file=fov_file)

    product_type = determine_product_type(infile=infile)

    # Header values as in extract_image_info of the original

    bunit = header.get('BUNIT', '').strip()
    object_name = header.get('OBJECT', '').strip()

    import matplotlib
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS

    # Use WCS axes only for a celestial WCS. The original sets
    # has_wcs whenever WCS() succeeds, which it does for any header,
    # so a map without RA/Dec failed on the sexagesimal tick labels
    # (fixed in issue #23).

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            wcs = WCS(header, naxis=2)
        has_wcs = bool(wcs.has_celestial)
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

    # Masks (issue #41): a mask depth map (3D mask) from 0 to the
    # largest number of masked channels, a 2D mask from 0 to 1 as
    # in the original

    is_mask = is_mask_type(product_type)
    is_depth = is_mask and input_ndim > 2

    if is_depth:
        vmin = 0
        vmax = max(1, data_max) if np.isfinite(data_max) else 1
    elif is_mask:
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
            cbar.set_label('Masked channels' if is_depth else bunit)

            if has_wcs:
                ax.coords[0].set_major_formatter('hh:mm:ss.s')
                ax.coords[1].set_major_formatter('dd:mm:ss')

            if has_wcs:
                ax.set_xlabel('RA')
                ax.set_ylabel('Dec')
            else:
                ax.set_xlabel('x [pixel]')
                ax.set_ylabel('y [pixel]')
            ax.set_title('%s\n%s' % (object_name, product_type))

            stats_text = 'Min: %.3e\n' % data_min
            stats_text += 'Max: %.3e\n' % data_max
            stats_text += 'Mean: %.3e' % data_mean
            if is_mask:
                stats_text += '\n' + get_mask_fraction_text(data=data, input_ndim=input_ndim)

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
            if is_mask:
                add_mask_columns(table=table, data=data, input_ndim=input_ndim,
                                 fov_file=fov_file)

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
        fov_file=None,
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

    Signal masks (issue #41; new): a 3D mask gives the histogram of
    its mask depth (see read_mask_map), one bar per number of masked
    channels from 1 to the largest depth (bin edges at half
    integers), without the pixels with no masked channel, which
    would dwarf the others; the counts stay linear. The statistics
    in the text box are those of all field-of-view pixels, zeros
    included, plus the masked fraction (see get_mask_fraction). A
    2D mask keeps the bins [0, 1, 2] and gets the masked fraction.

    The statistics in the text box are those of
    utilsQACubePlots.compute_plane_statistics, which uses the same
    numpy calls on the finite pixels as the original.

    Notes kept from the original (QA port, issue #21; not changed):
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
        fov_file (str, optional): For a signal mask, the derived
            cube whose field of view is used (see read_mask_map);
            ignored for other maps. Passed by the QA handler.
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
        metadata; for a mask also n_fov, n_masked, masked_fraction and
        fov_file, and map_definition for a 3D mask (see
        add_mask_columns).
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

    data, header, input_ndim = read_qa_map(infile=infile, fov_file=fov_file)

    valid_data = data[np.isfinite(data)]

    if len(valid_data) == 0:
        raise utilsQA.QACheckSkipped("No finite pixels in " + str(infile))

    product_type = determine_product_type(infile=infile)
    bunit = header.get('BUNIT', '').strip()

    stats = utilsQACubePlots.compute_plane_statistics(data=valid_data)

    is_mask = is_mask_type(product_type)
    is_depth = is_mask and input_ndim > 2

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
            if is_depth:
                # Mask depth (issue #41): one bar per number of masked
                # channels, without the pixels with none (most of the
                # field of view; their share is in the text box)
                max_depth = int(np.max(valid_data))
                bins = np.arange(0.5, max(max_depth, 1) + 1.0, 1.0)
                counts, edges, _ = ax.hist(valid_data[valid_data >= 1], bins=bins,
                                           edgecolor='black', alpha=0.7)
            elif is_mask:
                bins = [0, 1, 2]
                counts, edges, _ = ax.hist(valid_data, bins=bins, edgecolor='black', alpha=0.7)
                ax.set_xticks([0, 1])
            else:
                n_bins = min(100, int(np.sqrt(len(valid_data))))
                counts, edges, _ = ax.hist(valid_data, bins=n_bins, edgecolor='black', alpha=0.7)

            if is_depth:
                ax.set_xlabel('Masked channels (pixels with at least one)')
            else:
                ax.set_xlabel('Pixel Value (%s)' % bunit)
            ax.set_ylabel('Count')
            ax.set_title('Pixel Value Distribution\n%s' % os.path.basename(infile))
            ax.grid(True, alpha=0.3)

            stats_text = 'N pixels: %d\n' % stats['n_valid']
            stats_text += 'Mean: %.3e\n' % stats['mean']
            stats_text += 'Median: %.3e\n' % stats['median']
            stats_text += 'Std: %.3e' % stats['std']
            if is_mask:
                stats_text += '\n' + get_mask_fraction_text(data=data, input_ndim=input_ndim)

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
            if is_mask:
                add_mask_columns(table=table, data=data, input_ndim=input_ndim,
                                 fov_file=fov_file)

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

    Fixed from the original (issue #23): the minor axis was always
    0, because the original reads the key 'beam_minor_arcsec' but
    extract_image_info stores 'beam_min_arcsec' (the same bug as the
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
        'bmin_arcsec': info.get('beam_min_arcsec', 0),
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
        fov_file=None,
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

    Signal masks (issue #41; new): the statistics are those of the
    mask depth of a 3D mask (see read_mask_map) in the field of view,
    and the statistics box adds the masked fraction (see
    get_mask_fraction).

    As in the original, a file that cannot be read still gives a
    summary, with the defaults ('unknown', N/A and 0), and a map
    without finite pixels shows N valid pixels 0 and NaN statistics.

    Notes kept from the original (QA port, issue #22; not changed):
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
        fov_file (str, optional): For a signal mask, the derived
            cube whose field of view is used (see read_mask_map);
            ignored for other maps. Passed by the QA handler.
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
        res_tag and input file are stored in the table metadata; for
        a mask also n_fov, n_masked, masked_fraction and fov_file, and
        map_definition for a 3D mask (see add_mask_columns).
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

    data = None
    input_ndim = None
    try:
        data, header, input_ndim = read_qa_map(infile=infile, fov_file=fov_file)
        stats = utilsQACubePlots.compute_plane_statistics(data=data)
    except Exception as e:
        logger.warning("Could not read the data of " + str(infile) + ": " + str(e))
        stats = {}

    summary_text, stats_text, shown = get_derived_summary_text(
        infile=infile, info=info, stats=stats)

    # Masks (issue #41): the statistics are those of the mask depth
    # (3D mask) in the field of view, plus the masked fraction

    is_mask = data is not None and is_mask_type(determine_product_type(infile=infile))
    if is_mask:
        stats_text += '\n' + get_mask_fraction_text(data=data, input_ndim=input_ndim)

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
            if is_mask:
                add_mask_columns(table=table, data=data, input_ndim=input_ndim,
                                 fov_file=fov_file)

            saved = utilsQA.save_qa_plot(
                fig=fig, outfile_root=outfile_root, table=table, dpi=dpi)
        finally:
            plt.close(fig)

    # Nothing was written: the QA handler records this as failed

    if not saved:
        return (None)

    return (png_file)
