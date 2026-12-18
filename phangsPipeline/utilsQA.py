"""utilsQA

Shared utility functions for the quality assessment (QA) handler
(handlerQA.QAHandler) and the QA plot modules.

Every QA plot is saved together with the data that were plotted, so
that the output can be compared numerically (e.g., against the
original QA package). The plot goes to {outfile_root}.png and the
data, as an astropy Table, to {outfile_root}.ecsv.

The QA plots are ported from the PHANGS-ALMA QA pipeline
(phangs_alma_qa_pipeline) written by Daizhong Liu, which includes
diagnostics derived from IDL code by Annie Hughes.

This module is pure Python and does not require CASA.

Example:
    from phangsPipeline import utilsQA

    fig, ax = plt.subplots()
    ax.plot(channels, rms)
    utilsQA.save_qa_plot(
        fig=fig, outfile_root='/path/to/qa/cube_statistics',
        table={'channels': channels, 'rms': rms})
"""

import logging
import os

from astropy.table import Table

logger = logging.getLogger(__name__)

# Plot resolution and matplotlib settings of the original package
# (COMMON_DPI and setup_matplotlib in Daizhong Liu's
# modules/*/*_plots.py). The original sets these globally; here they
# are applied with matplotlib.rc_context(QA_RCPARAMS) while each plot
# is made, so that the rest of the pipeline is not affected.

QA_DPI = 200

QA_RCPARAMS = {
    'axes.labelsize': '12',
    'axes.grid': True,
    'axes.formatter.useoffset': False,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.labelsize': '8',
    'ytick.labelsize': '8',
    'xtick.top': True,
    'ytick.right': True,
    'grid.color': 'b0b0b0',
    'grid.linestyle': '--',
    'grid.linewidth': 0.25,
    'grid.alpha': 0.8,
    'legend.fontsize': '9',
    'legend.borderaxespad': 0.2,
}


##############################################################
# Skipped checks
##############################################################

class QACheckSkipped(Exception):
    """
    Raised by a QA plot function when the check does not apply to
    the input (e.g. no single beam in the header), as opposed to an
    error. The QA handler records the check as 'skipped' with the
    exception message as the reason, instead of 'failed'.
    """
    pass


##############################################################
# Output file names
##############################################################

def get_qa_plot_filenames(outfile_root=None):
    """
    Return the (png, table) file names for a QA plot, given the root
    of the output file name, i.e. the full path without extension.
    The table is written in ECSV format.
    """

    if outfile_root is None:
        logger.error("Need an output file root.")
        return (None, None)

    png_file = outfile_root + '.png'
    table_file = outfile_root + '.ecsv'

    return (png_file, table_file)


def check_existing_qa_output(outfile_root=None, overwrite=True):
    """
    Check for existing output of a QA plot, before the plot function
    reads its input. This is the only existence check: save_qa_plot
    always writes.

    Args:
        outfile_root (str): Full path of the output files, without
            extension.
        overwrite (bool, optional): If True, existing output is
            ignored (and later overwritten). Defaults to True, as
            in the QA handler.

    Returns:
        tuple: (png, table) file names, or (None, None) if
        outfile_root is None.

    Raises:
        QACheckSkipped: if both output files exist and overwrite is
            False, so that the QA handler records the check as
            skipped ("output exists") rather than done.
    """

    png_file, table_file = get_qa_plot_filenames(outfile_root=outfile_root)
    if png_file is None:
        return (None, None)

    if os.path.isfile(png_file) and os.path.isfile(table_file) and not overwrite:
        raise QACheckSkipped("output exists: " + png_file + " (use overwrite=True to remake it)")

    return (png_file, table_file)


def check_existing_qa_png_set(outfile_root=None, overwrite=True):
    """
    As check_existing_qa_output, for a check that writes a set of PNGs
    in the sub-directory {outfile_root}/ and one table
    {outfile_root}.ecsv listing them in its png_file column (the
    per-channel panels and the cube_show channel maps). The output
    exists if the table can be read and every PNG it lists is in the
    sub-directory; a table that can't be read counts as missing.

    Raises:
        QACheckSkipped: if the output exists and overwrite is False.
    """

    if outfile_root is None or overwrite:
        return
    table_file = outfile_root + '.ecsv'
    if not os.path.isfile(table_file):
        return
    try:
        old = Table.read(table_file, format='ascii.ecsv')
        exists = all(os.path.isfile(os.path.join(outfile_root, f)) for f in old['png_file'])
    except Exception:
        exists = False
    if exists:
        raise QACheckSkipped("output exists: " + table_file + " (use overwrite=True to remake it)")


##############################################################
# Save plots together with the plotted data
##############################################################

def save_qa_plot(fig=None, outfile_root=None, table=None, dpi=QA_DPI,
                 bbox_inches='tight', transparent=False):
    """
    Save a QA plot to {outfile_root}.png and the plotted data, as an
    astropy Table, to {outfile_root}.ecsv, overwriting existing files
    (check_existing_qa_output is called before the plot is made).
    Closes the figure on every path, also if saving fails.

    Args:
        fig (matplotlib.figure.Figure): The figure to save.
        outfile_root (str): Full path of the output files, without
            extension.
        table (astropy.table.Table or dict): Everything that was
            plotted, one column per quantity. A dict of name -> array
            (all of the same length) is converted to a Table. ECSV
            keeps NaNs, units and the table metadata, and writes
            floats at full precision.
        dpi (int, optional): Resolution of the PNG. Defaults to
            QA_DPI (200, as in the original package).
        bbox_inches (str or None, optional): Passed to savefig.
            Defaults to 'tight'; None keeps the figure size (the
            cube_show plots of the original, issue #26).
        transparent (bool, optional): Passed to savefig. Defaults to
            False; True for the figures the original saves with a
            transparent background (step plots, issue #36).

    Returns:
        bool: True if the files were written, False if an argument
        is missing (logged as an error). Errors while writing are
        raised.
    """

    if fig is None:
        logger.error("Need a figure.")
        return (False)

    import matplotlib.pyplot as plt

    # Close the figure on every path, to free memory when looping
    # over many cubes

    try:

        if table is None or len(table) == 0:
            logger.error("Need the plotted data. Every QA plot must save them.")
            return (False)

        if not isinstance(table, Table):
            table = Table(table)

        png_file, table_file = get_qa_plot_filenames(outfile_root=outfile_root)
        if png_file is None:
            return (False)

        outdir = os.path.dirname(png_file)
        if outdir != '' and not os.path.isdir(outdir):
            os.makedirs(outdir)

        fig.savefig(png_file, dpi=dpi, bbox_inches=bbox_inches, transparent=transparent)
        table.write(table_file, format='ascii.ecsv', overwrite=True)

    finally:
        plt.close(fig)

    logger.info("Wrote QA plot: " + png_file)
    logger.info("Wrote QA plot data: " + table_file)

    return (True)
