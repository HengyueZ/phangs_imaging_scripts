"""utilsQACubeShowPlots

The "cube_show" QA plots of the imaging and postprocessed cubes
(issues #26-#36), made from the statistics of utilsQACubeShow (#25).
So far: the histograms of the data cube (datahisto, datahisto_zoom,
#26), of the residual cube (residshisto, #27), of the noise cube
(noisehisto, #28) and of the channel-averaged noise map
(avnoisehisto, #29).

Ported from the PHANGS-ALMA QA pipeline (phangs_alma_qa_pipeline) by
Daizhong Liu, diagnostics/cube_show_plots.py and
diagnostics/cube_show_qa.py, which port the plotting part of Annie
Hughes' IDL phangs_cube_show.pro.

The figures are those of the original, except for the bugs fixed in
issue #37: the inner quarter includes its last column and row; the
number of bins counts the finite values only; the green curve of
residshisto is the data cube outside the mask ('Signal-free Cube', as
in IDL), and its legend colours match the curves; the y labels of
residshisto, noisehisto and avnoisehisto say 'Fraction of pixels';
the x label of the noise plots is the unit of the noise values (see
utilsQACubeShow). Other differences, decided by the team (QA_PLAN §9):

- The statistics are computed once per cube (CubeShowData) and shared
  by the plots, reading one channel at a time; the histograms are
  exact counts from a second pass over the channels. The percentiles
  that set the x ranges come from the same values as the whole-cube
  median, so they are sampled for very large cubes (see
  utilsQACubeShow.Sampler; exact with max_samples=None).
- The existence check comes before the computation (the original
  computes first), and each figure is a separate QA check, so a
  failure of one doesn't stop the others.
- Each plot also saves the plotted data as an ECSV table, with one row
  per non-empty bin (decided 2026-12-09, issue #26): the number of
  bins and the range are in the metadata, so the full histogram can be
  rebuilt.

This module is pure Python and does not require CASA.

Example:
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs = qacsp.CubeShowData(
        cube_file='ngc1097_12m+7m+tp_co21_pbcorr_trimmed_k.fits',
        noise_file='ngc1097_12m+7m+tp_co21_noise.fits',
        mask_file='ngc1097_12m+7m+tp_co21_strictmask.fits')
    qacsp.plot_cube_show_datahisto(
        infile=cs.cube_file, outfile_root='qa/datahisto',
        stage='postprocess', cube_show=cs)
"""

import logging
import os

import numpy as np

from . import utilsQA
from . import utilsQACubeShow

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Resolution of the cube_show figures in the original (COMMON_DPI in
# diagnostics/cube_show_plots.py), saved without bbox_inches: 10 x 10
# inch figures, 1000 x 1000 pixels

CUBE_SHOW_DPI = 100


##############################################################
# Statistics shared by the cube_show plots
##############################################################

class CubeShowData(object):
    """
    The cube_show statistics of one cube, computed when first needed
    and then shared by all cube_show plots of that cube (the QA
    handler makes one per cube; decided 2026-12-14, QA_PLAN §9).

    stats() returns utilsQACubeShow.compute_cube_show_stats (one pass
    over the channels), histograms() utilsQACubeShow.
    compute_cube_show_histograms (a second pass). A failure is kept
    and raised again, so the next plots don't repeat the computation.

    Args:
        cube_file (str): Data cube.
        noise_file, mask_file, residual_file, pb_file (str, optional):
            The other cubes ('' or a missing file if not available).
        galaxy (str, optional): Galaxy name.
        max_samples (int or None, optional): See utilsQACubeShow.
            compute_cube_show_stats. Defaults to
            utilsQACubeShow.DEFAULT_MAX_SAMPLES.
    """

    def __init__(self, cube_file=None, noise_file='', mask_file='',
                 residual_file='', pb_file='', galaxy='',
                 max_samples=utilsQACubeShow.DEFAULT_MAX_SAMPLES):
        self.cube_file = cube_file
        self.noise_file = noise_file or ''
        self.mask_file = mask_file or ''
        self.residual_file = residual_file or ''
        self.pb_file = pb_file or ''
        self.galaxy = galaxy
        self.max_samples = max_samples
        self._stats = None
        self._hists = None
        self._error = None

    def _open(self):
        return (utilsQACubeShow.load_cube_show_inputs(
            self.cube_file, noise_file=self.noise_file, mask_file=self.mask_file,
            residual_file=self.residual_file, pb_file=self.pb_file))

    def _run(self, need_hists):
        if self._error is not None:
            raise self._error
        try:
            with self._open() as inputs:
                self.has_residual = inputs.has_residual
                if self._stats is None:
                    self._stats = utilsQACubeShow.compute_cube_show_stats(
                        galaxy=self.galaxy, max_samples=self.max_samples, inputs=inputs)
                if need_hists and self._hists is None:
                    self._hists = utilsQACubeShow.compute_cube_show_histograms(
                        inputs, self._stats)
        except Exception as e:
            self._error = e
            raise

    def stats(self):
        """compute_cube_show_stats of the cube (cstr)."""
        if self._stats is None:
            self._run(need_hists=False)
        return (self._stats)

    def histograms(self):
        """compute_cube_show_histograms of the cube."""
        if self._hists is None:
            self._run(need_hists=True)
        return (self._hists)


def _get_cube_show_data(infile=None, cube_show=None, noise_file='', mask_file='',
                        residual_file='', pb_file=''):
    """The shared CubeShowData, or a new one for infile."""
    if cube_show is not None:
        return (cube_show)
    if infile is None or not os.path.isfile(infile):
        return (None)
    return (CubeShowData(cube_file=infile, noise_file=noise_file, mask_file=mask_file,
                         residual_file=residual_file, pb_file=pb_file))


##############################################################
# Histograms (IDL "histograms:" section)
##############################################################

def _histogram_table(hist, columns, meta):
    """
    ECSV table of a histogram: one row per non-empty bin (any of the
    curves), with the left bin edge (the x value drawn), the counts
    and the fractions (the y values drawn) of each curve.
    """
    from astropy.table import Table

    counts = hist['counts']
    keep = np.zeros(hist['nbins'], dtype=bool)
    for name, _ in columns:
        keep |= counts[name] > 0
    table = Table()
    table['bin_lo'] = np.asarray(hist['edges'][:-1], dtype=float)[keep]
    for name, col in columns:
        table['count_' + col] = counts[name][keep]
    with np.errstate(all='ignore'):
        for name, col in columns:
            table['frac_' + col] = counts[name][keep] / float(np.sum(counts[name]))
    table.meta.update(meta)
    table.meta['nbins'] = hist['nbins']
    table.meta['bin_width'] = float(hist['edges'][1] - hist['edges'][0])
    table.meta['n_rows_note'] = ('only non-empty bins; the full histogram has nbins '
                                 'equal bins from hist_min to hist_max (np.histogram)')
    table.meta['hist_min'] = hist['range'][0]
    table.meta['hist_max'] = hist['range'][1]
    # np.histogram computes the edges in the dtype of the values
    # (float32 data, float64 for a noise cube converted to Jy/beam):
    # np.histogram(np.zeros(0, bin_dtype), nbins, (hist_min, hist_max))
    # gives them back exactly
    table.meta['bin_dtype'] = str(hist['edges'].dtype)
    return (table)


def _peak_fraction(counts):
    """max(h) / sum(h) as in the original (NaN for an empty curve)."""
    with np.errstate(all='ignore'):
        return (np.max(counts) / float(np.sum(counts)))


def _draw_histogram(hist, curves, xr, yr, bunit, ylabel, text, text_kw,
                    legend=None):
    """
    The figure of the cube_show histograms (original layout): 10 x 10
    inch, axes at [0.2, 0.2, 0.6, 0.6], dotted zero line, each curve
    as ax.step(left bin edges, fraction, where='mid'), text block, no
    title. curves: list of (name, colour, line width). The figure is
    closed if drawing fails (_save closes it after saving).
    """
    import matplotlib.pyplot as plt

    edges = hist['edges']
    fig = plt.figure(figsize=(10.0, 10.0))
    try:
        ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])
        ax.plot([0, 0], [-100, 100], ls=':', color='black', lw=2)
        with np.errstate(all='ignore'):
            for name, colour, lw in curves:
                counts = hist['counts'][name]
                ax.step(edges[:-1], counts / float(np.sum(counts)), where='mid',
                        color=colour, lw=lw)
        ax.set_xlim(xr)
        ax.set_ylim(yr)
        ax.set_xlabel(bunit, fontsize=18)
        ax.set_ylabel(ylabel, fontsize=18)
        ax.tick_params(labelsize=14)
        ax.text(s='\n'.join(text), transform=ax.transAxes, **text_kw)
        if legend is not None:
            from matplotlib.lines import Line2D
            handles = [Line2D([0], [0], color=colour, lw=2, label=label)
                       for label, colour in legend]
            ax.legend(handles=handles, loc='upper right', fontsize=12, frameon=False)
    except Exception:
        plt.close(fig)
        raise
    return (fig)


def _save(fig, outfile_root, table):
    """save_qa_plot as the original saves (100 dpi, no bbox_inches);
    the figure is closed also if saving fails."""
    import matplotlib.pyplot as plt
    try:
        return (utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=table,
                                     dpi=CUBE_SHOW_DPI, bbox_inches=None))
    finally:
        plt.close(fig)


def _stats_text(title, stats):
    sigfig = utilsQACubeShow.sigfig
    return ([title,
             'Mean: ' + sigfig(stats['mean'], 3),
             'RMS: ' + sigfig(stats['rms'], 3)])


def _common_meta(cs, cstr, stage):
    return ({'stage': stage, 'infile': cs.cube_file, 'bunit': cstr['c1_bunit'],
             'max_samples': cstr['max_samples']})


def plot_cube_show_datahisto(
        infile=None,
        outfile_root=None,
        stage=None,
        overwrite=True,
        zoom=False,
        cube_show=None,
        noise_file='',
        mask_file='',
        residual_file='',
        pb_file='',
):
    """
    Histogram of the data cube, as fractions of pixels: the whole cube
    (black) and the inner quarter of the field (blue), with the mean
    and robust rms of the cube (datahisto.png; datahisto_zoom.png with
    zoom=True). Port of plot_data_histograms (Daizhong Liu,
    diagnostics/cube_show_plots.py; IDL phangs_cube_show.pro
    l. 1575-1720), issue #26.

    As in the original: np.histogram over [min, max] of the cube with
    max(round(N / 1e3), 10) bins; steps drawn at the left bin edges with where='mid'; x range from the 0.5th to the
    99.5th percentile (zoom: 10th to 90th); y range up to 1.2 times
    the highest peak fraction. Fixed (issue #37): N is the number of
    finite values (the original counts the NaN pixels too) and the
    inner quarter includes its last column and row (the original is
    one pixel short).

    Args:
        infile (str): Data cube.
        outfile_root (str): Full path of the output files, without
            extension.
        stage (str): 'imaging' or 'postprocess'.
        overwrite (bool, optional): If False and the outputs exist,
            raise utilsQA.QACheckSkipped. Defaults to True.
        zoom (bool, optional): Make datahisto_zoom. Defaults to False.
        cube_show (CubeShowData, optional): Shared statistics of the
            cube; if None, they are computed from infile and the
            other files given.
        noise_file, mask_file, residual_file, pb_file (str, optional):
            Used only if cube_show is None.

    Returns:
        str: Name of the PNG file, or None if nothing was made.

    Raises:
        utilsQA.QACheckSkipped: outputs exist and overwrite is False,
            or the cube has no finite value.
    """

    if outfile_root is None:
        logger.error("Need an output file root.")
        return (None)
    png_file, _ = utilsQA.check_existing_qa_output(outfile_root=outfile_root,
                                                   overwrite=overwrite)

    cs = _get_cube_show_data(infile=infile, cube_show=cube_show, noise_file=noise_file,
                             mask_file=mask_file, residual_file=residual_file,
                             pb_file=pb_file)
    if cs is None:
        logger.error("Missing input cube " + str(infile))
        return (None)
    cstr = cs.stats()
    hist = cs.histograms()['data']
    if hist is None:
        raise utilsQA.QACheckSkipped("no finite value in the data cube")

    import matplotlib

    hh = hist['counts']['all']
    hhq = hist['counts']['quarter']
    # Python max in the original's order: a NaN fraction (empty
    # quarter) is ignored when it comes second
    yr = [0, 1.2 * max(_peak_fraction(hh), _peak_fraction(hhq))]
    if zoom:
        p_lo, p_hi = 90, 10
    else:
        p_lo, p_hi = 99.5, 0.5
    xr = [cstr['c1_percentiles'][p_lo], cstr['c1_percentiles'][p_hi]]
    text = _stats_text('Data', cstr['c1_stats'])

    meta = _common_meta(cs, cstr, stage)
    meta.update({
        'plot': 'datahisto_zoom' if zoom else 'datahisto',
        'xmin': float(xr[0]), 'xmax': float(xr[1]),
        'xrange_percentiles': [p_lo, p_hi],
        'ymax': float(yr[1]),
        'data_min': hist['range'][0], 'data_max': hist['range'][1],
        'mean': text[1], 'rms': text[2],
        'quarter': 'channels all, y %s, x %s' % _quarter_str(cstr),
        'sampling': cstr['sampling']['c1'],
    })
    table = _histogram_table(hist, [('all', 'all'), ('quarter', 'quarter')], meta)

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        fig = _draw_histogram(
            hist, [('all', 'black', 2), ('quarter', 'blue', 1)], xr, yr,
            cstr['c1_bunit'], 'Fraction of pixels', text,
            dict(x=0.97, y=0.97, ha='right', va='top', fontsize=14))
        ok = _save(fig, outfile_root, table)

    return (png_file if ok else None)


def plot_cube_show_datahisto_zoom(**kwargs):
    """datahisto_zoom.png: plot_cube_show_datahisto with zoom=True (#26)."""
    kwargs['zoom'] = True
    return (plot_cube_show_datahisto(**kwargs))


def _quarter_str(cstr):
    nx, ny, nchan = cstr['c1_dims']
    _, ys, xs = utilsQACubeShow.inner_quarter_slices((nchan, ny, nx))
    return (('%d:%d' % (ys.start, ys.stop), '%d:%d' % (xs.start, xs.stop)))


def plot_cube_show_residshisto(
        infile=None,
        outfile_root=None,
        stage=None,
        overwrite=True,
        cube_show=None,
        noise_file='',
        mask_file='',
        residual_file='',
        pb_file='',
):
    """
    Histogram of the residual cube, as fractions of pixels: the whole
    cube (black), the inner quarter (blue) and the data cube outside
    the mask (green, 'Signal-free Cube'), with the mean and robust rms
    of the residuals (residshisto.png). Port of
    plot_residuals_histogram (Daizhong Liu,
    diagnostics/cube_show_plots.py; IDL phangs_cube_show.pro
    l. 1872-1967), issue #27. Imaging stage only.

    As in the original: bins from the min to the max of the residuals;
    the x range is symmetric, +-max(|p99|, |p1|) of the residuals; the
    x label is the data cube's BUNIT. Fixed (issue #37): the green
    curve is the data cube outside the mask, as in the IDL code (the
    original Python plots the residuals outside the mask; data values
    outside the residual range aren't counted, as in IDL); the legend
    colours match the curves (black 'Residuals', blue 'Residuals Q';
    swapped in IDL and in the original); the y label is 'Fraction of
    pixels' (the original says '% pixels' for fractions); the bins
    count the finite residuals only; the inner quarter includes its
    last column and row.

    Args: see plot_cube_show_datahisto (no zoom).

    Raises:
        utilsQA.QACheckSkipped: outputs exist and overwrite is False,
            no residual cube, or no finite residual.
    """

    if outfile_root is None:
        logger.error("Need an output file root.")
        return (None)
    png_file, _ = utilsQA.check_existing_qa_output(outfile_root=outfile_root,
                                                   overwrite=overwrite)

    cs = _get_cube_show_data(infile=infile, cube_show=cube_show, noise_file=noise_file,
                             mask_file=mask_file, residual_file=residual_file,
                             pb_file=pb_file)
    if cs is None:
        logger.error("Missing input cube " + str(infile))
        return (None)
    if not cs.residual_file or not os.path.isfile(cs.residual_file):
        raise utilsQA.QACheckSkipped("no residual cube " + str(cs.residual_file))
    cstr = cs.stats()
    hist = cs.histograms()['resid']
    if hist is None:
        raise utilsQA.QACheckSkipped("no finite value in the residual cube")

    import matplotlib

    hh = hist['counts']['all']
    hhq = hist['counts']['quarter']
    hhc = hist['counts']['signal_free']
    yr = [0, 1.2 * max(_peak_fraction(hh), _peak_fraction(hhc), _peak_fraction(hhq))]
    p99 = cstr['r1_percentiles'][99]
    p1 = cstr['r1_percentiles'][1]
    xlim = max(abs(p99), abs(p1))
    xr = [-xlim, xlim]
    text = _stats_text('Residuals', cstr['r1_stats'])

    meta = _common_meta(cs, cstr, stage)
    meta.update({
        'plot': 'residshisto',
        'xlim': float(xlim), 'p99': float(p99), 'p1': float(p1),
        'ymax': float(yr[1]),
        'resid_min': hist['range'][0], 'resid_max': hist['range'][1],
        'mean': text[1], 'rms': text[2],
        'quarter': 'channels all, y %s, x %s' % _quarter_str(cstr),
        'residual_file': cs.residual_file,
        'has_mask': bool(cstr['m1_file']), 'mask_file': cstr['m1_file'],
        'signal_free_note': 'data cube outside the mask (IDL Signal-free Cube; '
                            'the original Python used the residuals, fixed in #37)',
        'sampling': cstr['sampling']['r1'],
    })
    table = _histogram_table(hist, [('all', 'all'), ('quarter', 'quarter'),
                                    ('signal_free', 'signal_free')], meta)

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        fig = _draw_histogram(
            hist, [('all', 'black', 2), ('quarter', 'blue', 1),
                   ('signal_free', 'green', 1)], xr, yr,
            cstr['c1_bunit'], 'Fraction of pixels', text,
            dict(x=0.03, y=0.97, ha='left', va='top', fontsize=12),
            legend=[('Residuals', 'black'), ('Residuals Q', 'blue'),
                    ('Signal-free Cube', 'green')])
        ok = _save(fig, outfile_root, table)

    return (png_file if ok else None)


def _plot_noise_histogram(infile, outfile_root, stage, overwrite, cube_show,
                          files, which):
    """noisehisto (which='noise') and avnoisehisto (which='avnoise')."""

    if outfile_root is None:
        logger.error("Need an output file root.")
        return (None)
    png_file, _ = utilsQA.check_existing_qa_output(outfile_root=outfile_root,
                                                   overwrite=overwrite)

    cs = _get_cube_show_data(infile=infile, cube_show=cube_show, **files)
    if cs is None:
        logger.error("Missing input cube " + str(infile))
        return (None)
    if not cs.noise_file or not os.path.isfile(cs.noise_file):
        raise utilsQA.QACheckSkipped("no noise cube " + str(cs.noise_file))
    cstr = cs.stats()
    # The original makes the noise plots only if the noise has a
    # finite value (has_noise)
    if cstr['n1_stats']['ndata'] == 0:
        raise utilsQA.QACheckSkipped("no finite value in the noise cube")
    hist = cs.histograms()[which]
    if hist is None:
        raise utilsQA.QACheckSkipped("no finite value in the channel-averaged noise map")

    import matplotlib

    hh = hist['counts']['all']
    hhq = hist['counts']['quarter']
    yr = [0, 1.2 * max(_peak_fraction(hh), _peak_fraction(hhq))]
    xr = [hist['range'][0], hist['range'][1]]
    if which == 'noise':
        text = _stats_text('Noise', cstr['n1_stats'])
    else:
        text = _stats_text('Noise (spatial)', cstr['avn1_stats'])

    meta = _common_meta(cs, cstr, stage)
    meta.update({
        'plot': which + 'histo',
        which + '_min': hist['range'][0], which + '_max': hist['range'][1],
        'ymax': float(yr[1]),
        'mean': text[1], 'rms': text[2],
        'noise_file': cs.noise_file,
        'noise_bunit': cstr['n1_bunit'],
        'n1_rgd': cstr.get('n1_rgd', 0),
        'notes': list(cstr['notes']),
    })
    if which == 'noise':
        meta['quarter'] = 'channels all, y %s, x %s' % _quarter_str(cstr)
        meta['sampling'] = cstr['sampling']['n1']
    else:
        meta['quarter'] = 'y %s, x %s' % _quarter_str(cstr)
    table = _histogram_table(hist, [('all', 'all'), ('quarter', 'quarter')], meta)

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        fig = _draw_histogram(
            hist, [('all', 'black', 2), ('quarter', 'blue', 1)], xr, yr,
            cstr['n1_bunit'], 'Fraction of pixels', text,
            dict(x=0.97, y=0.97, ha='right', va='top', fontsize=14))
        ok = _save(fig, outfile_root, table)

    return (png_file if ok else None)


def plot_cube_show_noisehisto(
        infile=None,
        outfile_root=None,
        stage=None,
        overwrite=True,
        cube_show=None,
        noise_file='',
        mask_file='',
        residual_file='',
        pb_file='',
):
    """
    Histogram of the noise cube, as fractions of pixels: the whole
    cube (black) and the inner quarter (blue), over the full value
    range, with the mean and robust rms of the noise values
    (noisehisto.png). Port of plot_noise_cube_histogram (Daizhong Liu,
    diagnostics/cube_show_plots.py; IDL phangs_cube_show.pro
    l. 1722-1794), issue #28.

    The noise cube is put on the grid and in the unit of the data cube
    (utilsQACubeShow.load_cube_show_inputs). As in the original:
    max(round(N / 1e4), 10) bins. Fixed (issue #37): N is the number
    of finite noise values (the original counts the NaN pixels); the
    y label is 'Fraction of pixels' (original: '% pixels'); the x
    label is the unit of the noise values, cstr['n1_bunit'] (the
    original uses the data cube's BUNIT also when the conversion
    failed); the inner quarter includes its last column and row.

    Args: see plot_cube_show_datahisto (no zoom).

    Raises:
        utilsQA.QACheckSkipped: outputs exist and overwrite is False,
            no noise cube, or no finite noise value.
    """
    return (_plot_noise_histogram(
        infile, outfile_root, stage, overwrite, cube_show,
        dict(noise_file=noise_file, mask_file=mask_file, residual_file=residual_file,
             pb_file=pb_file), 'noise'))


def plot_cube_show_avnoisehisto(
        infile=None,
        outfile_root=None,
        stage=None,
        overwrite=True,
        cube_show=None,
        noise_file='',
        mask_file='',
        residual_file='',
        pb_file='',
):
    """
    Histogram of the noise map averaged over the channels (nanmean
    over the spectral axis), as fractions of pixels: the whole map
    (black) and the inner quarter (blue), over the full value range,
    with its mean and robust rms (avnoisehisto.png). Port of
    plot_avnoise_histogram (Daizhong Liu,
    diagnostics/cube_show_plots.py; IDL phangs_cube_show.pro
    l. 1797-1868), issue #29.

    As in the original: max(round(N / 1e3), 10) bins. Fixed (issue
    #37): N is the number of finite map pixels (the original counts
    the NaN pixels); the inner quarter includes its last column and
    row; the y label is 'Fraction of pixels' (original: '% pixels');
    the x label is the noise unit, as in noisehisto. The original
    makes it right after noisehisto in the same try block; here it is
    its own check.

    Args: see plot_cube_show_datahisto (no zoom).

    Raises:
        utilsQA.QACheckSkipped: outputs exist and overwrite is False,
            no noise cube, or no finite noise value.
    """
    return (_plot_noise_histogram(
        infile, outfile_root, stage, overwrite, cube_show,
        dict(noise_file=noise_file, mask_file=mask_file, residual_file=residual_file,
             pb_file=pb_file), 'avnoise'))
