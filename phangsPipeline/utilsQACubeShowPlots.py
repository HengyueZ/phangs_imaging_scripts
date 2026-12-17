"""utilsQACubeShowPlots

The "cube_show" QA plots of the imaging and postprocessed cubes
(issues #26-#33), made from the statistics of utilsQACubeShow (#25):
the histograms of the data cube (datahisto, datahisto_zoom, #26), of
the residual cube (residshisto, #27), of the noise cube (noisehisto,
#28) and of the channel-averaged noise map (avnoisehisto, #29); the
density spectra (<k>_stats_per_channel[_zoom][_mask], #30); the rms
and noise per channel (rms_per_channel, #31); the moment-0 map
(c1mom0, c1mom0_sat, #32); and the per-channel maps
(<kind>_chan<NNN>, #33).

Ported from the PHANGS-ALMA QA pipeline (phangs_alma_qa_pipeline) by
Daizhong Liu, diagnostics/cube_show_plots.py and
diagnostics/cube_show_qa.py, which port the plotting part of Annie
Hughes' IDL phangs_cube_show.pro.

The figures are those of the original, bugs included (QA_PLAN §3
rule 9), except for the bugs fixed in issue #37 (the inner quarter
includes its last column and row; the number of bins counts the finite
values only; the green curve of residshisto is the data cube outside
the mask ('Signal-free Cube', as in IDL), and its legend colours match
the curves; the y labels of residshisto, noisehisto and avnoisehisto
say 'Fraction of pixels'; the x label of the noise plots is the unit of
the noise values; see utilsQACubeShow) and in issue #38 (the density
spectra, rms per channel, moment-0 map and channel maps; see their
docstrings). Other differences, decided by the team (QA_PLAN §9):

- The statistics are computed once per cube (CubeShowData) and shared
  by the plots, reading one channel at a time; the histograms are
  exact counts from a second pass over the channels. The percentiles
  that set the x ranges come from the same values as the whole-cube
  median, so they are sampled for very large cubes (see
  utilsQACubeShow.Sampler; exact with max_samples=None).
- The existence check comes before the computation (the original
  computes first), and each figure is a separate QA check, so a
  failure of one doesn't stop the others.
- Each plot also saves the plotted data as an ECSV table. Histograms:
  one row per non-empty bin (decided 2026-12-09, issue #26), with the
  number of bins and the range in the metadata, so the full histogram
  can be rebuilt. Density spectra: one row per channel, with the 2D
  histogram as a vector column. Moment 0: the colour range and the
  map statistics, not the map. Channel maps: one table for the set
  (decided 2026-12-09), one row per PNG, not the pixels; the PNGs are
  in a sub-directory.
- The channel maps take their colour ranges from the same sampled
  values (whole-cube percentiles), and read the channels once more.
- The density spectra are computed in the same second pass as the
  histograms; the moment-0 map from a channel sum kept in the first
  pass.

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
import warnings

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
    over the channels); histograms() and density() the two parts of
    utilsQACubeShow.compute_cube_show_second_pass (a second pass). A
    failure is kept and raised again, so the next plots don't repeat
    the computation. The channel maps read the channels once more,
    with channel_planes().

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
        self._second = None
        self._error = None

    def _open(self):
        return (utilsQACubeShow.load_cube_show_inputs(
            self.cube_file, noise_file=self.noise_file, mask_file=self.mask_file,
            residual_file=self.residual_file, pb_file=self.pb_file))

    def _run(self, need_second):
        if self._error is not None:
            raise self._error
        try:
            with self._open() as inputs:
                self.has_residual = inputs.has_residual
                if self._stats is None:
                    self._stats = utilsQACubeShow.compute_cube_show_stats(
                        galaxy=self.galaxy, max_samples=self.max_samples, inputs=inputs)
                if need_second and self._second is None:
                    self._second = utilsQACubeShow.compute_cube_show_second_pass(
                        inputs, self._stats)
        except Exception as e:
            self._error = e
            raise

    def stats(self):
        """compute_cube_show_stats of the cube (cstr)."""
        if self._stats is None:
            self._run(need_second=False)
        return (self._stats)

    def histograms(self):
        """The histograms of compute_cube_show_second_pass."""
        if self._second is None:
            self._run(need_second=True)
        return (self._second['histograms'])

    def density(self):
        """The density spectra of compute_cube_show_second_pass."""
        if self._second is None:
            self._run(need_second=True)
        return (self._second['density'])

    def channel_planes(self, with_pb=False):
        """
        Generator of (index, c1, n1, m1, r1) planes of every channel,
        on the data-cube grid (CubeShowInputs.get_planes), reading the
        cubes again; with_pb=True adds the pb plane (CubeShowInputs.
        get_pb_plane) and the data-cube header: (index, c1, n1, m1,
        r1, pb, header).
        """
        with self._open() as inputs:
            for i in range(inputs.shape[0]):
                c1p, n1p, m1p, r1p = inputs.get_planes(i)
                if with_pb:
                    yield ((i, c1p, n1p, m1p, r1p, inputs.get_pb_plane(i), inputs.header))
                else:
                    yield ((i, c1p, n1p, m1p, r1p))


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


##############################################################
# IDL colour table and step lines
##############################################################

def loadct20_cmap(grey_under=True):
    """
    The IDL ``loadct, 20`` colour table of phangs_cube_show.pro, as in
    the original (loadct20_cmap, diagnostics/cube_show_plots.py): a
    hue sweep from blue (240 deg) to red (0 deg) with the lightness
    from 0 to 0.5; NaN is grey (IDL: TVLCT, cgColor('gray'), 0). Built
    from a formula, not from IDL's colour table file (not checked
    against IDL's colors1.tbl, #38).

    Args:
        grey_under (bool, optional): As the original, the lowest colour
            and values below the range are grey too, so they can't be
            told from NaN. False (#38): the lowest colour is that of
            the formula and values below the range take it. Defaults
            to True.
    """
    import colorsys
    import matplotlib.colors
    from matplotlib.colors import ListedColormap

    n = 256
    t = np.linspace(0.0, 1.0, n)
    rgb = np.zeros((n, 3))
    for i in range(n):
        hue = (240.0 / 360.0) * (1.0 - t[i])
        light = 0.5 * t[i]
        rgb[i] = colorsys.hls_to_rgb(hue, light, 1.0)
    if grey_under:
        rgb[0] = matplotlib.colors.to_rgb('gray')
    under = matplotlib.colors.to_rgb('gray') if grey_under else tuple(rgb[0])
    cmap = ListedColormap(rgb, name='loadct20')
    # NaN (and, as in the original, values below the range) grey
    # (set_bad, set_under; with_extremes where available, same colours)
    if hasattr(cmap, 'with_extremes'):
        return (cmap.with_extremes(bad='gray', under=under))
    cmap.set_bad(color='gray')
    cmap.set_under(color=under)
    return (cmap)


def _steps(x, y):
    """(x, y) with the non-finite y dropped, for the step lines."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    return (x[ok], y[ok])


def _start_check(infile, outfile_root, overwrite, cube_show, files):
    """Existence check, then the shared CubeShowData (None on error)."""
    if outfile_root is None:
        logger.error("Need an output file root.")
        return (None, None)
    png_file, _ = utilsQA.check_existing_qa_output(outfile_root=outfile_root,
                                                   overwrite=overwrite)
    cs = _get_cube_show_data(infile=infile, cube_show=cube_show, **files)
    if cs is None:
        logger.error("Missing input cube " + str(infile))
    return (png_file, cs)


def _input_meta(cs):
    return ({'noise_file': cs.noise_file, 'mask_file': cs.mask_file,
             'residual_file': cs.residual_file})


##############################################################
# Density spectra (IDL "Antonio" plots)
##############################################################

# Lower end of the log10(Npixels) colour range: 0.3 in the original
# (single-pixel bins grey), 0 since #38

DENSITY_VMIN = 0.0

def plot_cube_show_density(
        infile=None,
        outfile_root=None,
        stage=None,
        overwrite=True,
        variant='c1_stats_per_channel',
        cube_show=None,
        noise_file='',
        mask_file='',
        residual_file='',
        pb_file='',
):
    """
    Density spectrum ("Antonio" plot): the 2D histogram of pixel value
    against channel (log10 of the number of pixels, IDL colour table
    20), with the per-channel median, percentiles P1, P25, P75, P99,
    median +- 3 robust rms (not for the noise) and the peak-density
    line on top. Port of plot_density_spectrum (Daizhong Liu,
    diagnostics/cube_show_plots.py; IDL phangs_cube_show.pro), issue
    #30. One check per variant of plot_all_density_spectra (see
    utilsQACubeShow.DENSITY_VARIANTS): c1_stats_per_channel[_zoom]
    [_mask], r1_stats_per_channel[_mask] (with a residual cube),
    n1_stats_per_channel[_mask] (if the noise cube has a finite value).

    Fixed (#38): channel c (1-based) is drawn on [c - 0.5, c + 0.5],
    image and lines alike, and all channels are shown (the original
    puts the image half a channel off the lines and cuts the last
    channel); the _mask variants are skipped without a mask (the
    original makes them, empty); the colour bar label is above the
    colour bar (it overlapped the velocity label); the peak line is at
    the centre of the densest bin (the original and IDL: left edge);
    the colour range starts at log10(1) = 0, so single-pixel bins are
    coloured (the original's vmin = 0.3 drew them grey like empty
    bins, which stay grey).

    The ECSV has one row per channel drawn (channel 1-based as drawn,
    chan_index 0-based, velocity, the lines, and the 1000 counts of
    the 2D histogram as a vector column).

    Args:
        variant (str): Name of the figure (file name without .png).
        Others: see plot_cube_show_datahisto (no zoom).

    Returns:
        str: Name of the PNG file, or None if nothing was made.

    Raises:
        utilsQA.QACheckSkipped: outputs exist and overwrite is False,
            or the variant doesn't apply (no residual / no noise / no
            mask).
    """

    files = dict(noise_file=noise_file, mask_file=mask_file,
                 residual_file=residual_file, pb_file=pb_file)
    png_file, cs = _start_check(infile, outfile_root, overwrite, cube_show, files)
    if cs is None:
        return (None)

    variants = {v[0]: v[1:] for v in utilsQACubeShow.DENSITY_VARIANTS}
    if variant not in variants:
        logger.error("Unknown density spectrum " + str(variant))
        return (None)
    key, mask, zoom = variants[variant]

    # Before any computation
    if key == 'r1' and not cs.residual_file:
        raise utilsQA.QACheckSkipped("no residual cube")
    if key == 'n1' and not cs.noise_file:
        raise utilsQA.QACheckSkipped("no noise cube")
    if mask and not cs.mask_file:
        raise utilsQA.QACheckSkipped("no mask cube")
    cstr = cs.stats()
    if mask and not cstr['m1_file']:
        raise utilsQA.QACheckSkipped("no mask cube")
    if key == 'n1' and not utilsQACubeShow.has_noise(cstr):
        raise utilsQA.QACheckSkipped("no finite value in the noise cube")
    d = cs.density().get(variant)
    if d is None:
        raise utilsQA.QACheckSkipped("density spectrum not computed for " + variant)
    if 'error' in d:
        raise d['error']
    # No finite value (all-NaN cube or residual): the value range is NaN
    # and there is nothing to draw (PR #68 review), as for the histograms
    if not np.all(np.isfinite(d['yrange'])):
        raise utilsQA.QACheckSkipped(
            "no finite value in the %s cube" % {'c1': 'data', 'r1': 'residual',
                                                'n1': 'noise'}[key])

    import matplotlib
    from astropy.table import Table

    x0, x1, yr = d['x0'], d['x1'], d['yrange']
    density = d['density']
    ylocations = d['ylocations']
    nchans = int(cstr['c1_dims'][2])
    bunit = cstr['c1_bunit']
    rms0 = cstr['rms0']
    vchans = cstr['vchans']
    sfx = '_m' if mask else ''

    med = cstr[key + '_chanmed' + sfx]
    rms = cstr.get(key + '_chanrms' + sfx) if key != 'n1' else None
    p1 = cstr[key + '_chanp1' + sfx]
    p25 = cstr[key + '_chanp25' + sfx]
    p75 = cstr[key + '_chanp75' + sfx]
    p99 = cstr[key + '_chanp99' + sfx]
    with_rms = key != 'n1'
    if key == 'c1':
        legend_title = cstr['galaxy'] + (' in mask' if mask else '')
    elif key == 'r1':
        legend_title = cstr['galaxy'] + ' residuals' + (', in mask' if mask else '')
    else:
        legend_title = cstr['galaxy'] + ' noise' + (', in mask' if mask else '')

    # Peak line at the bin centres (#38)
    ycentres = np.asarray(ylocations, dtype=float) + 0.5 * (yr[1] - yr[0]) / float(
        utilsQACubeShow.DENSITY_NBINS)
    pkval = utilsQACubeShow.density_peak_line(density, ycentres)
    with np.errstate(divide='ignore'):
        logden = np.log10(density, where=density > 0,
                          out=np.full_like(density, np.nan))
    max_density = float(np.nanmax(density))
    if not np.isfinite(max_density) or max_density <= 0:
        max_density = 1.0
    max_density = float(np.ceil(max_density / 1e2) * 1e2)
    vmax = np.log10(max_density)

    # Table: one row per channel drawn
    sel = slice(x0, x1 + 1)
    table = Table()
    table['channel'] = np.arange(x0, x1 + 1) + 1
    table['chan_index'] = np.arange(x0, x1 + 1)
    table['velocity_kms'] = np.asarray(vchans, dtype=float)[sel]
    table['median'] = np.asarray(med, dtype=float)[sel]
    if with_rms and rms is not None:
        table['rms'] = np.asarray(rms, dtype=float)[sel]
    table['p1'] = np.asarray(p1, dtype=float)[sel]
    table['p25'] = np.asarray(p25, dtype=float)[sel]
    table['p75'] = np.asarray(p75, dtype=float)[sel]
    table['p99'] = np.asarray(p99, dtype=float)[sel]
    table['peak_density'] = pkval
    table['density'] = density.astype(np.int64)
    table.meta.update(_common_meta(cs, cstr, stage))
    table.meta.update(_input_meta(cs))
    table.meta.update({
        'plot': variant, 'cube_key': key, 'mask': bool(mask), 'zoom': bool(zoom),
        'x0': int(x0), 'x1': int(x1), 'y0': float(yr[0]), 'y1': float(yr[1]),
        'nbins_y': utilsQACubeShow.DENSITY_NBINS, 'vmin': DENSITY_VMIN, 'vmax': float(vmax),
        'rms0': float(rms0),
        'note': 'density: counts per value bin, bins of equal width from y0 to y1; '
                'peak_density is the centre of the densest bin; channel c is drawn '
                'on [c - 0.5, c + 0.5]',
    })

    # Empty bins NaN (grey), single-pixel bins the lowest colour (#38)
    cmap = loadct20_cmap(grey_under=False)
    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        fig = plt.figure(figsize=(15.0, 10.0))
        ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])
        # Channel c (1-based) on [c - 0.5, c + 0.5], as the lines (#38)
        img = ax.imshow(logden.T, origin='lower', cmap=cmap, aspect='auto',
                        interpolation='nearest', vmin=DENSITY_VMIN, vmax=vmax,
                        extent=(x0 + 0.5, x1 + 1.5, yr[0], yr[1]))

        chans = np.arange(nchans) + 1.0
        chans_sel = chans[x0:x1 + 1]

        def _line(yarr, color, lw=2):
            xx, yy = _steps(chans_sel, yarr)
            ax.step(xx, yy, where='mid', color=color, lw=lw)

        zero = np.zeros_like(chans_sel)
        ax.step(chans_sel, zero, where='mid', ls=':', color='black', lw=2)
        _line(med[x0:x1 + 1], 'black')
        _line(p1[x0:x1 + 1], 'white')
        _line(p25[x0:x1 + 1], 'white')
        _line(p99[x0:x1 + 1], 'white')
        _line(p75[x0:x1 + 1], 'white')
        if with_rms and rms is not None:
            _line(np.asarray(med[x0:x1 + 1]) + 3 * np.asarray(rms[x0:x1 + 1]), 'blue')
            _line(np.asarray(med[x0:x1 + 1]) - 3 * np.asarray(rms[x0:x1 + 1]), 'blue')
        _line(pkval, 'purple')

        ax.set_xlim([x0 + 0.5, x1 + 1.5])
        ax.set_ylim(yr)
        ax.set_xlabel('Channel number', fontsize=15)
        ax.set_ylabel(bunit, fontsize=15)
        ax.tick_params(labelsize=12)

        # Secondary axes: velocity on top, value/RMS0 on the right
        v0, v1 = float(vchans[x0]), float(vchans[x1])
        try:
            # The functions only run in savefig, outside this try (review
            # of #76): no division by zero or NaN velocities
            secx = None
            if x1 > x0 and np.isfinite(v0) and np.isfinite(v1) and v1 != v0:
                secx = ax.secondary_xaxis(
                    'top',
                    functions=(lambda c: v0 + (c - (x0 + 1)) * (v1 - v0) / (x1 - x0),
                               lambda v: (x0 + 1) + (v - v0) * (x1 - x0) / (v1 - v0)))
            elif x1 <= x0:
                secx = ax.secondary_xaxis('top')
            if secx is not None:
                secx.set_xlabel('Velocity [km/s]', fontsize=15)
                secx.tick_params(labelsize=12)
        except Exception:
            pass
        if np.isfinite(rms0) and rms0 != 0:
            try:
                secy = ax.secondary_yaxis(
                    'right', functions=(lambda v: v / rms0, lambda s: s * rms0))
                secy.set_ylabel('Value/RMS0', fontsize=15)
                secy.tick_params(labelsize=12)
            except Exception:
                pass

        # Ticks and label above the colour bar (IDL /top), clear of the
        # velocity axis label (#38)
        cbax = fig.add_axes([0.2, 0.88, 0.6, 0.03])
        cb = fig.colorbar(img, cax=cbax, orientation='horizontal')
        cbax.xaxis.set_ticks_position('top')
        cbax.xaxis.set_label_position('top')
        cb.set_label('log(Npixels)', fontsize=11)
        cb.ax.tick_params(labelsize=10)

        handles = [Line2D([0], [0], color='black', lw=2, label=legend_title),
                   Line2D([0], [0], color='black', lw=2, label='Median'),
                   Line2D([0], [0], color='white', lw=2, label='P1,25,75,99'),
                   Line2D([0], [0], color='blue', lw=2, label='Median+/-3sigma'),
                   Line2D([0], [0], color='purple', lw=2, label='Peak Density')]
        if key == 'n1':
            handles = [h for h in handles if h.get_label() != 'Median+/-3sigma']
        ax.legend(handles=handles, loc='upper left', fontsize=10,
                  facecolor='lightgray', edgecolor='black', framealpha=1.0)

        ok = _save(fig, outfile_root, table)

    return (png_file if ok else None)


def _density_check(variant):
    def check(**kwargs):
        kwargs['variant'] = variant
        return (plot_cube_show_density(**kwargs))
    check.__name__ = 'plot_cube_show_' + variant
    check.__doc__ = variant + '.png: plot_cube_show_density with variant=%r (#30).' % variant
    return (check)


plot_cube_show_c1_stats_per_channel = _density_check('c1_stats_per_channel')
plot_cube_show_c1_stats_per_channel_zoom = _density_check('c1_stats_per_channel_zoom')
plot_cube_show_c1_stats_per_channel_mask = _density_check('c1_stats_per_channel_mask')
plot_cube_show_c1_stats_per_channel_zoom_mask = _density_check('c1_stats_per_channel_zoom_mask')
plot_cube_show_r1_stats_per_channel = _density_check('r1_stats_per_channel')
plot_cube_show_r1_stats_per_channel_mask = _density_check('r1_stats_per_channel_mask')
plot_cube_show_n1_stats_per_channel = _density_check('n1_stats_per_channel')
plot_cube_show_n1_stats_per_channel_mask = _density_check('n1_stats_per_channel_mask')


##############################################################
# RMS per channel
##############################################################

def rms_per_channel_yrange(curves):
    """
    y range of rms_per_channel (#38): from min(0, lowest value) to 1.1
    times the highest value of the curves, with 5 % of the range below,
    so the zero line shows. [0, 1] if no curve has a finite value.
    """
    vals = np.concatenate([np.asarray(c, dtype=float).ravel() for c in curves])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return ((0.0, 1.0))
    lo = min(0.0, float(np.min(vals)))
    hi = 1.1 * float(np.max(vals))
    if hi <= lo:
        hi = lo + 1.0
    return ((lo - 0.05 * (hi - lo), hi))


def plot_cube_show_rms_per_channel(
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
    Noise per channel: the robust rms of the data channel (red) and
    the median of the noise cube (blue), for all pixels (thick) and
    outside the mask (thin), against the 1-based channel number, with
    the velocity on top (rms_per_channel.png). Port of
    plot_rms_per_channel (Daizhong Liu, diagnostics/cube_show_plots.py;
    IDL phangs_cube_show.pro l. 968-1014), issue #31. Made only if the
    noise cube has a finite value, as in the original driver.

    Fixed (#38): the y range is from min(0, lowest curve) to 1.1 times
    the highest curve, with a margin, so all curves and the zero line
    are shown (the original: [0.6 min, 1.3 max] of the noise cube, so
    the cube rms could be cut off and the zero line never shown); the
    x range is [0.5, nchan + 0.5] (the original cut the last half
    channel); the thin curves are labelled "outside mask" (the
    original: "no signal") and are not drawn without a mask (they are
    then the thick curves).

    Args: see plot_cube_show_datahisto (no zoom).

    Returns:
        str: Name of the PNG file, or None if nothing was made.

    Raises:
        utilsQA.QACheckSkipped: outputs exist and overwrite is False,
            or no finite noise value.
    """

    files = dict(noise_file=noise_file, mask_file=mask_file,
                 residual_file=residual_file, pb_file=pb_file)
    png_file, cs = _start_check(infile, outfile_root, overwrite, cube_show, files)
    if cs is None:
        return (None)
    if not cs.noise_file:
        raise utilsQA.QACheckSkipped("no noise cube")
    cstr = cs.stats()
    if not utilsQACubeShow.has_noise(cstr):
        raise utilsQA.QACheckSkipped("no finite value in the noise cube")

    import matplotlib
    from astropy.table import Table

    has_mask = bool(cstr['m1_file'])
    nchans = int(cstr['c1_dims'][2])
    chans = np.arange(nchans) + 1.0
    vchans = cstr['vchans']
    curves = (('c1_chanrms', 'red', 2.5), ('n1_chanmed', 'blue', 2.5),
              ('c1_chanrms_nom', 'red', 1), ('n1_chanmed_nom', 'blue', 1))
    drawn = [c for c in curves if has_mask or not c[0].endswith('_nom')]
    ymin, ymax = rms_per_channel_yrange([cstr[c[0]] for c in drawn])
    yr = [ymin, ymax]

    table = Table()
    table['channel'] = np.arange(nchans) + 1
    table['chan_index'] = np.arange(nchans)
    table['velocity_kms'] = np.asarray(vchans, dtype=float)
    for name, _, _ in curves:
        table[name] = np.asarray(cstr[name], dtype=float)
    table.meta.update(_common_meta(cs, cstr, stage))
    table.meta.update(_input_meta(cs))
    table.meta.update({'plot': 'rms_per_channel', 'ymin': float(ymin), 'ymax': float(ymax),
                       'ylabel': 'RMS in Channel ' + cstr['c1_bunit'],
                       'has_mask': has_mask, 'curves_drawn': [c[0] for c in drawn]})

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        fig = plt.figure(figsize=(15.0, 6.7))
        ax = fig.add_axes([0.1, 0.15, 0.78, 0.75])
        ax.plot(chans, np.zeros_like(chans), ls=':', color='black', lw=2)
        for name, color, lw in drawn:
            xx, yy = _steps(chans, cstr[name])
            ax.step(xx, yy, where='mid', color=color, lw=lw)
        ax.set_xlim([0.5, nchans + 0.5])
        ax.set_ylim(yr)
        ax.set_xlabel('Channel number', fontsize=15)
        ax.set_ylabel('RMS in Channel ' + cstr['c1_bunit'], fontsize=15)
        ax.tick_params(labelsize=12)
        v0, v1 = float(vchans[0]), float(vchans[-1])
        # As _velocity_axis (utilsQAChannelPanels): the functions only run
        # in savefig, outside the try (review of #76)
        if nchans > 1 and np.isfinite(v0) and np.isfinite(v1) and v1 != v0:
            try:
                secx = ax.secondary_xaxis(
                    'top',
                    functions=(lambda c: v0 + (c - 1) * (v1 - v0) / (nchans - 1),
                               lambda v: 1 + (v - v0) * (nchans - 1) / (v1 - v0)))
                secx.set_xlabel('Velocity [km/s]', fontsize=15)
                secx.tick_params(labelsize=12)
            except Exception:
                pass
        handles = [Line2D([0], [0], color='black', lw=2,
                          label=cstr['galaxy'] + ('' if has_mask else ' (no mask)')),
                   Line2D([0], [0], color='red', lw=2.5, label='Cube RMS')]
        if has_mask:
            handles.append(Line2D([0], [0], color='red', lw=1,
                                  label='Cube RMS (outside mask)'))
        handles.append(Line2D([0], [0], color='blue', lw=2.5, label='Noise'))
        if has_mask:
            handles.append(Line2D([0], [0], color='blue', lw=1,
                                  label='Noise (outside mask)'))
        ax.legend(handles=handles, loc='upper left', fontsize=10,
                  facecolor='lightgray', edgecolor='black', framealpha=1.0)
        ok = _save(fig, outfile_root, table)

    return (png_file if ok else None)


##############################################################
# Moment-0 maps
##############################################################

def plot_cube_show_c1mom0(
        infile=None,
        outfile_root=None,
        stage=None,
        overwrite=True,
        saturated=False,
        cube_show=None,
        noise_file='',
        mask_file='',
        residual_file='',
        pb_file='',
):
    """
    Moment-0 map of the whole data cube (sum of all channels times the
    channel width, no mask) in the IDL colour table 20, pixel axes,
    colour range from the minimum to the 95th percentile (c1mom0.png;
    to the 70th percentile with saturated=True, c1mom0_sat.png). Port
    of plot_moment0 (Daizhong Liu, diagnostics/cube_show_plots.py;
    IDL phangs_cube_show.pro l. 415-462), issue #32.

    Fixed (#38): pixels with no finite value in any channel are NaN
    (grey) and stay out of the colour range (the original: 0 from
    np.nansum, which enter the percentile, so the map of a padded cube
    is saturated); without a channel width the map is the plain sum
    and the label says "<bunit> x channel" (the original: km/s).

    The ECSV has one row: the percentile, the colour range and the
    statistics of the map (the map itself is not stored).

    Args:
        saturated (bool, optional): Make c1mom0_sat. Defaults to False.
        Others: see plot_cube_show_datahisto (no zoom).

    Returns:
        str: Name of the PNG file, or None if nothing was made.

    Raises:
        utilsQA.QACheckSkipped: outputs exist and overwrite is False.
    """

    files = dict(noise_file=noise_file, mask_file=mask_file,
                 residual_file=residual_file, pb_file=pb_file)
    png_file, cs = _start_check(infile, outfile_root, overwrite, cube_show, files)
    if cs is None:
        return (None)
    cstr = cs.stats()

    import matplotlib
    from astropy.table import Table

    chanw = cstr['c1_chanw']
    with np.errstate(all='ignore'):
        mom0 = cstr['c1_chansum_map'] * (chanw if np.isfinite(chanw) else 1.0)
    # NaN outside the field of view (#38)
    mom0 = np.where(cstr['c1_anyfinite_map'], mom0, np.nan).astype(mom0.dtype)
    perc = 30 if saturated else 5
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        immin = float(np.nanmin(mom0)) if np.any(np.isfinite(mom0)) else np.nan
        immax = utilsQACubeShow.idl_percentile(mom0, perc)
    if np.isfinite(chanw):
        tit = '%s.%s' % (cstr['c1_bunit'], cstr['c1_vunit'])
    else:
        tit = '%s x channel' % cstr['c1_bunit']

    finite = np.isfinite(mom0)
    table = Table()
    table['perc'] = [perc]
    table['vmin'] = [immin]
    table['vmax'] = [immax]
    table['npix'] = [int(mom0.size)]
    table['n_finite'] = [int(np.count_nonzero(finite))]
    table['n_zero'] = [int(np.count_nonzero(mom0 == 0))]
    table['min'] = [float(np.min(mom0[finite])) if finite.any() else np.nan]
    table['max'] = [float(np.max(mom0[finite])) if finite.any() else np.nan]
    table['sum'] = [float(np.sum(mom0[finite], dtype=np.float64))]
    table.meta.update(_common_meta(cs, cstr, stage))
    table.meta.update({'plot': 'c1mom0_sat' if saturated else 'c1mom0',
                       'chanw_kms': float(chanw), 'colorbar_label': tit,
                       'nx': int(mom0.shape[1]), 'ny': int(mom0.shape[0]),
                       'map_dtype': str(mom0.dtype),
                       'note': 'map NaN where no channel is finite; vmax = '
                               'idl_percentile(map, perc): perc percent of the finite '
                               'pixels above'})

    cmap = loadct20_cmap()
    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(10.0, 10.0))
        ax = fig.add_axes([0.07, 0.07, 0.8, 0.8])
        img = ax.imshow(mom0, origin='lower', cmap=cmap, interpolation='nearest',
                        vmin=immin, vmax=immax)
        ax.set_xlabel('x [pix]', fontsize=12)
        ax.set_ylabel('y [pix]', fontsize=12)
        cbax = fig.add_axes([0.88, 0.07, 0.03, 0.8])
        cb = fig.colorbar(img, cax=cbax)
        cb.set_label(tit, fontsize=12)
        ok = _save(fig, outfile_root, table)

    return (png_file if ok else None)


def plot_cube_show_c1mom0_sat(**kwargs):
    """c1mom0_sat.png: plot_cube_show_c1mom0 with saturated=True (#32)."""
    kwargs['saturated'] = True
    return (plot_cube_show_c1mom0(**kwargs))


##############################################################
# Per-channel maps
##############################################################

def fov_box(anyfinite, margin=0.05):
    """
    (y0, y1, x0, x1), the slice bounds of the pixels True in anyfinite
    (the field of view) with a margin of a fraction of the box size on
    each side, clipped to the plane; the whole plane if none is True.
    """
    ny, nx = anyfinite.shape
    rows = np.flatnonzero(anyfinite.any(axis=1))
    cols = np.flatnonzero(anyfinite.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return ((0, ny, 0, nx))
    my = int(np.ceil(margin * (rows[-1] - rows[0] + 1)))
    mx = int(np.ceil(margin * (cols[-1] - cols[0] + 1)))
    return ((max(0, rows[0] - my), min(ny, rows[-1] + 1 + my),
             max(0, cols[0] - mx), min(nx, cols[-1] + 1 + mx)))


CHAN_DPI = 80


def plot_cube_show_channel_maps(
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
    One map per channel of the data (c1), |data/noise| (s1), residual
    (r1), |data/residual| (t1) and noise (n1), in the IDL colour table
    20 with the mask as a contour (white on c1, black on r1 and t1),
    pixel axes, title 'channel <k+1>' and the velocity. Port of plot_channel_maps
    (Daizhong Liu, diagnostics/cube_show_plots.py; IDL
    phangs_cube_show.pro l. 1328-1573), issue #33. Not the 16-panel
    channel_maps of #10.

    The PNGs <kind>_chan<NNN>.png (NNN 1-based) are written in the
    directory outfile_root; the ECSV outfile_root.ecsv has one row per
    PNG (kind, channel, colour range, statistics of the plotted plane,
    mask pixels, contour drawn), not the pixels. As the original: c1
    always; r1 and t1 with a residual cube; s1 and n1 if the noise
    cube has a finite value; one colour range per cube, from the 15th
    to the 99.5th percentile of the whole cube (sampled for large
    cubes, see utilsQACubeShow.Sampler), [0, 10] for s1, [-0.5, 5] for
    t1; s1 and t1 NaN outside the mask.

    Fixed (#38): values below the range take the lowest colour, only
    NaN is grey (the original draws both grey, 15 % of the pixels);
    without a mask s1 and t1 are not blanked (the original: all NaN);
    r1 has a symmetric range, +-max(|1st|, |99th| percentile) (the
    original: 15th to 99.5th, the negative half grey); the maps are
    cut to the field of view (pixels finite in any channel, with a
    5 % margin; the axes keep the pixel numbers of the full plane);
    the y label is no longer cut off. The ECSV statistics are of the
    full plane.

    The channels are read again (a third pass), after the statistics.

    Args: see plot_cube_show_datahisto (no zoom).

    Returns:
        str: Name of the ECSV file, or None if nothing was made.

    Raises:
        utilsQA.QACheckSkipped: overwrite is False and the ECSV and all
            the PNGs it lists exist. Otherwise every channel is drawn
            again, also the PNGs that exist.
    """

    from astropy.table import Table

    if outfile_root is None:
        logger.error("Need an output file root.")
        return (None)
    table_file = outfile_root + '.ecsv'
    png_dir = outfile_root

    utilsQA.check_existing_qa_png_set(outfile_root=outfile_root, overwrite=overwrite)

    files = dict(noise_file=noise_file, mask_file=mask_file,
                 residual_file=residual_file, pb_file=pb_file)
    cs = _get_cube_show_data(infile=infile, cube_show=cube_show, **files)
    if cs is None:
        logger.error("Missing input cube " + str(infile))
        return (None)
    cstr = cs.stats()

    import matplotlib

    do_noise = utilsQACubeShow.has_noise(cstr)
    # Whether the residual actually loaded, not just whether a path
    # was given (review of #76)
    do_r1 = 'r1_stats' in cstr
    has_mask = bool(cstr['m1_file'])
    immin_c1 = cstr['c1_percentiles'][85]
    immax_c1 = cstr['c1_percentiles'][0.5]
    immin_n1 = immax_n1 = np.nan
    if do_noise:
        immin_n1 = cstr['n1_percentiles'][85]
        immax_n1 = cstr['n1_percentiles'][0.5]
    if do_r1:
        # Symmetric (#38)
        lim_r1 = max(abs(cstr['r1_percentiles'][99]), abs(cstr['r1_percentiles'][1]))
        immin_r1, immax_r1 = -lim_r1, lim_r1
    fov = fov_box(cstr['c1_anyfinite_map'])

    if not os.path.isdir(png_dir):
        os.makedirs(png_dir)

    cmap = loadct20_cmap(grey_under=False)
    vchans = np.asarray(cstr['vchans'], dtype=float)
    yy0, yy1, xx0, xx1 = fov
    rows = []

    def _one_channel(plane, k, tag, vmin, vmax, contour_color, m1p):
        import matplotlib.pyplot as plt
        fname = '%s_chan%03d.png' % (tag, k + 1)
        pngfile = os.path.join(png_dir, fname)
        contour = bool(contour_color is not None and m1p.any())
        fin = np.isfinite(plane)
        with np.errstate(all='ignore'):
            rows.append((tag, k + 1, k, fname, float(vmin), float(vmax),
                         int(np.count_nonzero(fin)),
                         float(np.min(plane[fin])) if fin.any() else np.nan,
                         float(np.max(plane[fin])) if fin.any() else np.nan,
                         float(np.mean(plane[fin], dtype=np.float64)) if fin.any() else np.nan,
                         int(np.count_nonzero(m1p)), contour))
        # An incomplete set is remade whole, as the panels (PR #68 review)
        fig = plt.figure(figsize=(6.7, 6.7))
        try:
            # Cut to the field of view, pixel numbers of the full plane;
            # y label inside the figure (#38)
            ax = fig.add_axes([0.1, 0.07, 0.77, 0.8])
            img = ax.imshow(plane[yy0:yy1, xx0:xx1], origin='lower', cmap=cmap,
                            interpolation='nearest', vmin=vmin, vmax=vmax,
                            extent=(xx0 - 0.5, xx1 - 0.5, yy0 - 0.5, yy1 - 0.5))
            if contour:
                ax.contour(np.arange(xx0, xx1), np.arange(yy0, yy1),
                           m1p[yy0:yy1, xx0:xx1].astype(float), levels=[0.5],
                           colors=contour_color, linewidths=2)
            title = 'channel %d' % (k + 1)
            if np.isfinite(vchans[k]):
                title += ', %.1f km/s' % vchans[k]
            ax.set_title(title, fontsize=13)
            ax.set_xlabel('x [pix]', fontsize=10)
            ax.set_ylabel('y [pix]', fontsize=10)
            cbax = fig.add_axes([0.885, 0.07, 0.025, 0.8])
            cb = fig.colorbar(img, cax=cbax)
            cb.ax.tick_params(labelsize=8)
            fig.savefig(pngfile, dpi=CHAN_DPI)
        finally:
            plt.close(fig)

    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        for k, c1p, n1p, m1p, r1p in cs.channel_planes():
            c1fin = np.isfinite(c1p)
            _one_channel(c1p, k, 'c1', immin_c1, immax_c1, 'white', m1p)
            if do_noise:
                with np.errstate(divide='ignore', invalid='ignore'):
                    s1p = np.abs(c1p / n1p)
                s1p[~c1fin] = np.nan
                if has_mask:
                    s1p[~m1p] = np.nan
                _one_channel(s1p, k, 's1', 0.0, 10.0, None, m1p)
            if do_r1:
                _one_channel(r1p, k, 'r1', immin_r1, immax_r1, 'black', m1p)
                with np.errstate(divide='ignore', invalid='ignore'):
                    t1p = np.abs(c1p / r1p)
                t1p[~c1fin] = np.nan
                if has_mask:
                    t1p[~m1p] = np.nan
                _one_channel(t1p, k, 't1', -0.5, 5.0, 'black', m1p)
            if do_noise:
                _one_channel(n1p, k, 'n1', immin_n1, immax_n1, None, m1p)

    table = Table(rows=rows, names=['kind', 'channel', 'chan_index', 'png_file', 'vmin',
                                    'vmax', 'n_finite', 'min', 'max', 'mean', 'n_mask',
                                    'contour'])
    table.meta.update(_common_meta(cs, cstr, stage))
    table.meta.update(_input_meta(cs))
    table.meta.update({'plot': 'cube_show_channel_maps', 'png_dir': png_dir,
                       'has_noise': do_noise, 'has_residual': do_r1,
                       'has_mask': has_mask, 'fov_box_y0y1x0x1': [int(v) for v in fov],
                       'sampling_c1': cstr['sampling']['c1'],
                       'note': 'one row per PNG; vmin, vmax: colour range; min, max, '
                               'mean, n_finite: of the plotted plane'})
    table.write(table_file, format='ascii.ecsv', overwrite=True)
    return (table_file)
