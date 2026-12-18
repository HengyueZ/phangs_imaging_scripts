"""utilsQAChannelPanels

Per-channel panel figures of the imaging and postprocessed cubes, and
step plots of their per-channel diagnostic quantities (issues #34-#36):

- plot_channel_panels: for the imaging stage one figure per channel
  of the imaging cube with five panels (image, residual, residual in
  mask, mask, pb; port of plot_imaging_cube_and_mask, #34), for the
  postprocess stage one figure per channel of the postprocessed cube
  with four panels (cube, noise, mask, pb; port of
  plot_postprocess_cubes, #35), and the per-channel diagnostics;
- plot_diagnostic_info_versus_channel (#36): one step plot per group
  of diagnostic quantities (total flux, total residual, rms and noise,
  masked areal fraction, maximum pb correction) against channel.

Ported from the PHANGS-ALMA QA pipeline (phangs_alma_qa_pipeline) by
Daizhong Liu, diagnostics/channel_panels.py, which ports his older
Python QA (python_code_by_daizhong_liu/
phangs_alma_QA_for_cube_imaging_and_mask.py and
phangs_alma_QA_for_cube_postprocess.py); the panels are built as in
the driver diagnostics/cube_show_qa.py.

The figures are those of the original, bugs included (QA_PLAN §3
rule 9; listed in issue #39). Differences, decided by the team
(QA_PLAN §9):

- The planes come from the shared cube_show inputs
  (utilsQACubeShowPlots.CubeShowData), read one channel at a time.
- The per-channel JSON files are replaced by one ECSV table per set
  (decided 2026-12-09): one row per channel, one column per diagnostic
  quantity (masked where the original has no such key), with the
  quantity's figure and label in the column metadata. The PNGs are in
  a sub-directory named after the check.
- Each step plot is its own QA check, so a failure in one doesn't
  stop the others; they reuse the diagnostics of the panel check of
  the same cube, or compute them in a pass over the channels.

This module is pure Python and does not require CASA.
"""

import itertools
import logging
import os
import warnings

import numpy as np

from . import utilsQA
from . import utilsQACubeShow
from . import utilsQACubeShowPlots

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Resolution of the panel figures in the original (COMMON_DPI of
# diagnostics/channel_panels.py) and of the step plots (figure_dpi)

PANEL_DPI = 200
STEP_DPI = 120

# The groups of the step plots, in the order the original makes them
# for a full set of diagnostics (order of first appearance)

DIAGNOSTIC_FIGURES = ['total_flux_per_channel', 'total_residual_per_channel',
                      'rms_noise_per_channel', 'masked_areal_fraction', 'max_pbcorr']

# Check name of the panel set of each stage

PANEL_CHECKS = {'imaging': 'imaging_cube_and_mask', 'postprocess': 'postprocess_cubes'}
PANEL_PREFIX = {'imaging': 'Plot_imaging_cube_and_mask_at_channel_',
                'postprocess': 'Plot_postprocess_cubes_at_channel_'}


##############################################################
# Per-channel diagnostics
##############################################################

def get_imaging_channel_diagnostics(image, residual, mask, pb, noise, velocity=None):
    """
    The diagnostic dictionary of one channel of the imaging cube, as
    plot_imaging_cube_and_mask of the original: name -> {'value',
    'figure', 'label'}, plus '_velocity_kms'. Bugs kept (#39): the
    residual entries are always present (a missing residual is an
    all-NaN plane, so the fluxes are 0 and the rms NaN); the masked
    areal fraction divides by all pixels of the plane.

    Args:
        image, residual, mask, pb, noise (array): 2D planes; residual
            None if there is no residual cube; mask as float (0/1).
        velocity (float, optional): Channel velocity in km/s.

    Returns:
        dict: The diagnostics, in the original's order.
    """
    if residual is None:
        residual = np.full(np.shape(image), np.nan)
    mask_as_bool = mask.astype(bool)
    nans_as_bool = ~mask_as_bool
    residual_in_mask = np.copy(residual)
    residual_in_mask[nans_as_bool] = np.nan

    info = {}
    with np.errstate(all='ignore'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            info['Total image flux'] = {
                'value': float(np.nansum(image)), 'figure': 'total_flux_per_channel',
                'label': 'total flux'}
            info['Total image flux inside mask'] = {
                'value': float(np.nansum(image[mask_as_bool & np.isfinite(image)])),
                'figure': 'total_flux_per_channel', 'label': 'flux inside mask'}
            info['Total image flux outside mask'] = {
                'value': float(np.nansum(image[nans_as_bool & np.isfinite(image)])),
                'figure': 'total_flux_per_channel', 'label': 'flux outside mask'}
            # Always true (residual None was replaced by a NaN plane
            # above), so the residual entries are always written, as in
            # the original (bug kept, #39)
            if residual is not None:
                info['Total residual flux'] = {
                    'value': float(np.nansum(residual)),
                    'figure': 'total_residual_per_channel', 'label': 'total residual'}
                info['Total residual flux inside mask'] = {
                    'value': float(np.nansum(residual[mask_as_bool & np.isfinite(residual)])),
                    'figure': 'total_residual_per_channel', 'label': 'residual inside mask'}
                info['Total residual flux outside mask'] = {
                    'value': float(np.nansum(residual[nans_as_bool & np.isfinite(residual)])),
                    'figure': 'total_residual_per_channel', 'label': 'residual outside mask'}
                info['RMS in residual inside mask'] = {
                    'value': float(np.sqrt(np.nanmean(residual_in_mask ** 2))),
                    'figure': 'rms_noise_per_channel', 'label': 'RMS in residual inside mask'}
                info['RMS in residual'] = {
                    'value': float(np.sqrt(np.nanmean(residual ** 2))),
                    'figure': 'rms_noise_per_channel', 'label': 'RMS in residual'}
            if noise is not None and np.any(np.isfinite(noise)):
                info['Derived noise median'] = {
                    'value': float(np.nanmedian(noise)), 'figure': 'rms_noise_per_channel',
                    'label': 'Derived noise median'}
                info['Derived noise mean'] = {
                    'value': float(np.nanmean(noise)), 'figure': 'rms_noise_per_channel',
                    'label': 'Derived noise mean'}
            info['Masked areal fraction'] = {
                'value': 1.0 * np.count_nonzero(mask.astype(bool)) / float(mask.size),
                'figure': 'masked_areal_fraction', 'label': 'masked areal fraction'}
            if pb is not None and np.any(np.isfinite(pb)) and np.nanmin(pb) > 0:
                info['Max pbcorr'] = {
                    'value': float(1.0 / np.nanmin(pb)), 'figure': 'max_pbcorr',
                    'label': 'maximum pbcorr'}
    if velocity is not None and np.isfinite(velocity):
        info['_velocity_kms'] = float(velocity)
    return (info)


def postprocess_panels(c1p, n1p, m1p, pbp, bunit):
    """The four panels of the postprocessed cube, as the original's
    driver builds them (cube with histogram, noise, mask, pb)."""
    return ([
        {'data': c1p, 'title': r'cube [%s]' % bunit, 'cmap': 'viridis', 'hist': True,
         'role': 'cube'},
        {'data': n1p, 'title': r'noise', 'cmap': 'viridis', 'hist': False, 'role': 'noise'},
        {'data': m1p.astype(float), 'title': r'mask', 'cmap': 'hot', 'hist': False,
         'role': 'mask'},
        {'data': pbp, 'title': r'pb', 'cmap': 'hot', 'hist': False, 'role': 'pb'},
    ])


def get_postprocess_channel_diagnostics(cube_panels, velocity=None):
    """
    The diagnostic dictionary of one channel of the postprocessed cube,
    as plot_postprocess_cubes of the original, from its panel list
    (see postprocess_panels). Bugs kept (#39): an all-False mask
    (no mask file) gives 0 inside the mask and a 0 areal fraction,
    which divides by all pixels of the plane.
    """
    mask = None
    for p in cube_panels:
        if p.get('role') == 'mask':
            mask = p['data']
    mask_as_bool = mask.astype(bool) if mask is not None else None

    info = {}
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for p in cube_panels:
            role = p.get('role')
            data = p['data']
            if role == 'cube':
                info['Total image flux'] = {
                    'value': float(np.nansum(data)),
                    'figure': 'total_flux_per_channel', 'label': 'total flux'}
                if mask_as_bool is not None:
                    info['Total image flux inside mask'] = {
                        'value': float(np.nansum(data[mask_as_bool & np.isfinite(data)])),
                        'figure': 'total_flux_per_channel', 'label': 'flux inside mask'}
                    info['Total image flux outside mask'] = {
                        'value': float(np.nansum(data[(~mask_as_bool) & np.isfinite(data)])),
                        'figure': 'total_flux_per_channel', 'label': 'flux outside mask'}
            elif role == 'noise':
                if np.any(np.isfinite(data)):
                    info['Derived noise median'] = {
                        'value': float(np.nanmedian(data)),
                        'figure': 'rms_noise_per_channel', 'label': 'Derived noise median'}
                    info['Derived noise mean'] = {
                        'value': float(np.nanmean(data)),
                        'figure': 'rms_noise_per_channel', 'label': 'Derived noise mean'}
            elif role == 'mask':
                info['Masked areal fraction'] = {
                    'value': 1.0 * np.count_nonzero(mask_as_bool) / float(mask.size),
                    'figure': 'masked_areal_fraction', 'label': 'masked areal fraction'}
            elif role == 'pb':
                if np.any(np.isfinite(data)) and np.nanmin(data) > 0:
                    info['Max pbcorr'] = {
                        'value': float(1.0 / np.nanmin(data)),
                        'figure': 'max_pbcorr', 'label': 'maximum pbcorr'}
    if velocity is not None and np.isfinite(velocity):
        info['_velocity_kms'] = float(velocity)
    return (info)


def _channel_diagnostics(stage, k, c1p, n1p, m1p, r1p, pbp, cstr):
    velocity = float(cstr['vchans'][k])
    if stage == 'imaging':
        return (get_imaging_channel_diagnostics(c1p, r1p, m1p.astype(float), pbp, n1p,
                                                velocity=velocity))
    return (get_postprocess_channel_diagnostics(
        postprocess_panels(c1p, n1p, m1p, pbp, cstr['c1_bunit']), velocity=velocity))


##############################################################
# Panel figures
##############################################################

def _panel_histogram(ax, data):
    """300-bin histogram of the finite pixel values of one panel."""
    mask = ~np.isnan(data)
    if np.count_nonzero(mask) == 0:
        return (None)
    data_array = data[mask]
    data_min = np.min(data_array)
    data_max = np.max(data_array)
    if data_max <= data_min:
        return (None)
    bin_hists, bin_edges = np.histogram(data_array, bins=300, range=[data_min, data_max])
    ax.bar(bin_edges[0:-1], bin_hists, bin_edges[1:] - bin_edges[0:-1],
           align='edge', color='orangered', edgecolor='black', alpha=0.5)
    return ((float(data_min), float(data_max)))


def _panel_text(ax, text):
    import matplotlib.patheffects as PathEffects
    txt = ax.text(0.50, 0.97, text, ha='center', va='top', transform=ax.transAxes)
    txt.set_path_effects([PathEffects.withStroke(linewidth=2, foreground='w')])


def _cmap(name, bad):
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap(name).copy()
    cmap.set_bad(color=bad)
    return (cmap)


def _draw_panel(fig, grid, col, title, data, cmapname, has_hist, wcs, first, last):
    """
    One panel of the original's layout: image with WCS axes (rows 4-11),
    horizontal colour bar (row 3), histogram (rows 0-2) if has_hist.
    Returns (image or None, colour bar or None, histogram range or None).
    """
    import matplotlib.pyplot as plt

    ax = plt.subplot2grid(grid, (4, col), colspan=2, rowspan=8, projection=wcs)
    cax = plt.subplot2grid(grid, (3, col), colspan=2, rowspan=1)
    cax.tick_params(labelsize='x-small')
    cmap = _cmap(cmapname, 'k')
    im_out = cb_out = None
    if data is not None:
        has_finite = bool(np.any(np.isfinite(data)))
        im = ax.imshow(data, origin='lower', interpolation='nearest', cmap=cmap,
                       aspect='equal')
        if has_finite:
            cb_out = fig.colorbar(im, cax=cax, orientation='horizontal')
            im_out = im
        else:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes,
                    fontsize=10, color='w')
    else:
        ax.imshow(np.full((2, 2), np.nan), origin='lower', cmap=cmap, aspect='equal')
        ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes,
                fontsize=10, color='w')
    if first:
        ax.coords[0].set_major_formatter('hh:mm:ss.s')
        ax.coords[1].set_major_formatter('dd:mm:ss')
        ax.coords[0].set_axislabel('RA')
        ax.coords[1].set_axislabel('Dec')
    else:
        ax.tick_params(axis='y', which='both', labelleft=False, labelright=last)
        ax.coords[0].set_major_formatter('hh:mm:ss.s')
        ax.coords[0].set_axislabel('RA')
        ax.coords[1].set_auto_axislabel(False)
    _panel_text(ax, title)
    hist_range = None
    if has_hist and data is not None:
        hax = plt.subplot2grid(grid, (0, col), colspan=2, rowspan=3)
        hax.tick_params(labelsize='x-small')
        hist_range = _panel_histogram(hax, np.asarray(data, dtype=float))
    return (im_out, cb_out, hist_range)


def _draw_imaging(image, residual, mask, pb, header, pngfile):
    """The 5-panel figure of plot_imaging_cube_and_mask. Returns the
    colour ranges and histogram ranges drawn, by panel."""
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS

    if residual is None:
        residual = np.full(np.shape(image), np.nan)
    residual_in_mask = np.copy(residual)
    residual_in_mask[~mask.astype(bool)] = np.nan

    wcs = WCS(header, naxis=2)
    bunit = str(header.get('BUNIT', '')).strip()
    fig = plt.figure(figsize=(12.5, 4.0))
    try:
        fig.subplots_adjust(left=0.10, right=0.93, bottom=0.10, top=0.97,
                            wspace=0.4, hspace=1.2)
        panels = [
            (0, 'image', r'image [%s]' % bunit, image, 'viridis', True),
            (2, 'residual', r'residual [%s]' % bunit, residual, 'viridis', True),
            (4, 'residual_in_mask', r'residual in mask [%s]' % bunit, residual_in_mask,
             'viridis', True),
            (6, 'mask', r'mask', mask.astype(int), 'hot', False),
            (8, 'pb', r'pb', pb, 'hot', False),
        ]
        images, colorbars, hranges = {}, {}, {}
        for col, key, title, data, cmapname, has_hist in panels:
            im, cb, hr = _draw_panel(fig, (12, 10), col, title, data, cmapname, has_hist, wcs,
                                     first=(col == 0), last=(col == 8))
            if im is not None:
                images[col] = im
                colorbars[col] = cb
                cb.ax.tick_params(labelsize='x-small')
            hranges[key] = hr
        # Panels 2 and 3 take the colour range of panel 1 (bug kept, #39)
        if 0 in images:
            clim = images[0].get_clim()
            for col in (2, 4):
                if col in images:
                    images[col].set_clim(clim)
        if 6 in images:
            images[6].set_clim([0, 1])
            colorbars[6].ax.xaxis.set_ticks([0, 1])
            colorbars[6].ax.xaxis.set_ticklabels(['0', '1'])
        clims = {}
        for col, key, _, _, _, _ in panels:
            clims[key] = images[col].get_clim() if col in images else (np.nan, np.nan)
        fig.savefig(pngfile, transparent=True, dpi=PANEL_DPI)
    finally:
        plt.close(fig)
    return (clims, hranges)


def _draw_postprocess(cube_panels, header, pngfile):
    """The panel figure of plot_postprocess_cubes."""
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS

    wcs = WCS(header, naxis=2)
    n = len(cube_panels)
    fig = plt.figure(figsize=(2.5 + 2.0 * n, 4.0))
    clims, hranges = {}, {}
    try:
        fig.subplots_adjust(left=0.10, right=0.93, bottom=0.10, top=0.97,
                            wspace=0.4, hspace=1.2)
        for i, p in enumerate(cube_panels):
            im, cb, hr = _draw_panel(fig, (12, 2 * n), i * 2, p['title'], p['data'],
                                     p.get('cmap', 'viridis'), p.get('hist', False), wcs,
                                     first=(i == 0), last=(i == n - 1))
            clims[p['role']] = im.get_clim() if im is not None else (np.nan, np.nan)
            hranges[p['role']] = hr
        fig.savefig(pngfile, transparent=True, dpi=PANEL_DPI)
    finally:
        plt.close(fig)
    return (clims, hranges)


def _diagnostics_table(diags, extra_rows=None):
    """
    ECSV table of the per-channel diagnostics: one row per channel,
    one column per quantity in the order of first appearance (masked
    where a channel has no such key), with 'figure' and 'label' in the
    column metadata.
    """
    from astropy.table import MaskedColumn, Table

    names, meta = [], {}
    for info in diags:
        for qname, q in info.items():
            if isinstance(q, dict) and qname not in names:
                names.append(qname)
                meta[qname] = {'figure': q.get('figure'), 'label': q.get('label', qname)}
    table = Table()
    table['chan_index'] = np.arange(len(diags))
    table['velocity_kms'] = [info.get('_velocity_kms', np.nan) for info in diags]
    for qname in names:
        vals = [info[qname]['value'] if qname in info else np.nan for info in diags]
        missing = [qname not in info for info in diags]
        col = MaskedColumn(np.asarray(vals, dtype=float), name=qname, mask=missing)
        col.meta.update(meta[qname])
        table.add_column(col)
    if extra_rows is not None:
        for key, values in extra_rows.items():
            table[key] = values
    return (table)


def diagnostics_from_table(table):
    """The list of per-channel dicts back from _diagnostics_table."""
    diags = []
    qcols = [c for c in table.colnames if 'figure' in table[c].meta]
    for row in table:
        info = {}
        for c in qcols:
            if np.ma.is_masked(row[c]):
                continue
            info[c] = {'value': float(row[c]), 'figure': table[c].meta['figure'],
                       'label': table[c].meta['label']}
        v = row['velocity_kms']
        if np.isfinite(v):
            info['_velocity_kms'] = float(v)
        diags.append(info)
    return (diags)


def _stage_of(stage):
    return ('imaging' if stage == 'imaging' else 'postprocess')


def plot_channel_panels(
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
    One panel figure per channel, with the per-channel diagnostics:
    for the imaging stage Plot_imaging_cube_and_mask_at_channel_<k>
    (image, residual, residual in mask, mask, pb; port of
    plot_imaging_cube_and_mask, #34), else
    Plot_postprocess_cubes_at_channel_<k> (cube, noise, mask, pb; port
    of plot_postprocess_cubes with the panels of the original's driver,
    #35). k is the 0-based channel index. Daizhong Liu,
    diagnostics/channel_panels.py.

    The PNGs are written in the directory outfile_root, the ECSV
    outfile_root.ecsv has one row per channel: the diagnostics (see
    get_imaging_channel_diagnostics, get_postprocess_channel_diagnostics),
    the PNG name, and the colour and histogram ranges drawn. The
    diagnostics are kept in cube_show for the step plots (#36).

    Args: see utilsQACubeShowPlots.plot_cube_show_datahisto (no zoom).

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
    stage = _stage_of(stage)

    if not overwrite and os.path.isfile(table_file):
        try:
            old = Table.read(table_file, format='ascii.ecsv')
            exists = all(os.path.isfile(os.path.join(png_dir, f)) for f in old['png_file'])
        except Exception:
            exists = False
        if exists:
            raise utilsQA.QACheckSkipped(
                "output exists: " + table_file + " (use overwrite=True to remake it)")

    files = dict(noise_file=noise_file, mask_file=mask_file,
                 residual_file=residual_file, pb_file=pb_file)
    cs = utilsQACubeShowPlots._get_cube_show_data(infile=infile, cube_show=cube_show, **files)
    if cs is None:
        logger.error("Missing input cube " + str(infile))
        return (None)
    cstr = cs.stats()

    import matplotlib

    if not os.path.isdir(png_dir):
        os.makedirs(png_dir)

    diags, extra = [], {'png_file': []}
    keys = (['image', 'residual', 'residual_in_mask', 'mask', 'pb'] if stage == 'imaging'
            else ['cube', 'noise', 'mask', 'pb'])
    hkeys = (['image', 'residual', 'residual_in_mask'] if stage == 'imaging' else ['cube'])
    for key in keys:
        extra[key + '_vmin'] = []
        extra[key + '_vmax'] = []
    for key in hkeys:
        extra[key + '_hist_min'] = []
        extra[key + '_hist_max'] = []

    has_r1 = bool(cs.residual_file)
    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        for k, c1p, n1p, m1p, r1p, pbp, header in cs.channel_planes(with_pb=True):
            if not has_r1:
                r1p = None
            info = _channel_diagnostics(stage, k, c1p, n1p, m1p, r1p, pbp, cstr)
            diags.append(info)
            fname = PANEL_PREFIX[stage] + '%d.png' % k
            extra['png_file'].append(fname)
            pngfile = os.path.join(png_dir, fname)
            # An incomplete set (or a missing ECSV) is remade whole, so
            # every row of the ECSV gets the ranges drawn (PR #68 review)
            if stage == 'imaging':
                clims, hranges = _draw_imaging(c1p, r1p, m1p.astype(float), pbp, header,
                                               pngfile)
            else:
                clims, hranges = _draw_postprocess(
                    postprocess_panels(c1p, n1p, m1p, pbp, cstr['c1_bunit']), header,
                    pngfile)
            for key in keys:
                lo, hi = clims.get(key, (np.nan, np.nan))
                extra[key + '_vmin'].append(float(lo))
                extra[key + '_vmax'].append(float(hi))
            for key in hkeys:
                hr = hranges.get(key) or (np.nan, np.nan)
                extra[key + '_hist_min'].append(hr[0])
                extra[key + '_hist_max'].append(hr[1])

    cs.channel_diagnostics = {'stage': stage, 'diagnostics': diags}

    table = _diagnostics_table(diags, extra)
    table.meta.update({'stage': stage, 'infile': cs.cube_file, 'bunit': cstr['c1_bunit'],
                       'plot': PANEL_CHECKS[stage], 'png_dir': png_dir,
                       'noise_file': cs.noise_file, 'mask_file': cs.mask_file,
                       'residual_file': cs.residual_file, 'pb_file': cs.pb_file,
                       'note': 'one row per channel; quantity columns carry figure and '
                               'label (step plots); masked: no such key in the original'})
    table.write(table_file, format='ascii.ecsv', overwrite=True)
    return (table_file)


##############################################################
# Step plots of the diagnostics
##############################################################

def get_channel_diagnostics(cube_show, stage):
    """
    The per-channel diagnostics of the cube: from the panel check of
    the same cube_show if it ran, else computed in a pass over the
    channels (without drawing).
    """
    stage = _stage_of(stage)
    cached = getattr(cube_show, 'channel_diagnostics', None)
    if cached is not None and cached['stage'] == stage:
        return (cached['diagnostics'])
    cstr = cube_show.stats()
    has_r1 = bool(cube_show.residual_file)
    diags = []
    for k, c1p, n1p, m1p, r1p, pbp, _ in cube_show.channel_planes(with_pb=True):
        diags.append(_channel_diagnostics(stage, k, c1p, n1p, m1p,
                                          r1p if has_r1 else None, pbp, cstr))
    cube_show.channel_diagnostics = {'stage': stage, 'diagnostics': diags}
    return (diags)


def plot_diagnostic_info_versus_channel(
        infile=None,
        outfile_root=None,
        stage=None,
        overwrite=True,
        figure_name=None,
        cube_show=None,
        noise_file='',
        mask_file='',
        residual_file='',
        pb_file='',
):
    """
    Step plot of the per-channel diagnostic quantities of one group
    (figure_name, e.g. 'total_flux_per_channel') against the 0-based
    channel index, one line per quantity with the line styles cycling
    '-', '--', '-.', ':' and the legend outside on the right
    (Plot_diagnostic_info_<figure_name>.png). Port of
    plot_diagnostic_info_versus_channel (Daizhong Liu,
    diagnostics/channel_panels.py), issue #36, one check per figure.
    Made if any channel has a quantity of the group, as in the
    original. Bugs kept (#39): the residual figure also without a
    residual cube (zeros); the mask curves are zeros without a mask;
    no unit on the y axis; 0-based channels.

    The ECSV has chan_index and one column per quantity drawn.

    Args:
        figure_name (str): The group (see DIAGNOSTIC_FIGURES).
        Others: see utilsQACubeShowPlots.plot_cube_show_datahisto.

    Returns:
        str: Name of the PNG file, or None if nothing was made.

    Raises:
        utilsQA.QACheckSkipped: outputs exist and overwrite is False,
            or no quantity of this group.
    """

    if outfile_root is None:
        logger.error("Need an output file root.")
        return (None)
    png_file, _ = utilsQA.check_existing_qa_output(outfile_root=outfile_root,
                                                   overwrite=overwrite)
    files = dict(noise_file=noise_file, mask_file=mask_file,
                 residual_file=residual_file, pb_file=pb_file)
    cs = utilsQACubeShowPlots._get_cube_show_data(infile=infile, cube_show=cube_show, **files)
    if cs is None:
        logger.error("Missing input cube " + str(infile))
        return (None)
    diags = get_channel_diagnostics(cs, stage)

    # Quantities in the order of first appearance, as the original
    names, labels, figures = [], [], []
    for info in diags:
        for qname, q in info.items():
            if isinstance(q, dict) and qname not in names:
                names.append(qname)
                labels.append(q.get('label', qname))
                figures.append(q.get('figure', 'misc'))
    if figure_name not in figures:
        raise utilsQA.QACheckSkipped("no diagnostic quantity for " + str(figure_name))

    import matplotlib
    from astropy.table import Table

    channels = list(range(len(diags)))
    output_title = figure_name.replace('_', ' ').capitalize()
    table = Table()
    table['chan_index'] = channels
    styles = []
    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(12.0, 3.6))
        fig.subplots_adjust(left=0.13, right=0.79, bottom=0.12, top=0.98,
                            wspace=0.25, hspace=0.00)
        ax = fig.add_subplot(1, 1, 1)
        ax.set_xlabel('Channel ID')
        ax.set_ylabel(output_title)
        ax.tick_params(labelsize=12)
        cycler = itertools.cycle(['-', '--', '-.', ':'])
        for qname, qlabel, qfig in zip(names, labels, figures):
            if qfig != figure_name:
                continue
            values = []
            for info in diags:
                v = np.nan
                if qname in info and isinstance(info[qname], dict):
                    if info[qname].get('figure') == figure_name:
                        v = info[qname]['value']
                values.append(v)
            ls = next(cycler)
            styles.append(ls)
            ax.step(channels, values, where='mid', label=qlabel, ls=ls, alpha=0.8)
            table[qname] = np.asarray(values, dtype=float)
            table[qname].meta['label'] = qlabel
        ax.legend(loc='lower left', bbox_to_anchor=[1.0, 0.0, 1.0, 1.0])
        table.meta.update({'stage': _stage_of(stage), 'infile': cs.cube_file,
                           'plot': 'Plot_diagnostic_info_' + figure_name,
                           'ylabel': output_title, 'linestyles': styles})
        try:
            ok = utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=table,
                                      dpi=STEP_DPI, bbox_inches=None, transparent=True)
        finally:
            plt.close(fig)
    return (png_file if ok else None)


def _step_check(figure_name):
    def check(**kwargs):
        kwargs['figure_name'] = figure_name
        return (plot_diagnostic_info_versus_channel(**kwargs))
    check.__name__ = 'plot_diagnostic_info_' + figure_name
    check.__doc__ = ('Plot_diagnostic_info_%s.png: plot_diagnostic_info_versus_channel '
                     'with figure_name=%r (#36).' % (figure_name, figure_name))
    return (check)


plot_diagnostic_info_total_flux_per_channel = _step_check('total_flux_per_channel')
plot_diagnostic_info_total_residual_per_channel = _step_check('total_residual_per_channel')
plot_diagnostic_info_rms_noise_per_channel = _step_check('rms_noise_per_channel')
plot_diagnostic_info_masked_areal_fraction = _step_check('masked_areal_fraction')
plot_diagnostic_info_max_pbcorr = _step_check('max_pbcorr')
