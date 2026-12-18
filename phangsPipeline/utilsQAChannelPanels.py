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

The figures are those of the original, except for the bugs fixed in
issue #39 (QA_PLAN §10; see the docstrings): no residual or mask
entries without a residual or mask cube, the masked areal fraction of
the field of view, Max pbcorr from the positive pb values, the
residual panels with their own colour range, a 0-1 mask panel, the
channel number and velocity in the figures, 1-based channels, a
velocity axis and units in the step plots. Differences, decided by
the team (QA_PLAN §9):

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

def masked_areal_fraction(mask, data):
    """
    Fraction of the field of view (finite pixels of data) inside the
    mask (#39; the original divides by all pixels of the plane, padding
    included). None if data has no finite pixel.
    """
    fov = np.isfinite(data)
    nfov = np.count_nonzero(fov)
    if nfov == 0:
        return (None)
    return (1.0 * np.count_nonzero(mask.astype(bool) & fov) / float(nfov))


def max_pbcorr(pb):
    """
    1 / the smallest finite positive pb value (#39; the original needs
    nanmin(pb) > 0, so a pb plane with 0 outside the PB limit gives
    nothing). None if there is no such value.
    """
    if pb is None:
        return (None)
    pb = np.asarray(pb)
    ok = np.isfinite(pb) & (pb > 0)
    if not ok.any():
        return (None)
    return (float(1.0 / np.min(pb[ok])))


def get_imaging_channel_diagnostics(image, residual, mask, pb, noise, velocity=None):
    """
    The diagnostic dictionary of one channel of the imaging cube, as
    plot_imaging_cube_and_mask of the original: name -> {'value',
    'figure', 'label'}, plus '_velocity_kms'.

    Fixed (#39): no residual entries without a residual cube (the
    original fills a NaN plane, so the fluxes are 0 and the rms NaN);
    no mask entries without a mask (the original: an all-False mask,
    so 0 inside the mask); the masked areal fraction is that of the
    field of view (finite image pixels; see masked_areal_fraction);
    Max pbcorr from the positive pb values (see max_pbcorr).

    Args:
        image, residual, mask, pb, noise (array): 2D planes; residual
            None if there is no residual cube; mask as float (0/1), or
            None if there is no mask.
        velocity (float, optional): Channel velocity in km/s.

    Returns:
        dict: The diagnostics, in the original's order.
    """
    has_mask = mask is not None
    if has_mask:
        mask_as_bool = mask.astype(bool)
        nans_as_bool = ~mask_as_bool
    if residual is not None and has_mask:
        residual_in_mask = np.copy(residual)
        residual_in_mask[nans_as_bool] = np.nan

    info = {}
    with np.errstate(all='ignore'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            info['Total image flux'] = {
                'value': float(np.nansum(image)), 'figure': 'total_flux_per_channel',
                'label': 'total flux'}
            if has_mask:
                info['Total image flux inside mask'] = {
                    'value': float(np.nansum(image[mask_as_bool & np.isfinite(image)])),
                    'figure': 'total_flux_per_channel', 'label': 'flux inside mask'}
                info['Total image flux outside mask'] = {
                    'value': float(np.nansum(image[nans_as_bool & np.isfinite(image)])),
                    'figure': 'total_flux_per_channel', 'label': 'flux outside mask'}
            if residual is not None:
                info['Total residual flux'] = {
                    'value': float(np.nansum(residual)),
                    'figure': 'total_residual_per_channel', 'label': 'total residual'}
                if has_mask:
                    info['Total residual flux inside mask'] = {
                        'value': float(np.nansum(residual[mask_as_bool
                                                          & np.isfinite(residual)])),
                        'figure': 'total_residual_per_channel',
                        'label': 'residual inside mask'}
                    info['Total residual flux outside mask'] = {
                        'value': float(np.nansum(residual[nans_as_bool
                                                          & np.isfinite(residual)])),
                        'figure': 'total_residual_per_channel',
                        'label': 'residual outside mask'}
                    info['RMS in residual inside mask'] = {
                        'value': float(np.sqrt(np.nanmean(residual_in_mask ** 2))),
                        'figure': 'rms_noise_per_channel',
                        'label': 'RMS in residual inside mask'}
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
            frac = masked_areal_fraction(mask, image) if has_mask else None
            if frac is not None:
                info['Masked areal fraction'] = {
                    'value': frac, 'figure': 'masked_areal_fraction',
                    'label': 'masked areal fraction'}
            pbcorr = max_pbcorr(pb)
            if pbcorr is not None:
                info['Max pbcorr'] = {
                    'value': pbcorr, 'figure': 'max_pbcorr', 'label': 'maximum pbcorr'}
    if velocity is not None and np.isfinite(velocity):
        info['_velocity_kms'] = float(velocity)
    return (info)


def postprocess_panels(c1p, n1p, m1p, pbp, bunit):
    """The four panels of the postprocessed cube, as the original's
    driver builds them (cube with histogram, noise, mask, pb). m1p None
    if there is no mask (#39): the mask panel is N/A."""
    return ([
        {'data': c1p, 'title': r'cube [%s]' % bunit, 'cmap': 'viridis', 'hist': True,
         'role': 'cube'},
        {'data': n1p, 'title': r'noise', 'cmap': 'viridis', 'hist': False, 'role': 'noise'},
        {'data': m1p.astype(float) if m1p is not None else None, 'title': r'mask',
         'cmap': 'hot', 'hist': False, 'role': 'mask'},
        {'data': pbp, 'title': r'pb', 'cmap': 'hot', 'hist': False, 'role': 'pb'},
    ])


def get_postprocess_channel_diagnostics(cube_panels, velocity=None):
    """
    The diagnostic dictionary of one channel of the postprocessed cube,
    as plot_postprocess_cubes of the original, from its panel list
    (see postprocess_panels). Fixed (#39): no mask entries without a
    mask (mask panel data None; the original: an all-False mask, so 0
    inside the mask); the masked areal fraction is that of the field
    of view (finite cube pixels); Max pbcorr from the positive pb
    values.
    """
    mask = cube = None
    for p in cube_panels:
        if p.get('role') == 'mask':
            mask = p['data']
        elif p.get('role') == 'cube':
            cube = p['data']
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
                frac = None
                if mask is not None:
                    frac = masked_areal_fraction(mask, cube if cube is not None else mask)
                if frac is not None:
                    info['Masked areal fraction'] = {
                        'value': frac, 'figure': 'masked_areal_fraction',
                        'label': 'masked areal fraction'}
            elif role == 'pb':
                pbcorr = max_pbcorr(data)
                if pbcorr is not None:
                    info['Max pbcorr'] = {
                        'value': pbcorr, 'figure': 'max_pbcorr', 'label': 'maximum pbcorr'}
    if velocity is not None and np.isfinite(velocity):
        info['_velocity_kms'] = float(velocity)
    return (info)


def _channel_diagnostics(stage, k, c1p, n1p, m1p, r1p, pbp, cstr):
    """m1p None without a mask, r1p None without a residual (#39)."""
    velocity = float(cstr['vchans'][k])
    if stage == 'imaging':
        return (get_imaging_channel_diagnostics(
            c1p, r1p, m1p.astype(float) if m1p is not None else None, pbp, n1p,
            velocity=velocity))
    return (get_postprocess_channel_diagnostics(
        postprocess_panels(c1p, n1p, m1p, pbp, cstr['c1_bunit']), velocity=velocity))


def _channel_label(k, velocity):
    """'channel <k+1> (index k), <v> km/s' for the panel figures (#39)."""
    text = 'channel %d (index %d)' % (k + 1, k)
    if velocity is not None and np.isfinite(velocity):
        text += ', %.2f km/s' % velocity
    return (text)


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


def _draw_panel(fig, grid, col, title, data, cmapname, has_hist, wcs, first, last,
                shape=(2, 2)):
    """
    One panel of the original's layout: image with WCS axes (rows 4-11),
    horizontal colour bar (row 3), histogram (rows 0-2) if has_hist.
    data None: an N/A panel, a NaN plane of the given shape (that of
    the other panels, so the WCS axes have the same range).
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
        ax.imshow(np.full(shape, np.nan), origin='lower', cmap=cmap, aspect='equal')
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


def _draw_imaging(image, residual, mask, pb, header, pngfile, label=None):
    """The 5-panel figure of plot_imaging_cube_and_mask. Returns the
    colour ranges and histogram ranges drawn, by panel. Fixed (#39):
    residual None or mask None give N/A panels (the original: NaN
    residual, all-False mask); the residual panels take a symmetric
    range of the residual (the original: the image range); label (the
    channel) is written in the figure."""
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS

    residual_in_mask = None
    if residual is not None and mask is not None:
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
            (6, 'mask', r'mask', mask.astype(int) if mask is not None else None, 'hot',
             False),
            (8, 'pb', r'pb', pb, 'hot', False),
        ]
        images, colorbars, hranges = {}, {}, {}
        for col, key, title, data, cmapname, has_hist in panels:
            im, cb, hr = _draw_panel(fig, (12, 10), col, title, data, cmapname, has_hist, wcs,
                                     first=(col == 0), last=(col == 8),
                                     shape=np.shape(image))
            if im is not None:
                images[col] = im
                colorbars[col] = cb
                cb.ax.tick_params(labelsize='x-small')
            hranges[key] = hr
        # Panels 2 and 3: symmetric range of the residual (#39; the
        # original takes the range of panel 1, the image)
        rlim = _symmetric_limit(residual)
        if rlim is not None:
            for col in (2, 4):
                if col in images:
                    images[col].set_clim([-rlim, rlim])
        _mask_clim(images, colorbars, 6)
        if label:
            fig.text(0.01, 0.01, label, ha='left', va='bottom', fontsize='small')
        clims = {}
        for col, key, _, _, _, _ in panels:
            clims[key] = images[col].get_clim() if col in images else (np.nan, np.nan)
        fig.savefig(pngfile, transparent=True, dpi=PANEL_DPI)
    finally:
        plt.close(fig)
    return (clims, hranges)


def _symmetric_limit(data):
    """max |finite value|, None if there is none or it is 0."""
    if data is None:
        return (None)
    data = np.asarray(data)
    fin = np.isfinite(data)
    if not fin.any():
        return (None)
    lim = float(np.max(np.abs(data[fin])))
    return (lim if lim > 0 else None)


def _mask_clim(images, colorbars, col):
    """Mask panel on 0-1 with ticks 0 and 1, as #34 of the original."""
    if col in images:
        images[col].set_clim([0, 1])
        colorbars[col].ax.xaxis.set_ticks([0, 1])
        colorbars[col].ax.xaxis.set_ticklabels(['0', '1'])


def _draw_postprocess(cube_panels, header, pngfile, label=None):
    """The panel figure of plot_postprocess_cubes. Fixed (#39): the
    mask panel on 0-1 (as the imaging panels; the original leaves the
    automatic range), N/A without a mask; label (the channel) written
    in the figure."""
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
                                     first=(i == 0), last=(i == n - 1),
                                     shape=np.shape(cube_panels[0]['data']))
            if p['role'] == 'mask' and im is not None:
                _mask_clim({0: im}, {0: cb}, 0)
            clims[p['role']] = im.get_clim() if im is not None else (np.nan, np.nan)
            hranges[p['role']] = hr
        if label:
            fig.text(0.01, 0.01, label, ha='left', va='bottom', fontsize='small')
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
    table['channel'] = np.arange(len(diags)) + 1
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
    #35). k is the 0-based channel index (file names as the original);
    the figure says 'channel <k+1> (index k), <v> km/s' (#39). Daizhong
    Liu, diagnostics/channel_panels.py.

    The PNGs are written in the directory outfile_root, the ECSV
    outfile_root.ecsv has one row per channel: the diagnostics (see
    get_imaging_channel_diagnostics, get_postprocess_channel_diagnostics),
    the PNG name, and the colour and histogram ranges drawn. The
    diagnostics are kept in cube_show for the step plots (#36).
    A channel whose figure fails is logged and skipped, the other
    channels, the table and the diagnostics are still made, then the
    check fails (RuntimeError) naming the channels (#39).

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

    utilsQA.check_existing_qa_png_set(outfile_root=outfile_root, overwrite=overwrite)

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

    # Whether the residual actually loaded (review of #76)
    has_r1 = 'r1_stats' in cstr
    has_mask = bool(cstr['m1_file'])
    failed = []
    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        for k, c1p, n1p, m1p, r1p, pbp, header in cs.channel_planes(with_pb=True):
            if not has_r1:
                r1p = None
            if not has_mask:
                m1p = None
            info = _channel_diagnostics(stage, k, c1p, n1p, m1p, r1p, pbp, cstr)
            diags.append(info)
            fname = PANEL_PREFIX[stage] + '%d.png' % k
            extra['png_file'].append(fname)
            pngfile = os.path.join(png_dir, fname)
            label = _channel_label(k, info.get('_velocity_kms'))
            clims, hranges = {}, {}
            # An incomplete set (or a missing ECSV) is remade whole, so
            # every row of the ECSV gets the ranges drawn (PR #68 review)
            try:
                if stage == 'imaging':
                    clims, hranges = _draw_imaging(
                        c1p, r1p, m1p.astype(float) if m1p is not None else None, pbp,
                        header, pngfile, label=label)
                else:
                    clims, hranges = _draw_postprocess(
                        postprocess_panels(c1p, n1p, m1p, pbp, cstr['c1_bunit']), header,
                        pngfile, label=label)
            except Exception as e:
                logger.exception("Panel figure of channel index %d failed: %s" % (k, e))
                failed.append(k)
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
                       'has_mask': has_mask, 'has_residual': has_r1,
                       'failed_chan_index': failed,
                       'noise_file': cs.noise_file, 'mask_file': cs.mask_file,
                       'residual_file': cs.residual_file, 'pb_file': cs.pb_file,
                       'note': 'one row per channel; quantity columns carry figure and '
                               'label (step plots); masked: no such key in the original'})
    table.write(table_file, format='ascii.ecsv', overwrite=True)
    if failed:
        raise RuntimeError("panel figures failed for channel indices %s (table and "
                           "other channels written)" % failed)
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
    has_r1 = 'r1_stats' in cstr
    has_mask = bool(cstr['m1_file'])
    diags = []
    for k, c1p, n1p, m1p, r1p, pbp, _ in cube_show.channel_planes(with_pb=True):
        diags.append(_channel_diagnostics(stage, k, c1p, n1p, m1p if has_mask else None,
                                          r1p if has_r1 else None, pbp, cstr))
    cube_show.channel_diagnostics = {'stage': stage, 'diagnostics': diags}
    return (diags)


# Units of the step plots (#39): the fluxes are sums of pixel values

DIAGNOSTIC_UNITS = {'total_flux_per_channel': '{bunit} x pixel',
                    'total_residual_per_channel': '{bunit} x pixel',
                    'rms_noise_per_channel': '{bunit}',
                    'masked_areal_fraction': 'fraction of the field of view',
                    'max_pbcorr': ''}


def _velocity_axis(ax, velocities):
    """Velocity on the top axis, linear between the first and last
    channel (as rms_per_channel)."""
    n = len(velocities)
    if n < 2 or not (np.isfinite(velocities[0]) and np.isfinite(velocities[-1])) \
            or velocities[-1] == velocities[0]:
        return
    v0, v1 = float(velocities[0]), float(velocities[-1])
    try:
        secx = ax.secondary_xaxis(
            'top', functions=(lambda c: v0 + (c - 1) * (v1 - v0) / (n - 1),
                              lambda v: 1 + (v - v0) * (n - 1) / (v1 - v0)))
        secx.set_xlabel('Velocity [km/s]')
    except Exception:
        pass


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
    (figure_name, e.g. 'total_flux_per_channel') against the channel,
    one line per quantity with the line styles cycling '-', '--', '-.',
    ':' and the legend outside on the right
    (Plot_diagnostic_info_<figure_name>.png). Port of
    plot_diagnostic_info_versus_channel (Daizhong Liu,
    diagnostics/channel_panels.py), issue #36, one check per figure.
    Made if any channel has a quantity of the group, as in the
    original.

    Fixed (#39): no residual figure without a residual cube and no
    mask curves without a mask (the diagnostics leave them out; the
    original drew zeros); the x axis is the 1-based channel number as
    in the cube_show figures (the original: 0-based index), with the
    velocity on top; the y label has the unit (see DIAGNOSTIC_UNITS).

    The ECSV has chan_index, channel, velocity_kms and one column per
    quantity drawn.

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

    nchan = len(diags)
    channels = np.arange(nchan) + 1
    velocities = np.array([info.get('_velocity_kms', np.nan) for info in diags], dtype=float)
    output_title = figure_name.replace('_', ' ').capitalize()
    unit = DIAGNOSTIC_UNITS.get(figure_name, '')
    bunit = ''
    try:
        bunit = str(cs.stats()['c1_bunit']).strip()
    except Exception:
        pass
    unit = unit.format(bunit=bunit or '?')
    ylabel = output_title + (' [%s]' % unit if unit else '')
    table = Table()
    table['chan_index'] = np.arange(nchan)
    table['channel'] = channels
    table['velocity_kms'] = velocities
    styles = []
    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(12.0, 3.6))
        fig.subplots_adjust(left=0.13, right=0.79, bottom=0.14, top=0.82,
                            wspace=0.25, hspace=0.00)
        ax = fig.add_subplot(1, 1, 1)
        ax.set_xlabel('Channel number')
        ax.set_ylabel(ylabel)
        ax.tick_params(labelsize=12)
        ax.set_xlim([0.5, nchan + 0.5])
        _velocity_axis(ax, velocities)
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
                           'ylabel': ylabel, 'linestyles': styles})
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
