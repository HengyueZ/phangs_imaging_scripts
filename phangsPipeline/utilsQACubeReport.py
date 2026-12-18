"""utilsQACubeReport

The per-cube products of the original's interactive report: one image
per channel (channel_images, issue #59), the spectra of the cube
(spectra, #60) and the quality metrics of each cube or map
(quality_metrics, #61), for the imaging and postprocess stages, and
the quality metrics of each derived map.

Ported from the PHANGS-ALMA QA pipeline (phangs_alma_qa_pipeline) by
Daizhong Liu:
    modules/imaging/imaging_plots.py       generate_channel_images,
                                           extract_spectra
    modules/postprocess/postprocess_plots.py
                                           generate_channel_images,
                                           extract_spectra
    modules/imaging/imaging_utils.py       compute_statistics,
                                           compute_cube_quality_metrics
    modules/postprocess/postprocess_utils.py
                                           compute_postprocess_quality_metrics
    modules/derived/derived_utils.py       compute_derived_quality_metrics

The original's bugs (listed in issues #62, #63, #64) are fixed; each
function says what changed. In short: the velocities come from the
spectral WCS; the labels and units from BUNIT; the "flux" sums are
named and labelled as sums of pixel values; an empty selection gives
NaN, not 0; the postprocess spectra use the derived strict (else
broad) mask; rms_residual and peak_snr are computed; the masked
fraction and mask coverage are over the field of view; the derived 3D
maps get the statistics of all channels; an existing set of channel
images is judged by its expected file names. Other differences from
the original:

- The cubes are read one channel at a time (open_qa_cube, issue #52)
  instead of in full. Medians and percentiles of a whole cube come
  from utilsQACubeShow.Sampler: exact below its cap, from a
  deterministic subsample above it (QA_PLAN §3 rule 11); exact with
  max_samples=None. When nothing was dropped, every statistic is
  computed with the original's numpy calls on the same values in the
  same order, so the numbers are identical; otherwise the mean, sum
  and standard deviation come from float64 running sums.
- The sums over a whole cube that combine two files (sums inside and
  outside the mask, rms in the mask, sum of cube x pb) are float64
  running sums; the original sums in float32, so they differ in the
  last digits.
- The associated files (mask, residual, pb, noise, parent imaging
  cube) come from the keys (QAHandler._fname_dict), not from a search
  of the directories (issue #15).
- JSON is replaced by ECSV (one table per cube, map or set of images);
  the spectra also get a PNG (new: the original's report drew them in
  the browser).
- The comparison of a postprocessed cube with its imaging cube
  ('comparison' in compute_postprocess_quality_metrics) is dropped
  (#64): the original computes it only for cubes of the same shape
  (never the case for the trimmed, K, round-beam postprocessed cubes),
  divides by im_data + 1e-10, and never saves it (run_qa keeps only
  'statistics'). The postprocess checks of QA_PLAN (PP-checks) will
  compare the stages properly.

This module is pure Python and does not require CASA.
"""

import logging
import os
import warnings

import numpy as np

from astropy.io import fits
from astropy.table import Table, MaskedColumn

from . import utilsQA
from . import utilsQACubePlots
from . import utilsQACubeShow
from . import utilsQAMapPlots

logger = logging.getLogger(__name__)

QA_MODULE_STAGES = ['imaging', 'postprocess']

# compute_statistics: the keys of a non-empty set, in the original's
# order, and of an empty one

STAT_KEYS = ['n_valid', 'n_total', 'n_nan', 'mean', 'median', 'std', 'min', 'max', 'sum',
             'p5', 'p25', 'p75', 'p95']
EMPTY_STAT_KEYS = ['n_valid', 'mean', 'median', 'std', 'min', 'max', 'sum']



##############################################################
# Statistics (ported)
##############################################################

def compute_statistics(data, mask=None):
    """
    Port of compute_statistics (identical in the imaging, postprocess
    and derived modules of the original): n_valid, n_total, n_nan,
    mean, median, std, min, max, sum, p5, p25, p75, p95 of the finite
    values (np.nanpercentile, linear). An empty set gives only
    n_valid (0), mean, median, std, min, max and sum (NaN).
    """

    if data is None:
        return ({'error': 'No data'})

    valid_data = data.copy()

    if mask is not None:
        valid_data = valid_data[mask]
    else:
        valid_data = valid_data[np.isfinite(valid_data)]

    if len(valid_data) == 0:
        return ({
            'n_valid': 0,
            'mean': np.nan,
            'median': np.nan,
            'std': np.nan,
            'min': np.nan,
            'max': np.nan,
            'sum': np.nan,
        })

    stats = {
        'n_valid': len(valid_data),
        'n_total': data.size,
        'n_nan': int(np.sum(~np.isfinite(data))),
        'mean': float(np.nanmean(valid_data)),
        'median': float(np.nanmedian(valid_data)),
        'std': float(np.nanstd(valid_data)),
        'min': float(np.nanmin(valid_data)),
        'max': float(np.nanmax(valid_data)),
        'sum': float(np.nansum(valid_data)),
    }

    percentiles = [5, 25, 75, 95]
    for p in percentiles:
        stats['p%d' % p] = float(np.nanpercentile(valid_data, p))

    return (stats)


class StreamingStatistics(object):
    """
    compute_statistics of a whole cube, fed one channel at a time
    (add). The finite values go to a utilsQACubeShow.Sampler. If it
    kept them all (exact), result() calls compute_statistics on them,
    in the original's order, so the values are identical; otherwise
    mean, std and sum come from float64 running sums (Chan's update
    for the variance) and the median and percentiles from the sample.

    A cube without finite values gives compute_statistics of an
    empty set (n_valid 0 and NaN values, no n_total, n_nan or
    percentiles: masked in the quality_metrics table), as the
    original.
    """

    def __init__(self, max_samples=utilsQACubeShow.DEFAULT_MAX_SAMPLES):
        self.sampler = utilsQACubeShow.Sampler(max_samples=max_samples)
        self.n_total = 0
        self.n_nan = 0
        self._n = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._sumsq = 0.0
        self._dtype = None

    def add(self, plane):
        plane = np.asarray(plane)
        if self._dtype is None:
            self._dtype = plane.dtype
        finite = np.isfinite(plane)
        self.n_total += plane.size
        self.n_nan += int(plane.size - np.count_nonzero(finite))
        v = plane[finite]
        if v.size == 0:
            return
        self.sampler.add(v)
        v64 = v.astype(np.float64)
        nb = v64.size
        mb = float(np.mean(v64))
        m2b = float(np.sum((v64 - mb) ** 2))
        self._sumsq += float(np.sum(v64 * v64))
        n = self._n + nb
        delta = mb - self._mean
        self._mean += delta * nb / n
        self._m2 += m2b + delta * delta * self._n * nb / n
        self._n = n

    def result(self):
        if self.sampler.n_seen == 0:
            return (compute_statistics(np.array([], dtype=np.float32)))
        values = self.sampler.values()
        if self.sampler.exact:
            # The dtype of the original's array, byte order included:
            # FITS data are big-endian, and numpy sums a non-native
            # array in buffered blocks, which rounds differently in
            # float32 than one pass over a native array
            stats = compute_statistics(values.astype(self._dtype, copy=False))
        else:
            stats = {
                'n_valid': int(self.sampler.n_seen),
                'n_total': 0,
                'n_nan': 0,
                'mean': self._mean,
                'median': float(np.nanmedian(values)),
                'std': float(np.sqrt(self._m2 / self._n)),
                'min': self.sampler.min,
                'max': self.sampler.max,
                'sum': self.sampler.sum,
            }
            for p in [5, 25, 75, 95]:
                stats['p%d' % p] = float(np.nanpercentile(values, p))
        stats['n_total'] = int(self.n_total)
        stats['n_nan'] = int(self.n_nan)
        return (stats)

    def info(self):
        return (self.sampler.info())

    def rms(self):
        """sqrt(mean(v**2)) of the finite values (np.sqrt(np.nanmean(v**2))), NaN if none."""
        if self._n == 0:
            return (np.nan)
        return (float(np.sqrt(self._sumsq / self._n)))


def _cube_shape(infile):
    """numpy shape of a FITS cube from its header, or None."""
    if not infile or not os.path.isfile(infile):
        return (None)
    header = fits.getheader(infile)
    naxis = int(header.get('NAXIS', 0))
    return (tuple(int(header['NAXIS%d' % k]) for k in range(naxis, 0, -1)))


def _file_statistics(infile, max_samples):
    """StreamingStatistics of a whole cube, read one channel at a time."""
    st = StreamingStatistics(max_samples=max_samples)
    with utilsQACubePlots.open_qa_cube(infile=infile) as (header, data):
        for ichan in range(data.shape[0]):
            st.add(np.array(data[ichan]))
    return (st)


##############################################################
# Velocities and units (fixed in #62, #63)
##############################################################

def get_channel_velocities(header):
    """
    Velocity (km/s) of every channel of a cube, from its spectral WCS
    (utilsQACubePlots.get_channel_map_velocities, #11): a velocity
    axis as it is, a frequency axis as radio velocity with RESTFRQ;
    NaN without a spectral axis or rest frequency. Fixed in #62 and
    #63: the original gave (CRVAL3 - value) / 1e3, the sign-flipped
    offset from the reference channel (and on a Hz axis a velocity
    relative to CRVAL3).
    """
    nchan = int(header.get('NAXIS3', 0))
    return (np.asarray(utilsQACubePlots.get_channel_map_velocities(
        header=header, channel_indices=list(range(nchan))), dtype=float))


def _bunit(header):
    """BUNIT of a header, or '' (the labels then say 'no BUNIT')."""
    return (str(header.get('BUNIT', '')).strip())


##############################################################
# Output helpers
##############################################################

def check_existing_qa_table(outfile_root=None, overwrite=True):
    """
    As utilsQA.check_existing_qa_output, for a check that writes only
    a table ({outfile_root}.ecsv). Returns the table name; raises
    utilsQA.QACheckSkipped if it exists and overwrite is False.
    """
    _, table_file = utilsQA.get_qa_plot_filenames(outfile_root=outfile_root)
    if table_file is None:
        return (None)
    if os.path.isfile(table_file) and not overwrite:
        raise utilsQA.QACheckSkipped("output exists: " + table_file
                                     + " (use overwrite=True to remake it)")
    return (table_file)


def _write_table(table, table_file):
    outdir = os.path.dirname(table_file)
    if outdir != '' and not os.path.isdir(outdir):
        os.makedirs(outdir)
    table.write(table_file, format='ascii.ecsv', overwrite=True)
    logger.info("Wrote QA table: " + table_file)


def _statistics_table(groups, extra_columns=None):
    """
    One row per statistics set: name, then the compute_statistics
    keys (masked where a set has no such key, e.g. the percentiles of
    an empty set).
    """
    names = [name for name, _ in groups]
    cols = {'name': names}
    if extra_columns:
        cols.update(extra_columns)
    table = Table(cols)
    for key in STAT_KEYS:
        values = [stats.get(key, np.nan) for _, stats in groups]
        missing = [key not in stats for _, stats in groups]
        dtype = np.int64 if key in ('n_valid', 'n_total', 'n_nan') else np.float64
        values = [0 if (m and dtype is np.int64) else v for v, m in zip(values, missing)]
        table[key] = MaskedColumn(np.array(values, dtype=dtype), mask=missing)
    return (table)


def statistics_from_table(table):
    """The compute_statistics dicts back from a quality_metrics table."""
    out = []
    for row in table:
        stats = {}
        for key in STAT_KEYS:
            if np.ma.is_masked(row[key]):
                continue
            v = row[key]
            stats[key] = int(v) if key in ('n_valid', 'n_total', 'n_nan') else float(v)
        out.append(stats)
    return (out)


##############################################################
# channel_images (issue #59)
##############################################################

def plot_channel_images(
        infile=None,
        outfile_root=None,
        stage=None,
        max_samples=utilsQACubeShow.DEFAULT_MAX_SAMPLES,
        overwrite=True,
):
    """
    One image per channel of the cube (WCS axes, viridis, the colour
    range of the whole cube from its 2nd and 98th percentiles, colour
    bar, title "Channel i (v km/s)"), for the original's channel
    viewer. Port of generate_channel_images (imaging and postprocess,
    identical apart from the reader).

    Fixed (#62): the velocity in the titles comes from the spectral
    WCS (get_channel_velocities; "Channel i" alone if it is not
    known), not the sign-flipped offset from the reference channel;
    the colour bar is labelled with BUNIT (K for the postprocessed
    cubes), not always "Flux (Jy/beam)"; with overwrite=False the set
    is kept only if the table and every expected channel_NNNN.png
    exist, not if the directory holds at least nchan PNGs, whatever
    they are; an incomplete set is drawn again in full, so all images
    share the colour range of the table (review of #77); images of
    channels beyond the cube's (from an older cube) are removed.

    Deviations: the cube is read one channel at a time (twice: the
    percentiles, then the images); the percentiles come from
    utilsQACubeShow.Sampler (exact below its cap, see the module
    docstring).

    Output files:
        {outfile_root}/channel_NNNN.png, one per channel;
        {outfile_root}.ecsv: one row per PNG (channel, velocity_kms,
        png_file), with vmin, vmax and the sampling in the metadata.

    Returns:
        str: The table file.
    """

    if stage not in QA_MODULE_STAGES:
        logger.error("stage %s not recognised" % stage)
        return (None)

    table_file = check_existing_qa_table(outfile_root=outfile_root, overwrite=True)
    if table_file is None:
        logger.error("Need an output file root")
        return (None)
    png_dir = outfile_root

    if infile is None or not os.path.isfile(infile):
        logger.error("Input file not found: " + str(infile))
        return (None)

    with utilsQACubePlots.open_qa_cube(infile=infile) as (header, data):
        header = header.copy()
        nchan = int(header.get('NAXIS3', 0))

        # Existing set (#62): the table and every expected image
        expected = ['channel_%04d.png' % ichan for ichan in range(nchan)]
        if not overwrite and os.path.isfile(table_file) and \
                all(os.path.isfile(os.path.join(png_dir, f)) for f in expected):
            raise utilsQA.QACheckSkipped(
                "output exists: %s and its %d images (use overwrite=True to remake them)"
                % (table_file, nchan))

        # Colour range of the whole cube
        sampler = utilsQACubeShow.Sampler(max_samples=max_samples)
        for ichan in range(nchan):
            sampler.add(np.array(data[ichan]))
        valid_data = sampler.values()
        if len(valid_data) > 0:
            vmin = np.percentile(valid_data, 2)
            vmax = np.percentile(valid_data, 98)
        else:
            vmin = 0
            vmax = 1
        del valid_data

        import matplotlib
        import matplotlib.pyplot as plt
        from astropy.wcs import WCS

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            wcs = WCS(header, naxis=2)

        if not os.path.isdir(png_dir):
            os.makedirs(png_dir)
        # Images of channels the cube doesn't have (an older cube)
        for f in os.listdir(png_dir):
            if f.startswith('channel_') and f.endswith('.png') and f not in expected:
                os.remove(os.path.join(png_dir, f))

        velocities = get_channel_velocities(header)
        bunit = _bunit(header)

        rows = []
        with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
            for ichan in range(nchan):
                png_name = 'channel_%04d.png' % ichan
                output_png = os.path.join(png_dir, png_name)
                vel = float(velocities[ichan])
                rows.append((ichan, vel, png_name))

                fig = plt.figure(figsize=(8, 7))
                try:
                    ax = fig.add_subplot(111, projection=wcs)
                    channel_data = np.array(data[ichan])
                    im = ax.imshow(channel_data, origin='lower', cmap='viridis',
                                   vmin=vmin, vmax=vmax)
                    ax.coords[0].set_major_formatter('hh:mm:ss.s')
                    ax.coords[1].set_major_formatter('dd:mm:ss')
                    if np.isfinite(vel):
                        ax.set_title('Channel %d (%.1f km/s)' % (ichan, vel), fontsize=12)
                    else:
                        ax.set_title('Channel %d' % ichan, fontsize=12)
                    ax.set_xlabel('RA')
                    ax.set_ylabel('Dec')
                    fig.colorbar(im, ax=ax, label=bunit or 'no BUNIT')
                    fig.tight_layout()
                    fig.savefig(output_png, dpi=utilsQA.QA_DPI, bbox_inches='tight')
                finally:
                    plt.close(fig)

    table = Table(rows=rows, names=['channel', 'velocity_kms', 'png_file'],
                  dtype=[np.int64, np.float64, str])
    table.meta['stage'] = stage
    table.meta['infile'] = infile
    table.meta['vmin'] = float(vmin)
    table.meta['vmax'] = float(vmax)
    table.meta['colour_range'] = ('2nd and 98th percentiles (np.percentile) of the finite '
                                  'values of the whole cube')
    table.meta['sampling'] = sampler.info()
    table.meta['bunit'] = bunit
    table.meta['velocity_kms'] = ('from the spectral WCS (radio velocity with RESTFRQ on a '
                                  'frequency axis), NaN if not known (#62)')
    _write_table(table, table_file)
    logger.info("Wrote %d channel images in %s" % (nchan, png_dir))

    return (table_file)


##############################################################
# spectra (issue #60)
##############################################################

def compute_spectra(infile=None, mask_file=None, residual_file=None):
    """
    Port of extract_spectra (imaging; the postprocess version is the
    same without the residual): per channel, the sum of the finite
    pixel values of the cube ('total'), inside and outside the mask
    ('masked', 'unmasked', mask > 0, only if the mask has the shape
    of the cube) and of the residual ('residual', same condition).
    Fixed (#63): a channel without finite values in the selection
    gives NaN (the original gave 0); the velocities come from the
    spectral WCS (get_channel_velocities).

    Returns:
        dict: 'velocities', 'channels', 'nchan', 'total', and
        'masked', 'unmasked', 'residual' when made; 'has_mask',
        'has_residual'; 'header' (the cube header).
    """

    shape = _cube_shape(infile)
    has_mask = mask_file is not None and _cube_shape(mask_file) == shape
    has_residual = residual_file is not None and _cube_shape(residual_file) == shape

    def _sum(plane, sel):
        # np.nansum as the original; NaN, not 0, without a finite value (#63)
        values = plane[sel]
        if np.any(np.isfinite(values)):
            return (float(np.nansum(values)))
        return (np.nan)

    total, masked, unmasked, residual = [], [], [], []

    with utilsQACubePlots.open_qa_cube(infile=infile) as (header, data):
        header = header.copy()
        nchan = int(header.get('NAXIS3', 0))
        planes_mask = planes_res = None
        import contextlib
        with contextlib.ExitStack() as stack:
            if has_mask:
                _, planes_mask = stack.enter_context(
                    utilsQACubePlots.open_qa_cube(infile=mask_file))
            if has_residual:
                _, planes_res = stack.enter_context(
                    utilsQACubePlots.open_qa_cube(infile=residual_file))
            for ichan in range(nchan):
                chan_data = np.array(data[ichan])
                total.append(_sum(chan_data, np.isfinite(chan_data)))
                if has_mask:
                    m = np.array(planes_mask[ichan]) > 0
                    masked.append(_sum(chan_data, m))
                    unmasked.append(_sum(chan_data, ~m))
                if has_residual:
                    r = np.array(planes_res[ichan])
                    residual.append(_sum(r, np.isfinite(r)))

    spectra = {
        'velocities': get_channel_velocities(header).tolist(),
        'channels': list(range(nchan)),
        'nchan': nchan,
        'total': total,
        'has_mask': bool(has_mask),
        'has_residual': bool(has_residual),
        'header': header,
    }
    if has_mask:
        spectra['masked'] = masked
        spectra['unmasked'] = unmasked
    if has_residual:
        spectra['residual'] = residual
    return (spectra)


def plot_spectra(
        infile=None,
        outfile_root=None,
        stage=None,
        mask_file=None,
        residual_file=None,
        dpi=utilsQA.QA_DPI,
        overwrite=True,
):
    """
    The spectra of a cube (see compute_spectra; port of
    extract_spectra), saved as an ECSV table and plotted (new: the
    original's report drew them in the browser).

    The mask is, for the imaging stage, the clean mask next to the
    cube, and for the postprocess stage the derived strict mask (else
    the broad mask) of the same cube, as for cube_show (#25); the
    residual is the imaging residual (imaging stage only). Both are
    used only if they have the shape of the cube.

    Fixed (#63): the postprocess stage gets the masked spectra (the
    original looked for the imaging clean mask with a function that
    only returns a pb, so it never had them); the velocity axis from
    the spectral WCS; NaN for a channel without finite values in the
    selection (the original gave 0); the spectra are labelled as sums
    of pixel values in BUNIT (they are not fluxes: Jy/beam or K summed
    over pixels).

    Output files:
        {outfile_root}.png: the spectra against velocity (channel if
        the velocity is not known);
        {outfile_root}.ecsv: channel, velocity_kms, total, and masked,
        unmasked, residual when made; BUNIT, the files and has_mask,
        has_residual in the metadata.

    Returns:
        str: The PNG file.
    """

    if stage not in QA_MODULE_STAGES:
        logger.error("stage %s not recognised" % stage)
        return (None)

    png_file, _ = utilsQA.check_existing_qa_output(outfile_root=outfile_root,
                                                  overwrite=overwrite)
    if png_file is None:
        return (None)

    if infile is None or not os.path.isfile(infile):
        logger.error("Input file not found: " + str(infile))
        return (None)

    if not mask_file or not os.path.isfile(mask_file):
        mask_file = None
    if stage != 'imaging' or not residual_file or not os.path.isfile(residual_file):
        residual_file = None

    spectra = compute_spectra(infile=infile, mask_file=mask_file, residual_file=residual_file)
    header = spectra.pop('header')
    bunit = _bunit(header)

    table = Table({'channel': np.array(spectra['channels'], dtype=np.int64),
                   'velocity_kms': np.array(spectra['velocities'], dtype=np.float64),
                   'total': np.array(spectra['total'], dtype=np.float64)})
    for key in ('masked', 'unmasked', 'residual'):
        if key in spectra:
            table[key] = np.array(spectra[key], dtype=np.float64)
    for key in ('total', 'masked', 'unmasked', 'residual'):
        if key in table.colnames and bunit:
            table[key].description = 'sum of the finite pixel values (%s)' % bunit
    table.meta['stage'] = stage
    table.meta['infile'] = infile
    table.meta['mask_file'] = mask_file or ''
    table.meta['residual_file'] = residual_file or ''
    table.meta['has_mask'] = spectra['has_mask']
    table.meta['has_residual'] = spectra['has_residual']
    table.meta['bunit'] = bunit
    table.meta['spectra'] = ('sum of the finite pixel values per channel in BUNIT (not a '
                             'flux), NaN if the selection has none; masked: mask > 0 (#63)')
    table.meta['velocity_kms'] = ('from the spectral WCS (radio velocity with RESTFRQ on a '
                                  'frequency axis), NaN if not known (#63)')

    import matplotlib
    import matplotlib.pyplot as plt

    labels = {'total': 'total', 'masked': 'inside mask', 'unmasked': 'outside mask',
              'residual': 'residual'}
    with matplotlib.rc_context(utilsQA.QA_RCPARAMS):
        fig = plt.figure(figsize=(8, 5))
        try:
            ax = fig.add_subplot(111)
            vel = np.asarray(table['velocity_kms'], dtype=float)
            if len(vel) > 0 and np.all(np.isfinite(vel)):
                x, xlabel = vel, 'Velocity (km/s)'
            else:
                x, xlabel = np.asarray(table['channel']), 'Channel'
            for key in ('total', 'masked', 'unmasked', 'residual'):
                if key in table.colnames:
                    ax.step(x, table[key], where='mid', label=labels[key])
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Sum of pixel values per channel (%s)' % (bunit or 'no BUNIT'))
            ax.set_title(os.path.basename(infile), fontsize=9)
            ax.legend(fontsize=8)
            fig.tight_layout()
            saved = utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=table,
                                         dpi=dpi)
        finally:
            plt.close(fig)

    if not saved:
        return (None)
    return (png_file)


##############################################################
# quality_metrics (issue #61)
##############################################################

def compute_cube_quality_metrics(infile=None, residual_file=None, mask_file=None,
                                 pb_file=None, noise_file=None,
                                 max_samples=utilsQACubeShow.DEFAULT_MAX_SAMPLES):
    """
    Port of compute_cube_quality_metrics (imaging): compute_statistics
    of the residual, mask, pb, noise and the cube; with a mask of the
    cube's shape the sums of the cube's pixel values inside and
    outside the mask (mask > 0), masked_fraction and rms_in_mask (if
    any pixel is masked); with a pb of the cube's shape
    max_pb_correction (1 / smallest positive pb); with a residual
    rms_residual and peak_snr. An associated file that can't be read
    drops only what needs it (_associated); the shape checks note
    their errors in info['mask_shape'] and info['pb_shape'] (review
    of #77), so they don't replace the sampling of a set.

    Fixed (#64): rms_residual (sqrt(nanmean(residual**2)), the
    original's formula) and peak_snr (largest value of the cube over
    rms_residual) are computed (the original read the residual
    statistics from a key they never have, so it never made them);
    masked_fraction is over the field of view, the finite pixels of
    the cube (utilsQAMapPlots.get_mask_fraction, #41), not over all
    pixels with the NaN padding; the sums are named sum_inside_mask
    and sum_outside_mask (sums of pixel values in BUNIT, not fluxes;
    the original's flux_inside_mask and flux_outside_mask).

    Returns:
        tuple: (groups, metrics, info): groups is a list of (name,
        compute_statistics dict) in the original's key order, metrics
        an ordered dict of the scalar metrics, info the sampling of
        each set.
    """

    shape = _cube_shape(infile)
    groups, metrics, info = [], {}, {}

    rms_residual = None
    if residual_file and os.path.isfile(residual_file):
        st = _associated('residual', info, _file_statistics, residual_file, max_samples)
        if st is not None:
            groups.append(('residual', st.result()))
            info['residual'] = st.info()
            rms_residual = st.rms()

    mask_same = False
    if mask_file and os.path.isfile(mask_file):
        st = _associated('mask', info, _file_statistics, mask_file, max_samples)
        if st is not None:
            groups.append(('mask', st.result()))
            info['mask'] = st.info()
            mask_same = _associated('mask_shape', info, _cube_shape, mask_file) == shape

    # The data pass: the cube's own statistics, and the sums with the
    # mask (same shape only)
    cube = StreamingStatistics(max_samples=max_samples)
    inside = outside = sq_in = 0.0
    n_in = n_masked = n_fov = 0
    any_masked = False
    import contextlib
    with utilsQACubePlots.open_qa_cube(infile=infile) as (header, data), \
            contextlib.ExitStack() as stack:
        planes_mask = None
        if mask_same:
            _, planes_mask = stack.enter_context(utilsQACubePlots.open_qa_cube(infile=mask_file))
        for ichan in range(data.shape[0]):
            plane = np.array(data[ichan])
            cube.add(plane)
            if planes_mask is not None:
                m = np.array(planes_mask[ichan]) > 0
                v64 = plane.astype(np.float64)
                inside += float(np.nansum(v64[m]))
                outside += float(np.nansum(v64[~m]))
                vin = v64[m]
                vin = vin[np.isfinite(vin)]
                sq_in += float(np.sum(vin * vin))
                n_in += vin.size
                # Over the field of view: the finite pixels of the cube
                plane_fov, plane_masked, _ = utilsQAMapPlots.get_mask_fraction(
                    data=np.where(np.isfinite(plane), m, np.nan))
                n_fov += plane_fov
                n_masked += plane_masked
                any_masked = any_masked or bool(np.any(m))

    if mask_same:
        metrics['sum_inside_mask'] = inside
        metrics['sum_outside_mask'] = outside
        metrics['masked_fraction'] = float(n_masked / n_fov) if n_fov > 0 else np.nan

    if pb_file and os.path.isfile(pb_file):
        res = _associated('pb', info, _pb_statistics, pb_file, max_samples)
        if res is not None:
            st, pbmin = res
            groups.append(('pb', st.result()))
            info['pb'] = st.info()
            if _associated('pb_shape', info, _cube_shape, pb_file) == shape:
                metrics['max_pb_correction'] = float(1.0 / pbmin) if pbmin is not None else np.nan

    if noise_file and os.path.isfile(noise_file):
        st = _associated('noise', info, _file_statistics, noise_file, max_samples)
        if st is not None:
            groups.append(('noise', st.result()))
            info['noise'] = st.info()

    cube_stats = cube.result()
    groups.append(('imaging', cube_stats))
    info['imaging'] = cube.info()

    if rms_residual is not None:
        metrics['rms_residual'] = rms_residual
        metrics['peak_snr'] = float(cube_stats.get('max', np.nan) / rms_residual) \
            if rms_residual > 0 else np.nan

    if mask_same and any_masked:
        # np.sqrt(np.nanmean(data[mask] ** 2)): NaN if no finite value
        metrics['rms_in_mask'] = float(np.sqrt(sq_in / n_in)) if n_in > 0 else np.nan

    return (groups, metrics, info)


def _associated(name, info, func, *args):
    """
    func(*args) for an associated file (residual, mask, pb, noise,
    parent imaging cube) of quality_metrics: an error drops only what
    needs that file, is logged, and is noted in info[name] (review of
    #69); the cube's own statistics are still written. Returns None
    on an error.
    """
    try:
        return (func(*args))
    except Exception as e:
        logger.warning("quality_metrics: %s file not used (%r)" % (name, e))
        info[name] = {'error': repr(e)}
        return (None)


def _pb_statistics(pb_file, max_samples):
    """Statistics of a pb cube and its smallest positive value."""
    st = StreamingStatistics(max_samples=max_samples)
    pbmin = None
    with utilsQACubePlots.open_qa_cube(infile=pb_file) as (header, data):
        for ichan in range(data.shape[0]):
            plane = np.array(data[ichan])
            st.add(plane)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pos = plane[plane > 0]
            if pos.size:
                # A numpy scalar of the pb's dtype, as np.nanmin in the
                # original, so 1.0 / pbmin has the original's precision
                m = np.nanmin(pos)
                pbmin = m if pbmin is None or m < pbmin else pbmin
    return (st, pbmin)


def compute_postprocess_quality_metrics(infile=None, pb_file=None, imaging_file=None,
                                        max_samples=utilsQACubeShow.DEFAULT_MAX_SAMPLES):
    """
    Port of compute_postprocess_quality_metrics: compute_statistics of
    the cube ('postprocess') and of the pb; with a pb of the cube's
    shape max_pb_correction and sum_times_pb; with an imaging cube of
    the same shape its statistics ('imaging'): only then, as in the
    original, so for a trimmed postprocessed cube (or a +tp config,
    which has no imaging cube of that name) this row is in practice
    never made. An associated file that can't be read drops only what
    needs it (_associated); a pb whose data can't be read during the
    data pass drops sum_times_pb and max_pb_correction, noted in
    info['sum_times_pb'] (review of #77). The shape checks note their
    errors in info['<name>_shape'], so they don't replace the
    sampling of a set.

    Fixed (#64): the sum of cube x pb is named sum_times_pb (the sum
    of the pixel values without the primary-beam correction, in
    BUNIT); the original called it flux_pb_corrected, but the cube is
    already corrected and x pb undoes it. The comparison with the
    imaging cube is dropped (see the module docstring).

    Returns:
        tuple: (groups, metrics, info), as compute_cube_quality_metrics.
    """

    shape = _cube_shape(infile)
    groups, metrics, info = [], {}, {}

    pb_same = bool(pb_file and os.path.isfile(pb_file)
                   and _associated('pb_shape', info, _cube_shape, pb_file) == shape)

    cube = StreamingStatistics(max_samples=max_samples)
    flux_pb = 0.0

    def _pb_read_error(e):
        # An unreadable pb drops only sum_times_pb and
        # max_pb_correction; the cube's statistics are still made
        # (review of #77)
        logger.warning("quality_metrics: pb file not used for sum_times_pb (%r)" % e)
        info['sum_times_pb'] = {'error': repr(e)}

    import contextlib
    with utilsQACubePlots.open_qa_cube(infile=infile) as (header, data), \
            contextlib.ExitStack() as stack:
        planes_pb = None
        if pb_same:
            try:
                _, planes_pb = stack.enter_context(
                    utilsQACubePlots.open_qa_cube(infile=pb_file))
            except Exception as e:
                _pb_read_error(e)
                planes_pb, pb_same = None, False
        for ichan in range(data.shape[0]):
            plane = np.array(data[ichan])
            cube.add(plane)
            if planes_pb is not None:
                try:
                    pb_plane = np.array(planes_pb[ichan], dtype=np.float64)
                except Exception as e:
                    _pb_read_error(e)
                    planes_pb, pb_same = None, False
                    continue
                flux_pb += float(np.nansum(plane.astype(np.float64) * pb_plane))

    groups.append(('postprocess', cube.result()))
    info['postprocess'] = cube.info()

    if pb_file and os.path.isfile(pb_file):
        res = _associated('pb', info, _pb_statistics, pb_file, max_samples)
        if res is not None:
            st, pbmin = res
            groups.append(('pb', st.result()))
            info['pb'] = st.info()
            if pb_same:
                metrics['max_pb_correction'] = float(1.0 / pbmin) if pbmin is not None else np.nan
                metrics['sum_times_pb'] = flux_pb

    # Only for an imaging cube of the same shape, as in the original:
    # a trimmed postprocessed cube never has it (nor a +tp config an
    # imaging cube of that name), so on real data this row is not made.
    if imaging_file and os.path.isfile(imaging_file) \
            and _associated('imaging_shape', info, _cube_shape, imaging_file) == shape:
        st = _associated('imaging', info, _file_statistics, imaging_file, max_samples)
        if st is not None:
            groups.append(('imaging', st.result()))
            info['imaging'] = st.info()

    return (groups, metrics, info)


def _nanmean_axis0_accumulate(tot, cnt, plane):
    """One plane of np.nanmean(data, axis=0) (see compute_derived_quality_metrics)."""
    if np.issubdtype(plane.dtype, np.floating):
        finite = ~np.isnan(plane)
        tot += np.where(finite, plane, plane.dtype.type(0))
        cnt += finite
    else:
        tot += plane.astype(np.float64)
        cnt += 1


def compute_derived_quality_metrics(infile=None, fov_file=None):
    """
    Port of compute_derived_quality_metrics: compute_statistics of a
    2D map ('2d'); of a 3D map, of its mean over the channels
    (np.nanmean(data, axis=0), '2d') and of each channel; for a mask
    (product type from utilsQAMapPlots.determine_product_type, with
    the fixes of #23) mask_coverage, n_masked_pixels and
    n_fov_pixels.

    Fixed (#64): every channel of a 3D map (the original stopped at
    100); mask_coverage is the fraction of the field-of-view pixels
    with at least one masked channel, as in the mask plots (#41:
    utilsQAMapPlots.read_mask_map with the field of view of fov_file,
    the derived cube the mask was made from, and get_mask_fraction),
    not the fraction of all voxels with the NaN padding; without
    fov_file every pixel counts.

    The 3D maps are read one channel at a time; the mean map is
    accumulated plane by plane, as numpy does along axis 0, so it is
    identical.

    Returns:
        tuple: (groups, metrics, info): groups of ('2d' or
        'channel', dict, channel index or -1).
    """

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        header = fits.getheader(infile)
    ndim = int(header.get('NAXIS', 0))
    groups, metrics = [], {}

    if ndim == 2:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            data = fits.getdata(infile)
        groups.append(('2d', compute_statistics(data), -1))
    else:
        chan_groups = []
        with utilsQACubePlots.open_qa_cube(infile=infile) as (header, data):
            tot = cnt = None
            for ichan in range(data.shape[0]):
                plane = np.array(data[ichan])
                if tot is None:
                    floating = np.issubdtype(plane.dtype, np.floating)
                    # Native byte order, as numpy's sum along an axis
                    tot = np.zeros(plane.shape, dtype=plane.dtype.newbyteorder('=')
                                   if floating else np.float64)
                    cnt = np.zeros(plane.shape, dtype=np.intp)
                _nanmean_axis0_accumulate(tot, cnt, plane)
                chan_groups.append(('channel', compute_statistics(plane), ichan))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            # As numpy's nanmean: tot / cnt into tot's dtype (0 / 0 = NaN)
            data_2d = np.true_divide(tot, cnt, out=tot, casting='unsafe')
        groups.append(('2d', compute_statistics(data_2d), -1))
        groups.extend(chan_groups)

    product_type = utilsQAMapPlots.determine_product_type(infile=infile)
    extra = {'product_type': product_type}
    if 'mask' in product_type:
        fov = fov_file if fov_file and os.path.isfile(fov_file) else None
        depth, _, _ = utilsQAMapPlots.read_mask_map(infile=infile, fov_file=fov)
        n_fov, n_masked, fraction = utilsQAMapPlots.get_mask_fraction(data=depth)
        metrics['mask_coverage'] = float(fraction)
        metrics['n_masked_pixels'] = int(n_masked)
        metrics['n_fov_pixels'] = int(n_fov)
        extra['fov_file'] = fov or ''
        extra['mask_coverage'] = ('fraction of the field-of-view pixels (finite in fov_file; '
                                  'all pixels without it) with at least one masked channel')

    return (groups, metrics, extra)


def save_quality_metrics(table_file, groups, metrics, info, meta):
    """Write the quality_metrics table: one row per statistics set."""
    extra = None
    if groups and len(groups[0]) == 3:
        extra = {'channel': np.array([g[2] for g in groups], dtype=np.int64)}
    table = _statistics_table([(g[0], g[1]) for g in groups], extra_columns=extra)
    table.meta.update(meta)
    table.meta['metrics'] = dict(metrics)
    table.meta['sampling'] = info
    table.meta['statistics'] = ('compute_statistics of the original: finite values; '
                                'percentiles np.nanpercentile (linear)')
    _write_table(table, table_file)
    return (table)


def write_quality_metrics(
        infile=None,
        outfile_root=None,
        stage=None,
        res_tag=None,
        fov_file=None,
        residual_file=None,
        mask_file=None,
        pb_file=None,
        noise_file=None,
        imaging_file=None,
        max_samples=utilsQACubeShow.DEFAULT_MAX_SAMPLES,
        overwrite=True,
):
    """
    The quality metrics of a cube (imaging, postprocess) or derived
    map (see compute_cube_quality_metrics,
    compute_postprocess_quality_metrics,
    compute_derived_quality_metrics), as one ECSV table: one row per
    statistics set (name; for derived maps also channel, -1 for the
    '2d' set), the compute_statistics values as columns (masked where
    the original has no such key), the scalar metrics, files and
    sampling in the metadata. No PNG.

    fov_file (derived masks) is the derived cube the mask was made
    from; it gives the field of view of mask_coverage (#64).

    The sums are sums of pixel values; their unit, BUNIT of the
    input, is in the metadata ('bunit').

    Returns:
        str: The table file.
    """

    table_file = check_existing_qa_table(outfile_root=outfile_root, overwrite=overwrite)
    if table_file is None:
        return (None)

    if infile is None or not os.path.isfile(infile):
        logger.error("Input file not found: " + str(infile))
        return (None)

    def _f(name):
        return (name if name and os.path.isfile(name) else '')

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        meta = {'stage': stage, 'infile': infile,
                'bunit': _bunit(fits.getheader(infile))}
    if stage == 'imaging':
        groups, metrics, info = compute_cube_quality_metrics(
            infile=infile, residual_file=_f(residual_file), mask_file=_f(mask_file),
            pb_file=_f(pb_file), noise_file=_f(noise_file), max_samples=max_samples)
        meta.update({'residual_file': _f(residual_file), 'mask_file': _f(mask_file),
                     'pb_file': _f(pb_file), 'noise_file': _f(noise_file)})
    elif stage == 'postprocess':
        groups, metrics, info = compute_postprocess_quality_metrics(
            infile=infile, pb_file=_f(pb_file), imaging_file=_f(imaging_file),
            max_samples=max_samples)
        meta.update({'pb_file': _f(pb_file), 'imaging_file': _f(imaging_file)})
    elif stage == 'derived':
        groups, metrics, info = compute_derived_quality_metrics(infile=infile,
                                                                fov_file=fov_file)
        meta['res_tag'] = res_tag
        for key in ('product_type', 'fov_file', 'mask_coverage'):
            if key in info:
                meta[key] = info.pop(key)
    else:
        logger.error("stage %s not recognised" % stage)
        return (None)

    save_quality_metrics(table_file, groups, metrics, info, meta)
    return (table_file)
