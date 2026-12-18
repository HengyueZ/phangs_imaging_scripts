"""utilsQAMS

QA of the input measurement sets (MS): the MS metadata and statistics
(ms_info, issue #53) and four plots: the uv coverage (uv_coverage,
#54), the field coverage (field_coverage, #55), the spectral window
coverage (spw_coverage, #56) and the baseline distribution
(baseline_distribution, #57).

Ported from the PHANGS-ALMA QA pipeline (phangs_alma_qa_pipeline) by
Daizhong Liu:
    modules/measurementset/ms_utils.py    get_ms_info, get_uv_coverage,
                                          calculate_uv_stats
    modules/measurementset/ms_plots.py    plot_uv_coverage,
                                          plot_field_coverage,
                                          plot_spw_coverage,
                                          plot_baseline_distribution
    modules/measurementset/qa_module.py   run_qa (the info and
                                          statistics)

The original's bugs (issues #53-#57) are fixed (#58); each function
says what changed. In short: each spectral window's frequencies come
from its own row; the baselines are those in the data; the uv
coverage uses all cross-correlation rows, in kλ; the field plot shows
the target pointings with the primary beam from λ/D, in arcsec
offsets with cos(Dec); the spectral window plot is scaled to its bars;
the baseline plot is a histogram; a part of the MS that can't be read
fails the checks that need it. Other differences from the original:

- The MS is read with casatools (team decision 2026-12-15, QA_PLAN
  §9), not python-casacore. casatools returns the columns with the row
  as the last axis, python-casacore with the row as the first axis.
  The original code was written for python-casacore, so the tables are
  read through CasacoreOrderTable, which reverses the axes of each
  column, so the code can be compared with the original line for
  line.
- casatools is imported only when an MS is read, so this module
  imports without CASA; the QA handler skips the MS checks when
  casatools is not installed. Only casatools is needed (e.g. installed
  by pip), not the rest of CASA, so it is imported directly, not
  through casaStuff.
- The MS comes from the ms_key (KeyHandler), not from a search of the
  directories, as in the original's looper (core/looper.py
  _find_ms_files: the input MS listed in the ms_key).
- The info and statistics (the original's JSON) are saved as ECSV
  (ms_info.ecsv: one row per antenna, the rest in the metadata), and
  each plot saves the data it shows (ECSV). The baseline distribution
  also saves the baseline lengths, which the original computes but
  does not keep.
- The MS is read once for all checks (MSData), the main table in
  chunks of rows. A plot whose data are missing (no fields, no
  spectral windows, no baselines) is recorded as skipped with the
  reason.

This module is pure Python except for the reader (casatools).
"""

import functools
import logging
import os

import numpy as np

from astropy.table import Table, MaskedColumn

from . import utilsQA

logger = logging.getLogger(__name__)

# Resolution of the MS plots in the original (ms_plots.py savefig dpi)
MS_DPI = 150

# Set by the tests to read fake tables; None reads the MS with
# casatools.table
table_factory = None


##############################################################
# Reader: casatools.table with python-casacore's axis order
##############################################################

class CasacoreOrderTable(object):
    """
    A casatools.table opened read-only, with the part of the
    python-casacore table interface that the original code uses
    (getcol, getkeyword, nrows, close). getcol returns the column with
    the row as the first axis, as python-casacore does: casatools
    returns it with the row as the last axis (e.g. UVW (3, nrow), and
    PHASE_DIR (2, 1, nfield)), so all axes are reversed.
    """

    def __init__(self, path, tb=None):
        # tb: a casatools.table tool (the tests give a fake one)
        if tb is None:
            # casatools itself, not casaStuff, which needs the whole
            # CASA installation (casashell, casatasks, casaplotms):
            # the MS checks only need casatools, e.g. installed by pip
            import casatools
            tb = casatools.table()
        self._tb = tb
        self._tb.open(path, nomodify=True)

    def getcol(self, columnname, startrow=0, nrow=-1):
        # As in python-casacore, the second argument is the first row
        # to read (startrow), and all rows from there are read
        values = self._tb.getcol(columnname, startrow, nrow)
        if isinstance(values, np.ndarray):
            return (values.T)
        return (values)

    def getkeyword(self, keyword):
        return (self._tb.getkeyword(keyword))

    def nrows(self):
        return (self._tb.nrows())

    def close(self):
        self._tb.close()


def _check_casatools():
    """
    True if casatools can be imported (or a test table_factory is
    set). Only casatools is needed, not the rest of CASA.
    """
    if table_factory is not None:
        return (True)
    # Any exception, not only ImportError: casatools can also raise
    # e.g. a RuntimeError from casaconfig (missing measures data) or
    # an OSError (missing shared library) on import, which would stop
    # the whole QA run (review of #70).
    try:
        import casatools  # noqa: F401
    except Exception as e:
        logger.warning("casatools not usable: %r" % (e,))
        return (False)
    return (True)


def table(path, readonly=True, ack=False):
    """
    Open a table, as the original's casacore.tables.table(path,
    readonly=True, ack=False). A subtable keyword value ('Table:
    /path/ANTENNA') is accepted as the path, as python-casacore
    accepts it.
    """
    if isinstance(path, str) and path.startswith('Table: '):
        path = path[len('Table: '):]
    if table_factory is not None:
        return (table_factory(path))
    return (CasacoreOrderTable(path))



##############################################################
# Reading the MS (ms_utils.py, fixed in #58)
##############################################################

# Speed of light (m/s)
C_M_S = 299792458.0

# Primary-beam FWHM = PB_FWHM_FACTOR * wavelength / dish diameter, as
# in the ALMA Technical Handbook
PB_FWHM_FACTOR = 1.13

# Rows of the main table read at a time
CHUNK_ROWS = 2000000

# uv points kept for the uv plot, and the seed of their selection
MAX_UV_POINTS = 100000
UV_SEED = 0


def _baseline_table(rows):
    """Table of the baselines (antenna1, antenna2, name1, name2, length)."""
    names = ('antenna1', 'antenna2', 'name1', 'name2', 'length')
    if len(rows) == 0:
        return (Table(names=names, dtype=(int, int, str, str, float)))
    return (Table(rows=rows, names=names))


def _open_subtable(ms, keyword):
    """
    Open a subtable from its MS keyword. Raises if it can't be opened
    (the caller records the error, #58).
    """
    kw_value = ms.getkeyword(keyword)
    if isinstance(kw_value, (list, tuple)):
        kw_value = kw_value[0]
    if isinstance(kw_value, str):
        return (table(kw_value, readonly=True, ack=False))
    return (kw_value)


def _read_subtable(ms, keyword, read):
    """Open a subtable, give it to read(tb), close it."""
    tb = _open_subtable(ms, keyword)
    try:
        return (read(tb))
    finally:
        tb.close()


def _distance_stats(values):
    """min, max, mean, median, 16th and 84th percentiles of a set of lengths."""
    values = np.asarray(values, dtype=float)
    return ({
        'min': float(values.min()),
        'max': float(values.max()),
        'mean': float(values.mean()),
        'median': float(np.median(values)),
        'percentile_16': float(np.percentile(values, 16)),
        'percentile_84': float(np.percentile(values, 84)),
    })


class _RunningStats(object):
    """Exact count, min, max, mean and std of values seen in chunks."""

    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.min = np.inf
        self.max = -np.inf

    def add(self, values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return
        self.n += values.size
        self.sum += float(np.sum(values))
        self.sumsq += float(np.sum(values**2))
        self.min = min(self.min, float(values.min()))
        self.max = max(self.max, float(values.max()))

    def result(self):
        if self.n == 0:
            return ({})
        mean = self.sum / self.n
        return ({'min': self.min, 'max': self.max, 'mean': mean,
                 'std': float(np.sqrt(max(self.sumsq / self.n - mean**2, 0.0)))})


def _science_spw_ids(info):
    """
    The spectral windows of the observed line or continuum: those in
    the data, without the WVR and the single-channel (square-law
    detector and channel-average) windows; failing that, those in the
    data; failing that, all.
    """
    spws = info['spw']
    in_data = [s for s in spws if s.get('in_data', True)]
    science = [s for s in in_data
               if 'WVR' not in str(s['name']).upper() and s['num_channels'] > 1
               and 'centre_frequency' in s]
    for candidates in (science, in_data, spws):
        candidates = [s for s in candidates if 'centre_frequency' in s]
        if len(candidates) > 0:
            return ([s['id'] for s in candidates])
    return ([])


def read_ms(ms_path, max_points=MAX_UV_POINTS, seed=UV_SEED, chunk_rows=CHUNK_ROWS):
    """
    Read what the MS checks need from a measurement set: the
    subtables (spectral windows, fields, antennas, observations, data
    descriptions, states) and one pass over the main table, in chunks
    of chunk_rows rows. Based on the original get_ms_info and
    get_uv_coverage, with the bugs of #58 fixed:

    - each window's channel frequencies and widths are read from its
      own row (the original read rows i to N-1);
    - the baselines are the antenna pairs in the data (ANTENNA1 !=
      ANTENNA2 of the main table), not every pair of antennas in the
      ANTENNA table;
    - the uv coverage uses every cross-correlation row, with UVW in
      the reader's axis order (the original used the first row only):
      the uv distance statistics are exact over all rows (the median
      from the sample), and the plotted points are a seeded random
      sample of at most max_points rows, in kλ at the centre
      frequency of each row's spectral window;
    - a part that can't be read is recorded in info['read_errors']
      (the original printed a warning), so the checks that need it
      fail with the reason.

    Also from the main table: which spectral windows, fields and
    antennas are in the data, and which fields are targets (STATE
    OBS_MODE with OBSERVE_TARGET; all fields if the MS has no
    states). The primary beam for the field plot is 1.13 λ/D, at the
    median centre frequency of the science windows
    (_science_spw_ids) and the median dish diameter of the antennas
    in the data.

    Returns:
        tuple: (info dict, baseline Table, uv sample dict with 'u',
        'v', 'w' (m) and 'frequency' (Hz) arrays), or ({'error': ...},
        None, None) without casatools.
    """
    if not _check_casatools():
        return ({'error': 'casatools not available'}, None, None)

    if not os.path.isdir(ms_path):
        raise IOError("MS path is not a directory: %s" % ms_path)

    info = {
        'spw': [],
        'fields': [],
        'antennas': [],
        'baselines': {},
        'observations': [],
        'read_errors': {},
    }
    errors = info['read_errors']

    def _try(part, function):
        try:
            function()
        except Exception as e:
            logger.warning("Could not read the %s of %s: %s" % (part, ms_path, str(e)))
            errors[part] = '%s: %s' % (type(e).__name__, str(e))

    ms = table(ms_path, readonly=True, ack=False)

    # Everything from here to ms.close() is in a try/finally, so that
    # an error doesn't leave the table tool (and its lock) open
    # (review of #71).
    try:
        # Spectral windows: each window's own row of CHAN_FREQ and
        # CHAN_WIDTH (#58)

        def _spw(tb):
            names = tb.getcol('NAME')
            num_chans = tb.getcol('NUM_CHAN')
            total_bandwidths = tb.getcol('TOTAL_BANDWIDTH')
            ref_frequencies = tb.getcol('REF_FREQUENCY')
            for i in range(tb.nrows()):
                chan_freq = np.ravel(tb.getcol('CHAN_FREQ', i, 1)).astype(float)
                chan_width = np.abs(np.ravel(tb.getcol('CHAN_WIDTH', i, 1)).astype(float))
                low = float(np.min(chan_freq - chan_width / 2.0))
                high = float(np.max(chan_freq + chan_width / 2.0))
                info['spw'].append({
                    'id': i,
                    'name': str(names[i]),
                    'num_channels': int(num_chans[i]),
                    'total_bandwidth': float(total_bandwidths[i]),
                    'ref_frequency': float(ref_frequencies[i]),
                    'freq_min': low,
                    'freq_max': high,
                    'freq_range': high - low,
                    'centre_frequency': (low + high) / 2.0,
                    'channel_width': float(np.mean(chan_width)),
                })

        _try('spw', lambda: _read_subtable(ms, 'SPECTRAL_WINDOW', _spw))

        # Fields

        def _field(tb):
            field_names = tb.getcol('NAME')
            field_codes = tb.getcol('CODE')
            phase_dirs = tb.getcol('PHASE_DIR')
            for i in range(tb.nrows()):
                phase_dir = np.ravel(phase_dirs[i])
                ra, dec = float(phase_dir[0]), float(phase_dir[1])
                info['fields'].append({
                    'id': i, 'name': str(field_names[i]), 'code': str(field_codes[i]),
                    'ra': ra, 'dec': dec,
                    'ra_deg': float(np.degrees(ra)) % 360.0, 'dec_deg': float(np.degrees(dec)),
                })

        _try('field', lambda: _read_subtable(ms, 'FIELD', _field))

        # Antennas

        positions = {}

        def _antenna(tb):
            ant_names = tb.getcol('NAME')
            ant_stations = tb.getcol('STATION')
            ant_diameters = tb.getcol('DISH_DIAMETER')
            ant_positions = tb.getcol('POSITION')
            for i in range(tb.nrows()):
                diameter = float(ant_diameters[i])
                if diameter >= 11.5:
                    ant_type = '12m'
                elif diameter >= 6.5:
                    ant_type = '7m'
                else:
                    ant_type = 'other'
                info['antennas'].append({'id': i, 'name': str(ant_names[i]),
                                         'station': str(ant_stations[i]),
                                         'diameter': diameter, 'type': ant_type})
                positions[i] = np.asarray(ant_positions[i], dtype=float)
            types = [a['type'] for a in info['antennas']]
            info['antenna_summary'] = {'total': len(types), 'num_12m': types.count('12m'),
                                       'num_7m': types.count('7m')}

        _try('antenna', lambda: _read_subtable(ms, 'ANTENNA', _antenna))

        # Observations

        def _observation(tb):
            observers = tb.getcol('OBSERVER')
            release_dates = tb.getcol('RELEASE_DATE')
            telescope_names = tb.getcol('TELESCOPE_NAME')
            time_ranges = tb.getcol('TIME_RANGE')
            for i in range(tb.nrows()):
                time_range = np.ravel(time_ranges[i])
                info['observations'].append({
                    'id': i, 'observer': str(observers[i]),
                    'release_date': float(release_dates[i]),
                    'telescope_name': str(telescope_names[i]),
                    'start_time': float(time_range[0]), 'end_time': float(time_range[1]),
                    'duration_hours': float((time_range[1] - time_range[0]) / 3600.0),
                })

        _try('observation', lambda: _read_subtable(ms, 'OBSERVATION', _observation))

        # Data descriptions (DATA_DESC_ID -> spectral window) and states
        # (STATE_ID -> target or not)

        ddid_spw = []
        _try('data_description', lambda: ddid_spw.extend(
            int(s) for s in _read_subtable(ms, 'DATA_DESCRIPTION',
                                           lambda tb: tb.getcol('SPECTRAL_WINDOW_ID'))))

        target_states = []

        def _state(tb):
            if tb.nrows() == 0:
                return
            modes = tb.getcol('OBS_MODE')
            target_states.extend(i for i, mode in enumerate(modes) if 'OBSERVE_TARGET' in str(mode))

        _try('state', lambda: _read_subtable(ms, 'STATE', _state))

        # Frequency of each data description (NaN if unknown)
        spw_freq = {s['id']: s['centre_frequency'] for s in info['spw']}
        ddid_freq = np.array([spw_freq.get(spw, np.nan) for spw in ddid_spw] + [np.nan])

        # One pass over the main table

        scan = {}

        def _main():
            nrow = int(ms.nrows())
            rng = np.random.default_rng(seed)
            # Rows drawn for the uv sample, twice as many as kept, since
            # the autocorrelations among them are dropped
            sample_rows = np.sort(rng.choice(nrow, size=min(nrow, 2 * max_points), replace=False))
            pairs, ddids, fields, targets = set(), set(), set(), set()
            uv_m, uv_kl = _RunningStats(), _RunningStats()
            n_auto = 0
            sample = {'u': [], 'v': [], 'w': [], 'frequency': []}
            for start in range(0, nrow, chunk_rows):
                n = min(chunk_rows, nrow - start)
                a1 = np.asarray(ms.getcol('ANTENNA1', start, n)).astype(np.int64)
                a2 = np.asarray(ms.getcol('ANTENNA2', start, n)).astype(np.int64)
                ddid = np.asarray(ms.getcol('DATA_DESC_ID', start, n)).astype(np.int64)
                field = np.asarray(ms.getcol('FIELD_ID', start, n)).astype(np.int64)
                state = np.asarray(ms.getcol('STATE_ID', start, n)).astype(np.int64)
                # Row first (CasacoreOrderTable): (n, 3)
                uvw = np.asarray(ms.getcol('UVW', start, n), dtype=float)

                cross = a1 != a2
                n_auto += int(np.sum(~cross))
                pairs.update(np.unique(a1[cross] * 100000 + a2[cross]).tolist())
                ddids.update(np.unique(ddid).tolist())
                fields.update(np.unique(field).tolist())
                if len(target_states) > 0:
                    targets.update(np.unique(field[np.isin(state, target_states)]).tolist())

                freq = ddid_freq[np.where((ddid >= 0) & (ddid < len(ddid_spw)), ddid, -1)]
                dist = np.hypot(uvw[cross, 0], uvw[cross, 1])
                uv_m.add(dist)
                uv_kl.add(dist * freq[cross] / C_M_S / 1e3)

                local = sample_rows[(sample_rows >= start) & (sample_rows < start + n)] - start
                local = local[cross[local]]
                sample['u'].append(uvw[local, 0])
                sample['v'].append(uvw[local, 1])
                sample['w'].append(uvw[local, 2])
                sample['frequency'].append(freq[local])

            sample = {k: np.concatenate(v) if len(v) > 0 else np.zeros(0) for k, v in sample.items()}
            if sample['u'].size > max_points:
                keep = np.sort(rng.choice(sample['u'].size, size=max_points, replace=False))
                sample = {k: v[keep] for k, v in sample.items()}
            scan.update(nrow=nrow, pairs=sorted(pairs), ddids=ddids, fields=fields,
                        targets=targets, uv_m=uv_m.result(), uv_kl=uv_kl.result(),
                        n_cross=uv_m.n, n_auto=n_auto, sample=sample)

        _try('main', _main)
        # The row count from the scan of the main table; ask the table
        # only if the scan failed
        if 'nrow' in scan:
            info['num_rows'] = int(scan['nrow'])
        else:
            _try('num_rows', lambda: info.update(num_rows=int(ms.nrows())))
    finally:
        ms.close()

    # What is in the data

    main_ok = 'main' not in errors
    spw_in_data = set(ddid_spw[d] for d in scan.get('ddids', []) if 0 <= d < len(ddid_spw))
    for s in info['spw']:
        s['in_data'] = (s['id'] in spw_in_data) if main_ok and 'data_description' not in errors \
            else True
    all_target = len(target_states) == 0
    for f in info['fields']:
        f['in_data'] = (f['id'] in scan['fields']) if main_ok else True
        f['target'] = f['in_data'] and (all_target or not main_ok or f['id'] in scan['targets'])

    pairs = [(p // 100000, p % 100000) for p in scan.get('pairs', [])]
    ants_in_data = set(a for pair in pairs for a in pair)
    for a in info['antennas']:
        a['in_data'] = (a['id'] in ants_in_data) if main_ok else True

    # Baselines in the data, with lengths from the antenna positions

    baseline_rows = []
    if main_ok and 'antenna' not in errors:
        names = {a['id']: a['name'] for a in info['antennas']}
        for i, j in pairs:
            if i in positions and j in positions:
                length = float(np.sqrt(np.sum((positions[i] - positions[j])**2)))
                baseline_rows.append((int(i), int(j), names[i], names[j], length))
        if len(baseline_rows) > 0:
            info['baselines'] = dict(num_baselines=len(baseline_rows),
                                     **_distance_stats([r[4] for r in baseline_rows]))

    # uv coverage

    sample = scan.get('sample', {'u': np.zeros(0), 'v': np.zeros(0), 'w': np.zeros(0),
                                 'frequency': np.zeros(0)})
    if main_ok:
        dist_kl = np.hypot(sample['u'], sample['v']) * sample['frequency'] / C_M_S / 1e3
        dist_m = np.hypot(sample['u'], sample['v'])
        uv_m, uv_kl = dict(scan['uv_m']), dict(scan['uv_kl'])
        if dist_m.size > 0:
            uv_m['median'] = float(np.median(dist_m))
        if np.any(np.isfinite(dist_kl)):
            uv_kl['median'] = float(np.nanmedian(dist_kl))
        info['uv_coverage'] = {
            'num_rows': scan['nrow'],
            'num_cross_rows': scan['n_cross'],
            'num_auto_rows': scan['n_auto'],
            'num_points': int(sample['u'].size),
            'seed': seed,
            'uv_distance_m': uv_m,
            'uv_distance_klambda': uv_kl,
        }

    # Primary beam for the field plot: 1.13 lambda / D

    science = _science_spw_ids(info)
    diameters = [a['diameter'] for a in info['antennas'] if a.get('in_data', True)] or \
        [a['diameter'] for a in info['antennas']]
    # A dish diameter or frequency of 0 or NaN (seen in some simulated
    # or concatenated MS) gives no primary beam, so only the field
    # plot, which needs it, fails; before, the ZeroDivisionError
    # failed all five checks (review of #71).
    if len(science) > 0 and len(diameters) > 0:
        freq = float(np.median([s['centre_frequency'] for s in info['spw'] if s['id'] in science]))
        diameter = float(np.median(diameters))
        if np.isfinite(freq) and freq > 0 and np.isfinite(diameter) and diameter > 0:
            fwhm = PB_FWHM_FACTOR * (C_M_S / freq) / diameter
            info['primary_beam'] = {
                'frequency_hz': freq, 'dish_diameter_m': diameter, 'spw_ids': science,
                'fwhm_arcsec': float(np.degrees(fwhm) * 3600.0),
                'radius_arcsec': float(np.degrees(fwhm) * 3600.0 / 2.0),
            }
        else:
            logger.warning("No primary beam for %s: centre frequency %s Hz, dish diameter %s m"
                           % (ms_path, freq, diameter))

    return (info, _baseline_table(baseline_rows), sample)


def get_ms_info(ms_path, return_baseline_table=False):
    """
    The MS metadata of read_ms (the original get_ms_info, fixed in
    #58). With return_baseline_table, (info, baseline Table).
    """
    info, baselines, _ = read_ms(ms_path)
    if return_baseline_table:
        return (info, baselines)
    return (info)


##############################################################
# The MS, read once for all checks
##############################################################

class MSData(object):
    """
    The metadata, baselines and uv sample of one MS (read_ms), read
    on first use and shared by the MS checks.
    """

    def __init__(self, infile):
        self.infile = infile
        self._info = None
        self._baseline_table = None
        self._uv_sample = None
        self._error = None

    @property
    def file_name(self):
        return (os.path.basename(self.infile.rstrip('/')))

    @property
    def file_name_prefix(self):
        """The original's prefix of the plot names and titles: {MS name}_ms."""
        return ('%s_ms' % os.path.splitext(self.file_name)[0])

    def _read(self):
        # A read that raised is not repeated by the next check: the
        # exception is kept and raised again (review of #71)
        if self._error is not None:
            raise self._error
        if self._info is None:
            try:
                self._info, self._baseline_table, self._uv_sample = read_ms(self.infile)
            except Exception as e:
                self._error = e
                raise
        if 'error' in self._info:
            raise RuntimeError("Could not read MS %s: %s" % (self.infile, self._info['error']))

    @property
    def info(self):
        self._read()
        return (self._info)

    @property
    def baseline_table(self):
        self._read()
        return (self._baseline_table)

    @property
    def uv_sample(self):
        self._read()
        return (self._uv_sample)

    def require(self, parts):
        """
        Raise if a part of the MS that a check needs couldn't be read
        (#58: recorded as failed with the reason, not just printed).
        """
        errors = self.info['read_errors']
        failed = [part for part in parts if part in errors]
        if len(failed) > 0:
            raise RuntimeError("Could not read the " + "; ".join(
                '%s (%s)' % (part, errors[part]) for part in failed) + " of " + self.infile)


def _get_ms_data(infile, ms_data):
    if ms_data is None:
        if infile is None:
            raise ValueError("Need an MS (infile) or its MSData.")
        ms_data = MSData(infile)
    return (ms_data)


def _plain(value):
    """numpy scalars and arrays in nested dicts and lists as Python types (for the ECSV metadata)."""
    if isinstance(value, dict):
        return ({str(k): _plain(v) for k, v in value.items()})
    if isinstance(value, (list, tuple, set)):
        return ([_plain(v) for v in value])
    if isinstance(value, np.ndarray):
        return (_plain(value.tolist()))
    if isinstance(value, np.generic):
        return (value.item())
    return (value)


##############################################################
# Info and statistics (qa_module.py run_qa)
##############################################################

def get_ms_qa_info(ms_data):
    """
    The 'info' and 'stats' of the original run_qa (its JSON file,
    without 'plots' and the file paths), from the fixed reader (#58).

    Returns:
        tuple: (info, stats) dicts.
    """
    ms_info = ms_data.info

    info = {'file_name': ms_data.file_name}
    info['spectral_windows'] = ms_info['spw']
    info['num_spw'] = len(ms_info['spw'])
    info['fields'] = ms_info['fields']
    info['num_fields'] = len(ms_info['fields'])
    info['antennas'] = ms_info['antennas']
    info['antenna_summary'] = ms_info.get('antenna_summary', {})
    info['baselines'] = ms_info.get('baselines', {})
    info['num_baselines'] = info['baselines'].get('num_baselines', 0)
    info['num_rows'] = ms_info.get('num_rows', 0)
    info['observations'] = ms_info['observations']
    info['read_errors'] = ms_info['read_errors']

    stats = {}
    stats['uv_coverage'] = ms_info.get('uv_coverage', {})
    stats['baselines'] = ms_info.get('baselines', {})
    stats['antennas'] = ms_info.get('antenna_summary', {})
    stats['primary_beam'] = ms_info.get('primary_beam', {})
    stats['spectral_windows'] = {
        'num_spw': len(ms_info['spw']),
        'spw_info': [{
            'name': spw['name'],
            'num_channels': spw['num_channels'],
            'in_data': spw['in_data'],
            'total_bandwidth_ghz': spw['total_bandwidth'] / 1e9,
            'channel_width_hz': spw['channel_width'],
            'freq_range_ghz': [spw['freq_min'] / 1e9, spw['freq_max'] / 1e9],
        } for spw in ms_info['spw']],
    }

    return (info, stats)


def _close_figures_on_error(function):
    """
    Close the figures a plot function opened if it raises before
    saving, so that a failed check doesn't leak a figure over a long
    loop_qa run (review of #71).
    """
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        import matplotlib.pyplot as plt
        before = set(plt.get_fignums())
        try:
            return (function(*args, **kwargs))
        except BaseException:
            for num in set(plt.get_fignums()) - before:
                plt.close(num)
            raise
    return (wrapper)


def write_ms_info(infile=None, outfile_root=None, stage='ms', overwrite=True, ms_data=None):
    """
    QA check ms_info (#53): the MS info and statistics of the
    original's JSON as one ECSV, {outfile_root}.ecsv, with one row per
    antenna (id, name, station, diameter, type, in_data) and
    everything else in the metadata ('info' without the antennas, and
    'stats'). No plot, as in the original. If part of the MS couldn't
    be read, the table is written and the check then fails with the
    reason (#58).

    Returns:
        str: The ECSV file name.
    """
    ms_data = _get_ms_data(infile, ms_data)
    table_file = outfile_root + '.ecsv'
    if os.path.isfile(table_file) and not overwrite:
        raise utilsQA.QACheckSkipped("output exists: " + table_file +
                                     " (use overwrite=True to remake it)")

    info, stats = get_ms_qa_info(ms_data)

    antennas = info.pop('antennas')
    names = ('id', 'name', 'station', 'diameter', 'type', 'in_data')
    if len(antennas) == 0:
        tab = Table(names=names, dtype=(int, str, str, float, str, bool))
    else:
        tab = Table(rows=[(int(ant['id']), str(ant['name']), str(ant['station']),
                           float(ant['diameter']), ant['type'], bool(ant['in_data']))
                          for ant in antennas],
                    names=names)
    tab['diameter'].unit = 'm'

    tab.meta['stage'] = stage
    tab.meta['ms'] = ms_data.infile
    tab.meta['info'] = _plain(info)
    tab.meta['stats'] = _plain(stats)

    outdir = os.path.dirname(table_file)
    if outdir != '' and not os.path.isdir(outdir):
        os.makedirs(outdir)
    tab.write(table_file, format='ascii.ecsv', overwrite=True)
    logger.info("Wrote QA table: " + table_file)

    ms_data.require(list(info['read_errors']))

    return (table_file)


##############################################################
# Plots (ms_plots.py, fixed in #58)
##############################################################

@_close_figures_on_error
def plot_uv_coverage(infile=None, outfile_root=None, stage='ms', overwrite=True, ms_data=None):
    """
    QA check uv_coverage (#54): the uv points (blue) and their
    conjugates (red) in kλ, with the number of points and the largest
    and smallest uv distance.

    Fixed (#58): all cross-correlation rows (the original plotted the
    three values of the first row), a seeded sample of at most
    MAX_UV_POINTS of them; in kλ at the centre frequency of each row's
    spectral window (the original divided metres by 1e3 and labelled
    it kλ). The numbers in the box are over all cross-correlation rows.

    The ECSV has the plotted points (u, v, w in m, frequency, u and v
    in kλ) and the uv statistics in the metadata.

    Returns:
        str: The PNG file name.
    """
    import matplotlib.pyplot as plt

    ms_data = _get_ms_data(infile, ms_data)
    utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)

    ms_data.require(['main', 'spw', 'data_description'])
    uv_stats = ms_data.info['uv_coverage']
    sample = ms_data.uv_sample
    if uv_stats['num_cross_rows'] == 0:
        raise utilsQA.QACheckSkipped("no cross-correlation rows in the MS")

    # No cross-correlation row with a valid frequency (e.g. a
    # DATA_DESC_ID pointing to a spectral window that wasn't read):
    # fail with the reason, not a KeyError (review of #71)
    kl = uv_stats['uv_distance_klambda']
    if 'max' not in kl:
        raise RuntimeError("no uv points with a valid frequency in " + ms_data.infile)

    u_kl = sample['u'] * sample['frequency'] / C_M_S / 1e3
    v_kl = sample['v'] * sample['frequency'] / C_M_S / 1e3

    title = 'UV Coverage - %s' % ms_data.file_name_prefix

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.scatter(u_kl, v_kl, s=0.5, alpha=0.5, c='blue', label='UV points')
    ax.scatter(-u_kl, -v_kl, s=0.5, alpha=0.3, c='red', label='Conjugate points')

    ax.set_xlabel('U (kλ)')
    ax.set_ylabel('V (kλ)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    ax.legend(loc='upper right', fontsize=8)

    stats_text = 'Points shown: %d of %d\n' % (uv_stats['num_points'], uv_stats['num_cross_rows'])
    stats_text += 'UV max: %.1f kλ\n' % kl['max']
    stats_text += 'UV min: %.1f kλ' % kl['min']

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=props)

    fig.tight_layout()

    tab = Table()
    for key in ['u', 'v', 'w']:
        tab[key] = np.asarray(sample[key], dtype=float)
        tab[key].unit = 'm'
    tab['frequency'] = np.asarray(sample['frequency'], dtype=float)
    tab['frequency'].unit = 'Hz'
    tab['u_klambda'] = u_kl
    tab['v_klambda'] = v_kl
    tab.meta['stage'] = stage
    tab.meta['ms'] = ms_data.infile
    tab.meta['title'] = title
    tab.meta['uv_coverage'] = _plain(uv_stats)

    if not utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=tab, dpi=MS_DPI):
        return (None)
    return (outfile_root + '.png')


@_close_figures_on_error
def plot_field_coverage(infile=None, outfile_root=None, stage='ms', overwrite=True, ms_data=None):
    """
    QA check field_coverage (#55): the pointings of the target fields,
    a circle of the primary-beam radius (half the FWHM) around each
    phase centre, as offsets from their mean centre.

    Fixed (#58): the radius is 1.13 λ/D / 2 (read_ms 'primary_beam':
    frequency of the science windows, dish diameter of the antennas
    in the data), not a fixed 60 arcsec; offsets in arcsec with
    ΔRA × cos(Dec), RA increasing to the left; only the target fields
    (STATE OBSERVE_TARGET), so the calibrators don't set the scale,
    and no legend entry per field. The box gives the target names,
    the number of fields shown and left out, the centre, and the
    primary beam.

    The ECSV has one row per field (id, name, code, ra and dec in
    degrees, the offsets, in_data, target, plotted) and the primary
    beam and centre in the metadata.

    Returns:
        str: The PNG file name.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    ms_data = _get_ms_data(infile, ms_data)
    utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)

    ms_data.require(['field', 'spw', 'antenna'])
    fields = ms_data.info['fields']
    if len(fields) == 0:
        raise utilsQA.QACheckSkipped("no fields in the MS")
    beam = ms_data.info.get('primary_beam')
    if not beam:
        raise RuntimeError("no frequency or dish diameter for the primary beam")

    plotted = [f for f in fields if f['target']]
    if len(plotted) == 0:
        plotted = [f for f in fields if f['in_data']] or fields
    plotted_ids = set(f['id'] for f in plotted)

    # Mean centre of the plotted fields (RA as a mean direction)
    ra_rad = np.array([f['ra'] for f in plotted])
    dec_rad = np.array([f['dec'] for f in plotted])
    ra0 = np.arctan2(np.mean(np.sin(ra_rad)), np.mean(np.cos(ra_rad)))
    dec0 = float(np.mean(dec_rad))

    def _offsets(f):
        dra = (f['ra'] - ra0 + np.pi) % (2 * np.pi) - np.pi
        return (float(np.degrees(dra * np.cos(dec0)) * 3600.0),
                float(np.degrees(f['dec'] - dec0) * 3600.0))

    offsets = [_offsets(f) for f in fields]
    radius = beam['radius_arcsec']

    title = 'Field Coverage - %s' % ms_data.file_name_prefix

    fig, ax = plt.subplots(figsize=(10, 10))

    xs, ys = [], []
    for f, (dx, dy) in zip(fields, offsets):
        if f['id'] not in plotted_ids:
            continue
        ax.add_patch(Circle((dx, dy), radius, facecolor='C0', alpha=0.15,
                            edgecolor='C0', linewidth=1))
        xs.append(dx)
        ys.append(dy)
    ax.plot(xs, ys, '+', color='k', markersize=6)

    # Limits: patches don't rescale the axes
    half = max(np.ptp(xs), np.ptp(ys)) / 2.0 + 1.2 * radius
    xc, yc = (max(xs) + min(xs)) / 2.0, (max(ys) + min(ys)) / 2.0
    ax.set_xlim(xc + half, xc - half)
    ax.set_ylim(yc - half, yc + half)
    ax.set_aspect('equal')

    ax.set_xlabel('ΔRA (arcsec)')
    ax.set_ylabel('ΔDec (arcsec)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    target_names = sorted(set(f['name'] for f in plotted))
    centre_ra = float(np.degrees(ra0)) % 360.0
    centre_dec = float(np.degrees(dec0))
    n_other = len(fields) - len(plotted)
    stats_text = '%s\n' % ', '.join(target_names)
    stats_text += 'Fields shown: %d (%d not shown: calibrators or not in the data)\n' % (
        len(plotted), n_other)
    stats_text += 'Centre: RA %.5f, Dec %.5f deg\n' % (centre_ra, centre_dec)
    stats_text += 'Circles: PB radius %.1f" (FWHM 1.13 λ/D, %.1f GHz, D = %.1f m)' % (
        radius, beam['frequency_hz'] / 1e9, beam['dish_diameter_m'])
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=props)

    fig.tight_layout()

    tab = Table()
    tab['id'] = [int(f['id']) for f in fields]
    tab['name'] = [str(f['name']) for f in fields]
    tab['code'] = [str(f['code']) for f in fields]
    tab['ra_deg'] = [float(f['ra_deg']) for f in fields]
    tab['dec_deg'] = [float(f['dec_deg']) for f in fields]
    tab['ra_deg'].unit = 'deg'
    tab['dec_deg'].unit = 'deg'
    tab['dra_arcsec'] = [o[0] for o in offsets]
    tab['ddec_arcsec'] = [o[1] for o in offsets]
    tab['dra_arcsec'].unit = 'arcsec'
    tab['ddec_arcsec'].unit = 'arcsec'
    tab['in_data'] = [bool(f['in_data']) for f in fields]
    tab['target'] = [bool(f['target']) for f in fields]
    tab['plotted'] = [f['id'] in plotted_ids for f in fields]
    tab.meta['stage'] = stage
    tab.meta['ms'] = ms_data.infile
    tab.meta['title'] = title
    tab.meta['primary_beam'] = _plain(beam)
    tab.meta['ra_center_deg'] = centre_ra
    tab.meta['dec_center_deg'] = centre_dec

    if not utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=tab, dpi=MS_DPI):
        return (None)
    return (outfile_root + '.png')


@_close_figures_on_error
def plot_spw_coverage(infile=None, outfile_root=None, stage='ms', overwrite=True, ms_data=None):
    """
    QA check spw_coverage (#56): one bar per spectral window in the
    data, from its lowest to its highest channel edge, labelled with
    the id, name, number of channels and bandwidth.

    Fixed (#58): each window's own frequencies (the original used
    those of windows i to N-1, and 0 when they couldn't be read); the
    axes are scaled to the bars (the original's patches left the plot
    empty); the bandwidth is TOTAL_BANDWIDTH; the labels are on the y
    axis, not in a legend taller than the plot, and the figure grows
    with the number of windows; windows not in the data are left out
    (listed in the ECSV).

    The ECSV has one row per window: the values read, in_data and
    plotted.

    Returns:
        str: The PNG file name.
    """
    import matplotlib.pyplot as plt

    ms_data = _get_ms_data(infile, ms_data)
    utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)

    ms_data.require(['spw'])
    spw_list = ms_data.info['spw']
    if len(spw_list) == 0:
        raise utilsQA.QACheckSkipped("no spectral windows in the MS")
    plotted = [s for s in spw_list if s['in_data']] or spw_list
    plotted_ids = set(s['id'] for s in plotted)

    title = 'Spectral Window Coverage - %s' % ms_data.file_name_prefix

    height = max(3.0, 1.5 + 0.25 * len(plotted))
    fig, ax = plt.subplots(figsize=(12, height))

    y = np.arange(len(plotted))
    colors = plt.cm.viridis(np.linspace(0, 1, len(plotted)))
    ax.barh(y, [(s['freq_max'] - s['freq_min']) / 1e9 for s in plotted], height=0.6,
            left=[s['freq_min'] / 1e9 for s in plotted], color=colors, alpha=0.7,
            edgecolor='black', linewidth=1)

    ax.set_yticks(y)
    ax.set_yticklabels(['%d %s (%d ch, %.3f GHz)' % (s['id'], s['name'], s['num_channels'],
                                                    s['total_bandwidth'] / 1e9)
                        for s in plotted], fontsize=7)
    ax.set_ylim(len(plotted) - 0.5, -0.5)
    ax.set_xlabel('Frequency (GHz)')
    ax.set_ylabel('Spectral window')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='x')

    fig.tight_layout()

    tab = Table()
    tab['id'] = [int(s['id']) for s in spw_list]
    tab['name'] = [str(s['name']) for s in spw_list]
    tab['num_channels'] = [int(s['num_channels']) for s in spw_list]
    for key in ['total_bandwidth', 'ref_frequency', 'freq_min', 'freq_max', 'freq_range',
                'centre_frequency', 'channel_width']:
        tab[key] = [float(s[key]) for s in spw_list]
        tab[key].unit = 'Hz'
    tab['in_data'] = [bool(s['in_data']) for s in spw_list]
    tab['plotted'] = [s['id'] in plotted_ids for s in spw_list]
    tab.meta['stage'] = stage
    tab.meta['ms'] = ms_data.infile
    tab.meta['title'] = title

    if not utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=tab, dpi=MS_DPI):
        return (None)
    return (outfile_root + '.png')


@_close_figures_on_error
def plot_baseline_distribution(infile=None, outfile_root=None, stage='ms', overwrite=True,
                               ms_data=None):
    """
    QA check baseline_distribution (#57): a histogram of the baseline
    lengths, with the 16th, 50th and 84th percentiles and the mean,
    and a box with the numbers.

    Fixed (#58): the baselines are the antenna pairs in the data (the
    original took every pair of antennas in the ANTENNA table); a
    histogram instead of a line from the shortest to the longest
    baseline; the median is given once (the original also had an
    identical percentile_50).

    The ECSV has one row per baseline (antenna pair, names, length)
    and the statistics in the metadata.

    Returns:
        str: The PNG file name.
    """
    import matplotlib.pyplot as plt

    ms_data = _get_ms_data(infile, ms_data)
    utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)

    ms_data.require(['main', 'antenna'])
    stats = ms_data.info.get('baselines', {})
    if not stats:
        raise utilsQA.QACheckSkipped("no baselines (no cross-correlations in the MS)")
    lengths = np.asarray(ms_data.baseline_table['length'], dtype=float)

    title = 'Baseline Distribution - %s' % ms_data.file_name_prefix

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(lengths, bins='auto', color='C0', alpha=0.7, edgecolor='black', linewidth=0.5,
            label='Baselines')
    ax.axvline(stats['percentile_16'], color='g', linestyle='--', label='16th percentile')
    ax.axvline(stats['median'], color='r', linestyle='-', label='Median')
    ax.axvline(stats['percentile_84'], color='g', linestyle=':', label='84th percentile')
    ax.axvline(stats['mean'], color='k', linestyle='-.', label='Mean')

    stats_text = 'Num baselines: %d\n' % stats['num_baselines']
    stats_text += 'Min: %.1f m\n' % stats['min']
    stats_text += 'Max: %.1f m\n' % stats['max']
    stats_text += 'Median: %.1f m\n' % stats['median']
    stats_text += 'Mean: %.1f m\n' % stats['mean']
    stats_text += '16th: %.1f m\n' % stats['percentile_16']
    stats_text += '84th: %.1f m' % stats['percentile_84']

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.98, 0.95, stats_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='right', bbox=props)

    ax.set_xlabel('Baseline length (m)')
    ax.set_ylabel('Number of baselines')
    ax.set_title(title)
    ax.set_xlim(0, stats['max'] * 1.1)
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    tab = ms_data.baseline_table.copy()
    tab['length'].unit = 'm'
    tab.meta['stage'] = stage
    tab.meta['ms'] = ms_data.infile
    tab.meta['title'] = title
    tab.meta['baselines'] = _plain(stats)

    if not utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=tab, dpi=MS_DPI):
        return (None)
    return (outfile_root + '.png')
