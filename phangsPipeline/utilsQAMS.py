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

The values and plots are those of the original, bugs included (QA_PLAN
§3 rule 9; listed in issues #53-#57, fixed in #58). Differences:

- The MS is read with casatools (team decision 2026-12-15, QA_PLAN
  §9), not python-casacore. casatools returns the columns with the row
  as the last axis, python-casacore with the row as the first axis.
  The original code was written for python-casacore, so the tables are
  read through CasacoreOrderTable, which reverses the axes of each
  column: the ported code is then the original line for line, and its
  results (including the three-point uv coverage, bug 1 of #53) are
  those the original gives.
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
- The MS is read once for all checks (MSData). A plot whose data are
  missing (no fields, no spectral windows, no baselines) is recorded
  as skipped with the reason, and an MS or a uv coverage that can't be
  read as failed, instead of a printed warning (bug 5 of #53, the
  warnings of the subtables are kept).

This module is pure Python except for the reader (casatools).
"""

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
# MS metadata and uv coverage (ms_utils.py)
##############################################################

def _baseline_table(rows):
    """Table of the baselines (antenna1, antenna2, name1, name2, length)."""
    names = ('antenna1', 'antenna2', 'name1', 'name2', 'length')
    if len(rows) == 0:
        return (Table(names=names, dtype=(int, int, str, str, float)))
    return (Table(rows=rows, names=names))


def _open_subtable(ms, keyword):
    """
    Open a subtable from MS keyword (original _open_subtable).
    """
    try:
        kw_value = ms.getkeyword(keyword)

        # Handle different return types
        if isinstance(kw_value, (list, tuple)):
            table_path = kw_value[0]
        else:
            table_path = kw_value

        # If it's a string (table path), open the table
        if isinstance(table_path, str):
            return (table(table_path, readonly=True, ack=False))
        else:
            # If it's already a table object, return it
            return (table_path)
    except Exception as e:
        logger.warning("Could not open subtable %s: %s" % (keyword, str(e)))
        return (None)


def get_ms_info(ms_path, return_baseline_table=False):
    """
    Basic information of a measurement set (original get_ms_info, bugs
    kept: the frequency range of window i is computed over windows i
    to N-1, bug 2 of #53; the baselines are all pairs of antennas in
    the ANTENNA table, bug 4).

    Args:
        ms_path (str): Path to the MS directory.
        return_baseline_table (bool, optional): Also return the
            baseline lengths (antenna pairs and length), which the
            original computes but doesn't keep. Defaults to False.

    Returns:
        dict: The MS metadata, as in the original ('spw', 'fields',
        'antennas', 'antenna_summary', 'baselines', 'observations',
        'num_rows'), or {'error': ...} without casatools. With
        return_baseline_table, (info, Table).
    """
    baseline_rows = []

    def _result(info):
        if return_baseline_table:
            return (info, _baseline_table(baseline_rows))
        return (info)

    if not _check_casatools():
        return (_result({'error': 'casatools not available'}))

    if not os.path.isdir(ms_path):
        raise IOError("MS path is not a directory: %s" % ms_path)

    info = {
        'spw': [],
        'fields': [],
        'antennas': [],
        'baselines': {},
        'observations': []
    }

    # Open the main table
    ms = table(ms_path, readonly=True, ack=False)

    # Get spectral window info
    spw_subtable = _open_subtable(ms, 'SPECTRAL_WINDOW')
    if spw_subtable is not None:
        try:
            names = spw_subtable.getcol('NAME')
            num_chans = spw_subtable.getcol('NUM_CHAN')
            total_bandwidths = spw_subtable.getcol('TOTAL_BANDWIDTH')
            ref_frequencies = spw_subtable.getcol('REF_FREQUENCY')

            for i in range(spw_subtable.nrows()):
                spw_info = {
                    'id': i,
                    'name': names[i],
                    'num_channels': int(num_chans[i]),
                    'total_bandwidth': float(total_bandwidths[i]),
                    'ref_frequency': float(ref_frequencies[i]),
                }

                # Channel frequencies: the second argument is the
                # first row, so rows i to N-1 are read (bug kept)
                try:
                    chan_freq = spw_subtable.getcol('CHAN_FREQ', i)
                    chan_width = spw_subtable.getcol('CHAN_WIDTH', i)

                    if isinstance(chan_freq, np.ndarray):
                        spw_info['freq_min'] = float(chan_freq.min())
                        spw_info['freq_max'] = float(chan_freq.max())
                        spw_info['freq_range'] = spw_info['freq_max'] - spw_info['freq_min']

                    if isinstance(chan_width, np.ndarray):
                        spw_info['channel_width'] = float(np.mean(chan_width))
                    else:
                        spw_info['channel_width'] = float(chan_width)
                except Exception:
                    pass  # Skip if channel info not available (bug kept)

                info['spw'].append(spw_info)

            spw_subtable.close()
        except Exception as e:
            logger.warning("Could not extract spw info: %s" % str(e))

    # Get field info
    field_subtable = _open_subtable(ms, 'FIELD')
    if field_subtable is not None:
        try:
            field_names = field_subtable.getcol('NAME')
            field_codes = field_subtable.getcol('CODE')
            phase_dirs = field_subtable.getcol('PHASE_DIR')

            for i in range(field_subtable.nrows()):
                field_info = {
                    'id': i,
                    'name': field_names[i],
                    'code': field_codes[i]
                }

                # Get phase direction
                phase_dir = phase_dirs[i]
                if isinstance(phase_dir, np.ndarray):
                    # PHASE_DIR has shape (1, 2) for each field
                    if phase_dir.ndim == 2 and phase_dir.shape[0] == 1:
                        field_info['ra'] = float(phase_dir[0, 0])  # radians
                        field_info['dec'] = float(phase_dir[0, 1])  # radians
                    else:
                        field_info['ra'] = float(phase_dir[0])
                        field_info['dec'] = float(phase_dir[1])
                    # Convert to degrees
                    field_info['ra_deg'] = np.degrees(field_info['ra'])
                    field_info['dec_deg'] = np.degrees(field_info['dec'])

                info['fields'].append(field_info)

            field_subtable.close()
        except Exception as e:
            logger.warning("Could not extract field info: %s" % str(e))

    # Get antenna info
    antenna_subtable = _open_subtable(ms, 'ANTENNA')
    if antenna_subtable is not None:
        try:
            num_12m = 0
            num_7m = 0

            ant_names = antenna_subtable.getcol('NAME')
            ant_stations = antenna_subtable.getcol('STATION')
            ant_diameters = antenna_subtable.getcol('DISH_DIAMETER')
            ant_positions = antenna_subtable.getcol('POSITION')

            for i in range(antenna_subtable.nrows()):
                antenna_info = {
                    'id': i,
                    'name': ant_names[i],
                    'station': ant_stations[i]
                }

                diameter = float(ant_diameters[i])
                antenna_info['diameter'] = diameter

                if diameter >= 11.5:  # 12m antennas (allow some tolerance)
                    num_12m += 1
                    antenna_info['type'] = '12m'
                elif diameter >= 6.5:  # 7m antennas
                    num_7m += 1
                    antenna_info['type'] = '7m'
                else:
                    antenna_info['type'] = 'other'

                info['antennas'].append(antenna_info)

            info['antenna_summary'] = {
                'total': len(info['antennas']),
                'num_12m': num_12m,
                'num_7m': num_7m
            }

            # Baseline lengths between all pairs of antennas in the
            # ANTENNA table (bug kept)
            baseline_lengths = []

            for i in range(len(info['antennas'])):
                for j in range(i + 1, len(info['antennas'])):
                    pos_i = ant_positions[i]
                    pos_j = ant_positions[j]

                    baseline_length = np.sqrt(np.sum((pos_i - pos_j)**2))
                    baseline_lengths.append(baseline_length)
                    baseline_rows.append((i, j, str(ant_names[i]), str(ant_names[j]),
                                          float(baseline_length)))

            if len(baseline_lengths) > 0:
                baseline_lengths = np.array(baseline_lengths)
                info['baselines'] = {
                    'num_baselines': len(baseline_lengths),
                    'min': float(baseline_lengths.min()),
                    'max': float(baseline_lengths.max()),
                    'mean': float(baseline_lengths.mean()),
                    'median': float(np.median(baseline_lengths)),
                    'percentile_16': float(np.percentile(baseline_lengths, 16)),
                    'percentile_50': float(np.percentile(baseline_lengths, 50)),
                    'percentile_84': float(np.percentile(baseline_lengths, 84))
                }

            antenna_subtable.close()
        except Exception as e:
            logger.warning("Could not extract antenna info: %s" % str(e))

    # Get observation info
    obs_subtable = _open_subtable(ms, 'OBSERVATION')
    if obs_subtable is not None:
        try:
            observers = obs_subtable.getcol('OBSERVER')
            release_dates = obs_subtable.getcol('RELEASE_DATE')
            telescope_names = obs_subtable.getcol('TELESCOPE_NAME')
            time_ranges = obs_subtable.getcol('TIME_RANGE')

            for i in range(obs_subtable.nrows()):
                obs_info = {
                    'id': i,
                    'observer': observers[i],
                    'release_date': release_dates[i],
                    'telescope_name': telescope_names[i]
                }

                time_range = time_ranges[i]
                if isinstance(time_range, np.ndarray):
                    obs_info['start_time'] = float(time_range[0])
                    obs_info['end_time'] = float(time_range[1])
                    obs_info['duration_hours'] = float((time_range[1] - time_range[0]) / 3600.0)

                info['observations'].append(obs_info)

            obs_subtable.close()
        except Exception as e:
            logger.warning("Could not extract observation info: %s" % str(e))

    # Get number of rows
    info['num_rows'] = ms.nrows()

    ms.close()

    return (_result(info))


def get_uv_coverage(ms_path, max_points=100000):
    """
    uv coordinates of a measurement set (original get_uv_coverage).

    Bugs kept: the UVW column is read with the row as the first axis
    (as python-casacore returns it) but used as (3, nrow), so 'u', 'v'
    and 'w' are the (u, v, w) of the first, second and third rows and
    num_points is 3 (bug 1 of #53); the subsample, never used then, is
    not seeded (bug 3).

    Returns:
        dict: 'u', 'v', 'w', 'num_points', 'uv_distance',
        'uv_distance_max', 'uv_distance_min', or {'error': ...}.
    """
    if not _check_casatools():
        return ({'error': 'casatools not available'})

    ms = table(ms_path, readonly=True, ack=False)

    try:
        uvw = ms.getcol('UVW')

        # Subsample if too many points
        if uvw.shape[1] > max_points:
            indices = np.random.choice(uvw.shape[1], max_points, replace=False)
            uvw = uvw[:, indices]

        result = {
            'u': uvw[0, :].tolist(),
            'v': uvw[1, :].tolist(),
            'w': uvw[2, :].tolist(),
            'num_points': uvw.shape[1]
        }

        # Calculate UV distance
        uv_distance = np.sqrt(uvw[0, :]**2 + uvw[1, :]**2)
        result['uv_distance'] = uv_distance.tolist()
        result['uv_distance_max'] = float(np.max(uv_distance))
        result['uv_distance_min'] = float(np.min(uv_distance))

    except Exception as e:
        logger.warning("Could not extract UV coverage: %s" % str(e))
        result = {'error': str(e)}

    ms.close()
    return (result)


def calculate_uv_stats(uv_coverage):
    """
    uv distance statistics (original calculate_uv_stats).
    """
    if 'error' in uv_coverage:
        return (uv_coverage)

    uv_distance = np.array(uv_coverage['uv_distance'])

    stats = {
        'uv_distance': {
            'min': float(np.min(uv_distance)),
            'max': float(np.max(uv_distance)),
            'mean': float(np.mean(uv_distance)),
            'median': float(np.median(uv_distance)),
            'std': float(np.std(uv_distance))
        },
        'num_points': uv_coverage['num_points']
    }

    return (stats)


##############################################################
# The MS, read once for all checks
##############################################################

class MSData(object):
    """
    The metadata and uv coverage of one MS, read on first use and
    shared by the MS checks (the original reads the MS once per
    run_qa, too).
    """

    def __init__(self, infile):
        self.infile = infile
        self._info = None
        self._baseline_table = None
        self._uv_coverage = None

    @property
    def file_name(self):
        return (os.path.basename(self.infile.rstrip('/')))

    @property
    def file_name_prefix(self):
        """The original's prefix of the plot names and titles: {MS name}_ms."""
        return ('%s_ms' % os.path.splitext(self.file_name)[0])

    def _read_info(self):
        if self._info is None:
            self._info, self._baseline_table = get_ms_info(self.infile, return_baseline_table=True)
        if 'error' in self._info:
            raise RuntimeError("Could not read MS %s: %s" % (self.infile, self._info['error']))

    @property
    def info(self):
        self._read_info()
        return (self._info)

    @property
    def baseline_table(self):
        self._read_info()
        return (self._baseline_table)

    @property
    def uv_coverage(self):
        if self._uv_coverage is None:
            self._uv_coverage = get_uv_coverage(self.infile)
        return (self._uv_coverage)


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
    if isinstance(value, (list, tuple)):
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
    The 'info' and 'stats' of the original run_qa, which it writes to
    the JSON file (without 'plots' and the file paths).

    Returns:
        tuple: (info, stats) dicts.
    """
    ms_info = ms_data.info
    uv_coverage = ms_data.uv_coverage

    info = {'file_name': ms_data.file_name}

    info['spectral_windows'] = ms_info.get('spw', [])
    info['num_spw'] = len(ms_info.get('spw', []))

    info['fields'] = ms_info.get('fields', [])
    info['num_fields'] = len(ms_info.get('fields', []))

    info['antennas'] = ms_info.get('antennas', [])
    info['antenna_summary'] = ms_info.get('antenna_summary', {})

    baselines_info = ms_info.get('baselines', {})
    if isinstance(baselines_info, dict):
        info['baselines'] = baselines_info
        info['num_baselines'] = baselines_info.get('num_baselines', 0)
    else:
        info['baselines'] = {}
        info['num_baselines'] = 0

    info['num_rows'] = ms_info.get('num_rows', 0)
    info['observations'] = ms_info.get('observations', [])

    stats = {}
    stats['uv_coverage'] = calculate_uv_stats(uv_coverage)
    if 'baselines' in ms_info:
        stats['baselines'] = ms_info['baselines']
    if 'antenna_summary' in ms_info:
        stats['antennas'] = ms_info['antenna_summary']
    stats['spectral_windows'] = {
        'num_spw': len(ms_info.get('spw', [])),
        'spw_info': []
    }
    for spw in ms_info.get('spw', []):
        spw_stat = {
            'name': spw.get('name', ''),
            'num_channels': spw.get('num_channels', 0),
            'total_bandwidth_ghz': spw.get('total_bandwidth', 0) / 1e9,
            'channel_width_hz': spw.get('channel_width', 0),
            'freq_range_ghz': [
                spw.get('freq_min', 0) / 1e9,
                spw.get('freq_max', 0) / 1e9
            ]
        }
        stats['spectral_windows']['spw_info'].append(spw_stat)

    return (info, stats)


def write_ms_info(infile=None, outfile_root=None, stage='ms', overwrite=True, ms_data=None):
    """
    QA check ms_info (#53): the MS info and statistics of the
    original's JSON as one ECSV, {outfile_root}.ecsv, with one row per
    antenna (id, name, station, diameter, type) and everything else in
    the metadata ('info' without the antennas, and 'stats'). No plot,
    as in the original.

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
    names = ('id', 'name', 'station', 'diameter', 'type')
    if len(antennas) == 0:
        tab = Table(names=names, dtype=(int, str, str, float, str))
    else:
        tab = Table(rows=[(int(ant['id']), str(ant['name']), str(ant['station']),
                           float(ant['diameter']), ant['type']) for ant in antennas],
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

    return (table_file)


##############################################################
# Plots (ms_plots.py)
##############################################################

def plot_uv_coverage(infile=None, outfile_root=None, stage='ms', overwrite=True, ms_data=None):
    """
    QA check uv_coverage (#54), original plot_uv_coverage: the uv
    points (blue) and their conjugates (red), with the number of
    points and the largest and smallest uv distance.

    Bugs kept: three points only (bug 1 of #53); the axes say kλ but
    the values are UVW / 1e3, i.e. km.

    The ECSV has the plotted u, v (in m, before the division by 1e3),
    w and uv_distance, and the statistics in the metadata.

    Returns:
        str: The PNG file name.
    """
    import matplotlib.pyplot as plt

    ms_data = _get_ms_data(infile, ms_data)
    utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)

    uv_coverage = ms_data.uv_coverage
    if 'error' in uv_coverage:
        raise RuntimeError("Could not read the uv coverage: %s" % uv_coverage['error'])

    title = 'UV Coverage - %s' % ms_data.file_name_prefix

    fig, ax = plt.subplots(figsize=(10, 10))

    u = np.array(uv_coverage['u'])
    v = np.array(uv_coverage['v'])

    # Convert to kilo-lambda (in fact km, bug kept)
    u_km = u / 1e3
    v_km = v / 1e3

    ax.scatter(u_km, v_km, s=0.5, alpha=0.5, c='blue', label='UV points')
    ax.scatter(-u_km, -v_km, s=0.5, alpha=0.3, c='red', label='Conjugate points')

    ax.set_xlabel('U (kλ)')
    ax.set_ylabel('V (kλ)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    ax.legend(loc='upper right', fontsize=8)

    stats_text = 'Num points: %d\n' % uv_coverage['num_points']
    stats_text += 'UV max: %.1f kλ\n' % (uv_coverage['uv_distance_max'] / 1e3)
    stats_text += 'UV min: %.1f kλ' % (uv_coverage['uv_distance_min'] / 1e3)

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=props)

    fig.tight_layout()

    tab = Table()
    tab['u'] = np.array(uv_coverage['u'], dtype=float)
    tab['v'] = np.array(uv_coverage['v'], dtype=float)
    tab['w'] = np.array(uv_coverage['w'], dtype=float)
    tab['uv_distance'] = np.array(uv_coverage['uv_distance'], dtype=float)
    for col in tab.colnames:
        tab[col].unit = 'm'
    tab.meta['stage'] = stage
    tab.meta['ms'] = ms_data.infile
    tab.meta['title'] = title
    tab.meta['num_points'] = int(uv_coverage['num_points'])
    tab.meta['uv_distance_max'] = float(uv_coverage['uv_distance_max'])
    tab.meta['uv_distance_min'] = float(uv_coverage['uv_distance_min'])
    tab.meta['uv_stats'] = _plain(calculate_uv_stats(uv_coverage))

    if not utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=tab, dpi=MS_DPI):
        return (None)
    return (outfile_root + '.png')


def plot_field_coverage(infile=None, outfile_root=None, stage='ms', overwrite=True, ms_data=None):
    """
    QA check field_coverage (#55), original plot_field_coverage: a
    circle of radius 60 arcsec around each field's phase centre, and a
    marker at the centre, both in the legend.

    Bugs kept: the fixed 60 arcsec radius (QA_PLAN §10); RA and Dec
    in degrees on equal axes, without cos(Dec), RA increasing to the
    right; two legend entries per field.

    The ECSV has one row per field (id, name, code, ra and dec in
    radians, ra_deg and dec_deg as plotted), and the radius and the
    mean centre in the metadata.

    Returns:
        str: The PNG file name.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    ms_data = _get_ms_data(infile, ms_data)
    utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)

    fields = ms_data.info.get('fields', [])
    if len(fields) == 0:
        raise utilsQA.QACheckSkipped("no fields in the MS")

    title = 'Field Coverage - %s' % ms_data.file_name_prefix

    fig, ax = plt.subplots(figsize=(10, 10))

    ras = [f.get('ra_deg', 0) for f in fields]
    decs = [f.get('dec_deg', 0) for f in fields]
    ra_center = np.mean(ras)
    dec_center = np.mean(decs)

    # Fixed 60 arcsec radius (bug kept)
    primary_beam_arcsec = 60.0
    primary_beam_deg = primary_beam_arcsec / 3600.0

    plotted_ra, plotted_dec = [], []
    for i, field in enumerate(fields):
        ra = field.get('ra_deg', ra_center)
        dec = field.get('dec_deg', dec_center)
        name = field.get('name', 'Field %d' % i)
        plotted_ra.append(ra)
        plotted_dec.append(dec)

        circle = Circle((ra, dec), primary_beam_deg,
                        alpha=0.3, label=name, linewidth=2)
        ax.add_patch(circle)

        ax.plot(ra, dec, 'o', markersize=8, label='%s (center)' % name)

    ax.set_xlabel('RA (deg)')
    ax.set_ylabel('Dec (deg)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8)

    ax.set_aspect('equal')

    fig.tight_layout()

    def _col(key, dtype):
        values = [f.get(key) for f in fields]
        mask = [v is None for v in values]
        filled = [(0 if dtype is float else '') if v is None else v for v in values]
        return (MaskedColumn(np.array(filled, dtype=dtype), name=key, mask=mask))

    tab = Table()
    tab['id'] = [int(f['id']) for f in fields]
    tab['name'] = [str(f['name']) for f in fields]
    tab['code'] = [str(f['code']) for f in fields]
    tab['ra'] = _col('ra', float)
    tab['dec'] = _col('dec', float)
    tab['ra'].unit = 'rad'
    tab['dec'].unit = 'rad'
    tab['ra_deg_plotted'] = np.array(plotted_ra, dtype=float)
    tab['dec_deg_plotted'] = np.array(plotted_dec, dtype=float)
    tab['ra_deg_plotted'].unit = 'deg'
    tab['dec_deg_plotted'].unit = 'deg'
    tab.meta['stage'] = stage
    tab.meta['ms'] = ms_data.infile
    tab.meta['title'] = title
    tab.meta['radius_deg'] = primary_beam_deg
    tab.meta['ra_center_deg'] = float(ra_center)
    tab.meta['dec_center_deg'] = float(dec_center)

    if not utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=tab, dpi=MS_DPI):
        return (None)
    return (outfile_root + '.png')


def plot_spw_coverage(infile=None, outfile_root=None, stage='ms', overwrite=True, ms_data=None):
    """
    QA check spw_coverage (#56), original plot_spw_coverage: one bar
    per spectral window from freq_min to freq_max, labelled with the
    name, the number of channels and freq_max - freq_min.

    Bugs kept: the frequency range of window i is that of windows i to
    N-1 (bug 2 of #53), and a window without it is drawn from 0 GHz;
    the bandwidth in the label is freq_max - freq_min.

    The ECSV has one row per window: the values read (masked where the
    original has none) and the plotted freq_min_ghz, freq_max_ghz and
    bandwidth_ghz.

    Returns:
        str: The PNG file name.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    ms_data = _get_ms_data(infile, ms_data)
    utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)

    spw_list = ms_data.info.get('spw', [])
    if len(spw_list) == 0:
        raise utilsQA.QACheckSkipped("no spectral windows in the MS")

    title = 'Spectral Window Coverage - %s' % ms_data.file_name_prefix

    fig, ax = plt.subplots(figsize=(12, 6))

    freq_min_ghz = [spw.get('freq_min', 0) / 1e9 for spw in spw_list]
    freq_max_ghz = [spw.get('freq_max', 0) / 1e9 for spw in spw_list]

    y_positions = np.arange(len(spw_list))
    height = 0.6

    colors = plt.cm.viridis(np.linspace(0, 1, len(spw_list)))

    bandwidths = []
    for i, (freq_min, freq_max, y, color) in enumerate(zip(freq_min_ghz, freq_max_ghz,
                                                            y_positions, colors)):
        spw_name = spw_list[i].get('name', 'SPW %d' % i)
        num_chan = spw_list[i].get('num_channels', 'N/A')
        bandwidth = (freq_max - freq_min)
        bandwidths.append(bandwidth)

        x = [freq_min, freq_max, freq_max, freq_min]
        y_poly = [y - height / 2, y - height / 2, y + height / 2, y + height / 2]
        polygon = Polygon(list(zip(x, y_poly)),
                          facecolor=color, alpha=0.7,
                          edgecolor='black', linewidth=1,
                          label='%s\n%d ch, %.2f GHz' % (spw_name, num_chan, bandwidth))
        ax.add_patch(polygon)

    ax.set_xlabel('Frequency (GHz)')
    ax.set_ylabel('Spectral Window')
    ax.set_title(title)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([spw.get('name', 'SPW %d' % i) for i, spw in enumerate(spw_list)])
    ax.grid(True, alpha=0.3, axis='x')
    ax.legend(loc='best', fontsize=8)

    fig.tight_layout()

    def _col(key):
        values = [spw.get(key) for spw in spw_list]
        mask = [v is None for v in values]
        filled = [np.nan if v is None else v for v in values]
        return (MaskedColumn(np.array(filled, dtype=float), name=key, mask=mask))

    tab = Table()
    tab['id'] = [int(spw['id']) for spw in spw_list]
    tab['name'] = [str(spw['name']) for spw in spw_list]
    tab['num_channels'] = [int(spw['num_channels']) for spw in spw_list]
    for key in ['total_bandwidth', 'ref_frequency', 'freq_min', 'freq_max', 'freq_range',
                'channel_width']:
        tab[key] = _col(key)
        tab[key].unit = 'Hz'
    tab['freq_min_ghz'] = np.array(freq_min_ghz, dtype=float)
    tab['freq_max_ghz'] = np.array(freq_max_ghz, dtype=float)
    tab['bandwidth_ghz'] = np.array(bandwidths, dtype=float)
    for key in ['freq_min_ghz', 'freq_max_ghz', 'bandwidth_ghz']:
        tab[key].unit = 'GHz'
    tab.meta['stage'] = stage
    tab.meta['ms'] = ms_data.infile
    tab.meta['title'] = title

    if not utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root, table=tab, dpi=MS_DPI):
        return (None)
    return (outfile_root + '.png')


def plot_baseline_distribution(infile=None, outfile_root=None, stage='ms', overwrite=True,
                               ms_data=None):
    """
    QA check baseline_distribution (#57), original
    plot_baseline_distribution: a line from the shortest to the
    longest baseline with markers at the 16th, 50th and 84th
    percentiles and the mean, and a box with the numbers.

    Bugs kept: the baselines are all pairs of antennas in the ANTENNA
    table (bug 4 of #53); median and percentile_50 are the same.

    The ECSV has one row per baseline (antenna pair, names, length,
    which the original doesn't save) and the statistics in the
    metadata.

    Returns:
        str: The PNG file name.
    """
    import matplotlib.pyplot as plt

    ms_data = _get_ms_data(infile, ms_data)
    utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)

    baseline_stats = ms_data.info.get('baselines', {})
    if not baseline_stats or 'error' in baseline_stats:
        raise utilsQA.QACheckSkipped("no baselines (fewer than two antennas in the MS)")

    title = 'Baseline Distribution - %s' % ms_data.file_name_prefix

    fig, ax = plt.subplots(figsize=(10, 6))

    stats = baseline_stats

    y = 0

    ax.plot([stats['min'], stats['max']], [y, y], 'b-', linewidth=3, label='Baseline range')

    ax.plot(stats['percentile_16'], y, 'g|', markersize=20, label='16th percentile')
    ax.plot(stats['median'], y, 'r|', markersize=20, label='Median (50th)')
    ax.plot(stats['percentile_84'], y, 'g|', markersize=20, label='84th percentile')

    ax.plot(stats['mean'], y, 'k^', markersize=10, label='Mean')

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

    ax.set_xlabel('Baseline Length (m)')
    ax.set_title(title)
    ax.set_yticks([])
    ax.set_xlim(0, stats['max'] * 1.1)
    ax.legend(loc='lower right', fontsize=8)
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
