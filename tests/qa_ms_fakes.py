"""Fake measurement sets for the MS QA tests (no CASA needed).

An MS is a dict: {'MAIN': {column: values}, 'SPECTRAL_WINDOW': {...}, ...}
with every column in python-casacore's order (row first). Array columns
whose rows differ in shape are lists of arrays.

FakeCasatoolsTool behaves like casatools.table (row as the last axis);
FakeCasacoreTable like python-casacore's table (row first), so the same
MS can be read by the port and by the original code.
"""

import os

import numpy as np

SUBTABLES = ['SPECTRAL_WINDOW', 'FIELD', 'ANTENNA', 'OBSERVATION']


def make_fake_ms(nrow=50, same_nchan=True, seed=1):
    """A small MS: 3 spectral windows, 3 fields, 5 antennas (4 x 12m, 1 x 7m), 1 observation."""

    rng = np.random.default_rng(seed)
    nchans = [4, 4, 4] if same_nchan else [4, 8, 4]
    chan_freq, chan_width = [], []
    for ispw, nchan in enumerate(nchans):
        start = 230.0e9 + ispw * 2.0e9
        chan_freq.append(start + np.arange(nchan) * 1.0e6)
        chan_width.append(np.full(nchan, 1.0e6))
    if same_nchan:
        chan_freq = np.array(chan_freq)
        chan_width = np.array(chan_width)

    ra0, dec0 = np.radians(41.58), np.radians(-30.27)
    phase_dir = np.array([[[ra0 + 1e-4 * k, dec0 - 5e-5 * k]] for k in range(3)])  # (nfield, 1, 2)

    positions = np.array([[2225061.0, -5440057.0, -2481681.0]]) + rng.normal(0, 200, (5, 3))

    return {
        'MAIN': {'UVW': rng.normal(0, 300.0, (nrow, 3))},
        'SPECTRAL_WINDOW': {
            'NAME': ['SPW_%d' % k for k in range(3)],
            'NUM_CHAN': np.array(nchans, dtype=np.int32),
            'TOTAL_BANDWIDTH': np.array([n * 1.0e6 for n in nchans]),
            'REF_FREQUENCY': np.array([230.0e9 + k * 2.0e9 for k in range(3)]),
            'CHAN_FREQ': chan_freq,
            'CHAN_WIDTH': chan_width,
        },
        'FIELD': {
            'NAME': ['NGC1097_%d' % k for k in range(3)],
            'CODE': ['none'] * 3,
            'PHASE_DIR': phase_dir,
        },
        'ANTENNA': {
            'NAME': ['DA%02d' % k for k in range(4)] + ['CM01'],
            'STATION': ['A%03d' % k for k in range(5)],
            'DISH_DIAMETER': np.array([12.0] * 4 + [7.0]),
            'POSITION': positions,
        },
        'OBSERVATION': {
            'OBSERVER': ['someone'],
            'RELEASE_DATE': np.array([5.0e9]),
            'TELESCOPE_NAME': ['ALMA'],
            'TIME_RANGE': np.array([[5.0e9, 5.0e9 + 7200.0]]),
        },
    }


def write_fake_ms_dir(path):
    """The MS directory (the readers check that it exists)."""
    os.makedirs(path, exist_ok=True)
    return path


def _split(path, ms_root):
    """(MS root, table name) of a path: the MS itself is 'MAIN'."""
    path = path.rstrip('/')
    if path == ms_root.rstrip('/'):
        return 'MAIN'
    return os.path.basename(path)


def _rows(values, startrow, nrow):
    """Rows startrow ... of a column (row first)."""
    stop = None if nrow is None or nrow < 0 else startrow + nrow
    return values[startrow:stop]


class FakeCasatoolsTool(object):
    """casatools.table: getcol returns arrays with the row as the last axis."""

    def __init__(self, ms, ms_root):
        self._ms = ms
        self._ms_root = ms_root
        self._name = None

    def open(self, path, nomodify=True):
        self._name = _split(path, self._ms_root)
        if self._name not in self._ms:
            raise RuntimeError('Table %s does not exist' % path)

    def getcol(self, columnname, startrow=0, nrow=-1, rowincr=1):
        values = _rows(self._ms[self._name][columnname], startrow, nrow)
        if isinstance(values, list) and len(values) > 0 and isinstance(values[0], np.ndarray):
            if len(set(v.shape for v in values)) > 1:
                raise RuntimeError('TableProxy::getColumn: column %s has no fixed shape' % columnname)
            values = np.array(values)
        values = np.array(values)
        return values.T

    def getkeyword(self, keyword):
        return 'Table: ' + os.path.join(self._ms_root.rstrip('/'), keyword)

    def nrows(self):
        column = list(self._ms[self._name].values())[0]
        return len(column)

    def close(self):
        self._name = None


class FakeCasacoreTable(object):
    """python-casacore table(path, readonly=True, ack=False): row first, strings as lists."""

    def __init__(self, ms, ms_root, path):
        if isinstance(path, str) and path.startswith('Table: '):
            path = path[len('Table: '):]
        self._ms = ms
        self._ms_root = ms_root
        self._name = _split(path, ms_root)

    def getcol(self, columnname, startrow=0, nrow=-1, rowincr=1):
        values = _rows(self._ms[self._name][columnname], startrow, nrow)
        if isinstance(values, list):
            if len(values) > 0 and isinstance(values[0], np.ndarray):
                if len(set(v.shape for v in values)) > 1:
                    raise RuntimeError('Table DataManager error: column %s has no fixed shape'
                                       % columnname)
                return np.array(values)
            return list(values)
        return np.array(values)

    def getkeyword(self, keyword):
        return 'Table: ' + os.path.join(self._ms_root.rstrip('/'), keyword)

    def nrows(self):
        column = list(self._ms[self._name].values())[0]
        return len(column)

    def close(self):
        pass


def casatools_factory(ms, ms_root):
    """utilsQAMS.table_factory reading the fake MS through CasacoreOrderTable."""
    from phangsPipeline import utilsQAMS

    def factory(path):
        return utilsQAMS.CasacoreOrderTable(path, tb=FakeCasatoolsTool(ms, ms_root))
    return factory


def casacore_table(ms, ms_root):
    """A replacement for casacore.tables.table reading the fake MS."""

    def table(path, readonly=True, ack=False):
        return FakeCasacoreTable(ms, ms_root, path)
    return table
