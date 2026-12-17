"""utilsQACubeShow

Statistics core of the "cube_show" QA plots (issue #25): it reads a data
cube and the cubes that go with it (noise, mask, residual, primary
beam), puts them on the grid of the data cube, and computes the
statistics dictionary cstr that the cube_show plots use (#26-#36).

Ported from the PHANGS-ALMA QA pipeline (phangs_alma_qa_pipeline) by
Daizhong Liu, which is itself a Python port of the analysis part of
Annie Hughes' IDL phangs_cube_show.pro:
    diagnostics/robust_stats.py     robust_sigma, idl_percentile, sigfig,
                                    basic_stats, inner_quarter_slices
    diagnostics/cube_show_stats.py  header helpers, regridding, noise
                                    units, CubeShowInputs,
                                    load_cube_show_inputs,
                                    compute_cube_show_stats
robust_sigma follows IDLAstro robust_sigma.pro and idl_percentile
JPBlib percentile.pro.

Differences from the original, decided by the team (QA_PLAN §9,
2026-12-14 and 2026-12-15):

- The cubes are read one channel at a time (utilsQACubePlots.
  open_qa_cube), never in full. The original reads every cube into
  memory (> 90 GB for the NGC 1097 imaging cube). Regridding is done
  per channel with the same interpolation as the original.
- Every per-channel statistic, the totals and peaks, the emission
  range, rms0, the channel-averaged noise map and the min, max, mean,
  sum and ndata of the whole-cube statistics are exact. Only the
  whole-cube median and robust rms (basic_stats) need all values at
  once: their values are collected channel by channel, and above
  max_samples values per set they are decimated deterministically
  (see Sampler). Below the cap, and with max_samples=None, the
  results are those of the original (sums may differ at ~1e-7
  relative, because the summation order differs). The sampling used
  is recorded in cstr['sampling'].
- A missing noise cube or mask doesn't become a full-size placeholder
  cube; the values are the same (NaN noise, empty mask).

Bugs of the original fixed here (issue #37, QA_PLAN §10):

- The inner quarter includes its last column and row, as IDL hextract
  does (the original was one pixel short; inner_quarter_slices).
- The number of histogram bins counts the finite values only (the
  original counts the NaN pixels too; compute_cube_show_histograms).
- The green curve of residshisto is the data cube outside the mask
  ('Signal-free Cube', as in the IDL code), not the residuals.
- A noise cube that can't be converted to the unit of the data cube
  keeps its own unit, recorded in cstr['n1_bunit'] and used by the
  noise plots (the original labels it with the data unit).
- A spectral axis without CUNIT3 takes the FITS default unit of its
  CTYPE3 (Hz for FREQ, m/s for velocity), and an unknown unit gives
  NaN; a FREQ axis without RESTFRQ gives channel indices with a note
  in cstr['notes'] (the original does it silently).
- A cube with the shape of the data cube but a different WCS is still
  used as it is (the original's shortcut), but a note is added.

This module is pure Python and does not require CASA.

Example:
    from phangsPipeline import utilsQACubeShow as qacs

    cstr = qacs.compute_cube_show_stats(
        cube_file='ngc1097_12m+7m+tp_co21_pbcorr_trimmed_k.fits',
        noise_file='ngc1097_12m+7m+tp_co21_noise.fits',
        mask_file='ngc1097_12m+7m+tp_co21_strictmask.fits')
"""

import contextlib
import copy
import logging
import os
import warnings

import numpy as np

from . import utilsQACubePlots

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

C_LIGHT_KMS = 299792.458

# Default cap on the number of values kept per set for the whole-cube
# median and robust rms (QA_PLAN §9, 2026-12-15): 2e7 float32 values,
# 80 MB per set.

DEFAULT_MAX_SAMPLES = 20000000

# Whole-cube percentiles (idl_percentile: percent of the data above)
# used by the plots: the x ranges of the histograms (datahisto [99.5,
# 0.5], datahisto_zoom [90, 10], residshisto max(|p99|, |p1|)) and the
# colour ranges of the cube_show channel maps (c1, r1, n1: [85, 0.5]).

CUBE_PERCENTILES = {'c1': (99.5, 0.5, 90, 10, 85), 'r1': (99, 1, 85, 0.5),
                    'n1': (85, 0.5)}

# Number of value bins of the density spectra (#30)

DENSITY_NBINS = 1000


##############################################################
# Robust statistics (diagnostics/robust_stats.py)
##############################################################

def robust_sigma(in_y, zero=False):
    """
    Robust (outlier-resistant) dispersion estimate, port of IDLAstro
    robust_sigma.pro as in the original package: the median absolute
    deviation as a first estimate, then Tukey's biweight. NaNs are
    ignored.

    Args:
        in_y (array): Input values.
        zero (bool): If True, centre on zero instead of the median.

    Returns:
        float: The robust sigma; 0.0 for a spike (or no finite value),
        -1.0 if fewer than 3 points are inside the biweight window
        ("too weird", as in IDL).
    """
    y = np.asarray(in_y, dtype=np.float64).ravel()
    y = y[np.isfinite(y)]
    if y.size == 0:
        return (0.0)

    eps = 1.0e-20
    c1 = 0.6745
    c2 = 0.80
    c3 = 6.0
    c4 = 5.0
    c_err = -1.0
    min_points = 3

    y0 = 0.0 if zero else np.median(y)

    dy = y - y0
    del_y = np.abs(dy)

    mad = np.median(del_y) / c1
    if mad < eps:
        mad = np.mean(del_y) / c2
    if mad < eps:
        return (0.0)

    u = dy / (c3 * mad)
    uu = u * u

    q = np.where(uu <= 1.0)
    if len(q[0]) < min_points:
        logger.warning("ROBUST_SIGMA: This distribution is TOO WEIRD! Returning %s" % c_err)
        return (c_err)

    numerator = np.sum((y[q] - y0) ** 2.0 * (1.0 - uu[q]) ** 4.0)
    n = y.size
    den1 = np.sum((1.0 - uu[q]) * (1.0 - c4 * uu[q]))
    siggma = n * numerator / (den1 * (den1 - 1.0))

    if siggma > 0:
        return (float(np.sqrt(siggma)))
    return (0.0)


def idl_percentile(array, perc):
    """
    Port of JPBlib percentile.pro as used in phangs_cube_show.pro.
    perc is the percentage of the data *above* the returned value:
    idl_percentile(a, 5) is the conventional 95th percentile. The
    rank is N - floor(N perc / 100) from the bottom (no numpy method
    gives the same rank). NaNs are ignored.

    Args:
        array (array): Input data.
        perc (float): Percentage of the data above the level (0-100).

    Returns:
        float: The value; NaN if there is no finite value.
    """
    sarray = np.asarray(array, dtype=np.float64).ravel()
    sarray = sarray[np.isfinite(sarray)]
    n = sarray.size
    if n == 0:
        return (np.nan)
    sarray = np.sort(sarray)
    x = int(np.clip(n - int(n * (perc / 100.0)), 0, n - 1))
    return (float(sarray[x]))


def sigfig(number, nfig=3, sci=True):
    """
    Compact significant-figure string for the plot legends, like IDL
    sigfig(x, 3, /sci), e.g. '1.23e-2'. '--' for a non-finite value.
    """
    number = float(number)
    if not np.isfinite(number):
        return ('--')
    if sci:
        return (('%.*e' % (nfig - 1, number)).replace('e+0', 'e+').replace('e-0', 'e-'))
    return ('%.*g' % (nfig, number))


def basic_stats(data, robust=True):
    """
    Port of phangs_get_basic_stats.pro (/nan, /rob) as in the original
    package: min, max, mean, median, rms (robust_sigma, or the
    standard deviation if robust is False), sum and ndata of the
    finite values.

    Overlaps with utilsQACubePlots.compute_plane_statistics (same
    numpy calls, std instead of the robust rms): cleanup candidate.
    """
    d = np.asarray(data, dtype=np.float64).ravel()
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        return ({'min': np.nan, 'max': np.nan, 'mean': np.nan,
                 'median': np.nan, 'rms': np.nan, 'sum': np.nan,
                 'ndata': 0})
    rms = robust_sigma(d) if robust else float(np.std(d))
    return ({
        'min': float(np.min(d)),
        'max': float(np.max(d)),
        'mean': float(np.mean(d)),
        'median': float(np.median(d)),
        'rms': rms,
        'sum': float(np.sum(d)),
        'ndata': int(n),
    })


def inner_quarter_slices(shape):
    """
    Slices of the inner quarter of the field of view, as in IDL
    phangs_cube_show.pro (x0 = nx/4, x1 = 3*x0, hextract with x1 and
    y1 included): (all channels, ny//4 : 3*(ny//4) + 1,
    nx//4 : 3*(nx//4) + 1).

    Fixed (issue #37): the original Python excludes x1 and y1, one
    column and one row short of the IDL quarter.

    Args:
        shape (tuple): Cube shape (nchan, ny, nx).

    Returns:
        tuple: (chan_slice, y_slice, x_slice).
    """
    nchan, ny, nx = shape[0], shape[1], shape[2]
    x0 = nx // 4
    x1 = 3 * (nx // 4)
    y0 = ny // 4
    y1 = 3 * (ny // 4)
    return ((slice(0, nchan), slice(y0, y1 + 1), slice(x0, x1 + 1)))


##############################################################
# Header helpers (diagnostics/cube_show_stats.py)
##############################################################

def get_beam_from_header(header):
    """
    (bmaj, bmin, bpa) in degrees from a FITS header. For a CASA
    multi-beam cube (CASAMBM, BEAMS table) the largest-area beam is
    used, read from the file named in the header card _FITSFILE (set
    by load_cube_show_inputs), as in the original. NaN if none.

    Cleanup candidate with issue #8 (per-channel beams; radio_beam
    Beams.largest_beam).
    """
    if 'BMAJ' in header and 'BMIN' in header:
        return ((float(header['BMAJ']), float(header['BMIN']),
                 float(header.get('BPA', 0.0))))
    if 'CASAMBM' in header:
        try:
            from astropy.io import fits
            from astropy import units as u
            beams, bh = fits.getdata(header.get('_FITSFILE', ''), extname='BEAMS',
                                     header=True)
            idx = int(np.argmax(beams['BMAJ'] * beams['BMIN']))
            bmaj = (beams['BMAJ'][idx] * u.Unit(bh['TUNIT1'])).to(u.deg).value
            bmin = (beams['BMIN'][idx] * u.Unit(bh['TUNIT2'])).to(u.deg).value
            bpa = (beams['BPA'][idx] * u.Unit(bh['TUNIT3'])).to(u.deg).value
            return ((bmaj, bmin, bpa))
        except Exception:
            pass
    return ((np.nan, np.nan, np.nan))


def get_pixscale_deg(header, wcs_obj=None):
    """Pixel scale in degrees from the celestial WCS (|CDELT1| if that fails)."""
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales
        if wcs_obj is None:
            from astropy.wcs import WCS
            wcs_obj = WCS(header, naxis=2)
        scales = proj_plane_pixel_scales(wcs_obj.celestial)
        return (float(np.abs(scales[0])))
    except Exception:
        cd = header.get('CDELT1', np.nan)
        return (float(np.abs(cd)))


def get_channel_width_kms(header):
    """
    Channel width in km/s: from a velocity axis (CUNIT3 a velocity
    unit), or from a frequency axis (CUNIT3 a frequency unit)
    converted to a radio velocity width with RESTFRQ (NaN without
    RESTFRQ).

    Fixed (issue #37): the original treats a missing or unknown
    CUNIT3 as Hz. A missing CUNIT3 now takes the FITS default unit of
    CTYPE3 (_spectral_unit); a unit that is neither a velocity nor a
    frequency gives NaN, with a warning.
    """
    from astropy import units as u
    cdelt3 = float(header.get('CDELT3', np.nan))
    cunit3 = _spectral_unit(header)
    # The units of the original, case-insensitive (CASA writes Hz and
    # m/s); others through astropy
    unit = {'m/s': u.m / u.s, 'km/s': u.km / u.s, 'hz': u.Hz, 'khz': u.kHz,
            'mhz': u.MHz, 'ghz': u.GHz}.get(cunit3)
    if unit is None:
        try:
            unit = u.Unit(str(header.get('CUNIT3', '')).strip())
        except Exception:
            unit = None
    if unit is not None and unit.is_equivalent(u.km / u.s):
        return (float(abs(cdelt3 * unit.to(u.km / u.s))))
    if unit is not None and unit.is_equivalent(u.Hz):
        df = cdelt3 * unit.to(u.Hz)
        restfrq = float(header.get('RESTFRQ', np.nan))
        if not np.isfinite(restfrq) or restfrq <= 0 or not np.isfinite(df):
            return (np.nan)
        return (float(abs(df / restfrq * C_LIGHT_KMS)))
    logger.warning("Spectral unit CUNIT3=%r (CTYPE3=%r) is neither a velocity nor a "
                   "frequency; channel width NaN"
                   % (header.get('CUNIT3', ''), header.get('CTYPE3', '')))
    return (np.nan)


def _spectral_unit(header):
    """
    CUNIT3 in lower case; if it is missing, the FITS default unit of
    CTYPE3 (FITS paper III: Hz for FREQ, m/s for VRAD, VOPT, VELO*;
    '' otherwise).
    """
    cunit3 = str(header.get('CUNIT3', '')).strip().lower()
    if cunit3:
        return (cunit3)
    ctype3 = str(header.get('CTYPE3', '')).strip().upper()
    if ctype3.startswith('FREQ'):
        return ('hz')
    if ctype3.startswith(('VRAD', 'VOPT', 'VELO')):
        return ('m/s')
    return ('')


def velocity_axis_note(header):
    """
    The note of get_velocity_axis_kms for a FREQ axis without RESTFRQ
    (velocities are then channel indices), or ''.
    """
    ctype3 = str(header.get('CTYPE3', '')).strip().upper()
    restfrq = float(header.get('RESTFRQ', np.nan))
    if ctype3.startswith('FREQ') and not (np.isfinite(restfrq) and restfrq > 0):
        return ('FREQ axis without RESTFRQ: channel velocities are channel indices')
    return ('')


def get_velocity_axis_kms(header):
    """
    Velocity of each channel in km/s, following IDL make_axes as in
    the original: the radio velocity of a FREQ axis (channel indices
    if there is no RESTFRQ), otherwise the linear third axis in m/s or
    km/s, or through the spectral WCS for other units.

    Fixed (issue #37): a missing CUNIT3 takes the FITS default unit of
    CTYPE3 (the original reads a FREQ axis without CUNIT3 as Hz
    anyway); channel indices for a FREQ axis without RESTFRQ come
    with a warning, and compute_cube_show_stats adds
    velocity_axis_note to cstr['notes'].

    Cleanup candidate (spectral-cube with_spectral_unit, as in
    scCubeRoutines; utilsQACubePlots.get_channel_map_velocities).
    """
    from astropy.wcs import WCS
    nchan = int(header['NAXIS3'])
    ctype3 = str(header.get('CTYPE3', '')).strip().upper()
    crval3 = float(header.get('CRVAL3', 0.0))
    cdelt3 = float(header.get('CDELT3', 0.0))
    crpix3 = float(header.get('CRPIX3', 1.0))
    cunit3 = _spectral_unit(header)

    idx = np.arange(nchan) + 1.0

    if ctype3.startswith('FREQ'):
        hz_per_unit = {'hz': 1.0, 'khz': 1e3, 'mhz': 1e6, 'ghz': 1e9}.get(cunit3, 1.0)
        freqs = (crval3 + cdelt3 * (idx - crpix3)) * hz_per_unit
        restfrq = float(header.get('RESTFRQ', np.nan))
        if not np.isfinite(restfrq) or restfrq <= 0:
            logger.warning(velocity_axis_note(header))
            return (np.arange(nchan, dtype=float))
        return (C_LIGHT_KMS * (1.0 - freqs / restfrq))

    factor = {'m/s': 1e-3, 'km/s': 1.0}.get(cunit3, None)
    if factor is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                w = WCS(header)
            spec = w.spectral
            vals = spec.array_index_to_world(np.arange(nchan))
            try:
                return (np.asarray([v.to('km/s').value for v in vals]))
            except Exception:
                return (np.asarray(vals, dtype=float))
        except Exception:
            factor = 1.0
    return ((crval3 + cdelt3 * (idx - crpix3)) * factor)


def get_casa_version(header):
    """CASA version from ORIGIN or a 'CASA version' HISTORY card, like IDL phangs_check_header."""
    origin = str(header.get('ORIGIN', '')).strip()
    if 'casa' in origin.lower():
        return (origin)
    for card in header.get('HISTORY', []):
        s = str(card)
        if 'CASA version' in s:
            return (s.strip())
    return (origin if origin else 'unknown')


##############################################################
# Grid comparison (diagnostics/cube_show_stats.py)
##############################################################

def _spectral_coords(header):
    """Velocity of each channel (km/s) for comparing spectral axes."""
    try:
        return (get_velocity_axis_kms(header))
    except Exception:
        return (np.arange(int(header['NAXIS3']), dtype=float))


def _same_spectral_axis(h1, h2, rtol=1e-3, atol=0.1):
    """True if both cubes have the same channels (within max(atol, rtol*|v|max) km/s)."""
    v1 = _spectral_coords(h1)
    v2 = _spectral_coords(h2)
    if v1.size != v2.size:
        return (False)
    dv = np.nanmax(np.abs(v1 - v2))
    scale = max(np.nanmax(np.abs(v1)), 1.0)
    return (dv < max(atol, rtol * scale))


def _same_celestial(h1, h2):
    """True if both headers have the same celestial grid (size, reference, pixel size)."""
    try:
        if h1['NAXIS1'] != h2['NAXIS1'] or h1['NAXIS2'] != h2['NAXIS2']:
            return (False)
        for key in ('CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2'):
            if not np.isclose(float(h1.get(key, np.nan)), float(h2.get(key, np.nan)),
                              rtol=1e-6, atol=1e-9):
                return (False)
        for key in ('CDELT1', 'CDELT2'):
            if not np.isclose(float(h1.get(key, np.nan)), float(h2.get(key, np.nan)),
                              rtol=1e-4, atol=0.0):
                return (False)
        return (True)
    except Exception:
        return (False)


##############################################################
# Per-channel regridding
##############################################################

class RegriddedCube(object):
    """
    Channels of a cube on the grid of the data cube, one at a time:
    the per-channel version of regrid_cube_to_reference in the
    original (IDL cube_hastrom), with the same interpolation:

    - a cube with the same array shape as the data cube is used as it
      is (the original's shortcut: it says the clean-mask files have a
      wrong WCS). Its WCS is now compared with the data cube's, and a
      difference is reported in wcs_note (issue #37), but the cube is
      still not regridded: whether such a WCS can be trusted is open;
    - otherwise, if the spectral axes differ, linear interpolation
      along the velocity axis (as scipy interp1d, NaN outside), which
      needs at most two input channels per output channel;
    - then, if the celestial grids differ, scipy.ndimage.
      map_coordinates of each channel at the positions of the data
      cube's pixels (order 0 for the mask, 1 otherwise), NaN outside.

    Use inside a with block: the input file is open while it lasts.

    Args:
        infile (str): Cube to regrid.
        ref_header (Header): Header of the data cube.
        ref_shape (tuple): Shape of the data cube (nchan, ny, nx).
        order (int): Spatial interpolation order.

    Attributes:
        header: Header of the input cube.
        regridded (bool): True if any interpolation is done (the
            original's *_rgd flags).
        wcs_note (str): For a cube of the same shape as the data
            cube, a note if its celestial or spectral axis differs from
            the data cube's; '' otherwise.
    """

    def __init__(self, infile, ref_header, ref_shape, order=1):
        self.infile = infile
        self.ref_header = ref_header
        self.ref_shape = tuple(ref_shape)
        self.order = order
        self._stack = contextlib.ExitStack()
        self._cache = {}

    def __enter__(self):
        self.header, self._data = self._stack.enter_context(
            utilsQACubePlots.open_qa_cube(infile=self.infile))
        self.header = self.header.copy()
        self._plan()
        return (self)

    def __exit__(self, *exc):
        self._cache = {}
        return (self._stack.__exit__(*exc))

    def _plan(self):

        self._same_shape = (tuple(self._data.shape) == self.ref_shape)
        self._spectral = False
        self._spatial = False
        self.wcs_note = ''

        if self._same_shape:
            self.regridded = False
            differs = [name for name, same in (
                ('celestial', _same_celestial(self.header, self.ref_header)),
                ('spectral', _same_spectral_axis(self.header, self.ref_header)))
                if not same]
            if differs:
                self.wcs_note = ('%s: same shape as the data cube but different %s WCS; '
                                 'used as it is, not regridded'
                                 % (os.path.basename(str(self.infile)), ' and '.join(differs)))
                logger.warning(self.wcs_note)
            return

        nz, ny, nx = self.ref_shape
        header = self.header.copy()

        if not _same_spectral_axis(header, self.ref_header):
            v_old = _spectral_coords(header)
            v_new = _spectral_coords(self.ref_header)
            logger.info("   ... spectral interpolation (%d -> %d channels)"
                        % (v_old.size, v_new.size))
            # As scipy.interpolate.interp1d(kind='linear',
            # bounds_error=False, fill_value=nan) on the whole cube:
            # sort x (mergesort), take the interval [x_lo, x_hi] from
            # searchsorted, NaN outside.
            order = np.argsort(v_old, kind='mergesort')
            x = np.asarray(v_old, dtype=float)[order]
            idx = np.clip(np.searchsorted(x, v_new), 1, len(x) - 1)
            lo = idx - 1
            hi = idx
            self._spec_lo = order[lo]
            self._spec_hi = order[hi]
            self._spec_xlo = x[lo]
            self._spec_xhi = x[hi]
            self._spec_xnew = np.asarray(v_new, dtype=float)
            self._spec_out = (v_new < x[0]) | (v_new > x[-1])
            self._spectral = True
            nchan_after = len(v_new)
            for key in ('CRVAL3', 'CDELT3', 'CRPIX3', 'CUNIT3', 'CTYPE3'):
                if key in self.ref_header:
                    header[key] = self.ref_header[key]
            header['NAXIS3'] = nchan_after

        if not _same_celestial(header, self.ref_header):
            from astropy.wcs import WCS
            logger.info("   ... spatial regridding (%dx%d -> %dx%d)"
                        % (self._data.shape[2], self._data.shape[1], nx, ny))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                w_in = WCS(header, naxis=2).celestial
                w_ref = WCS(self.ref_header, naxis=2).celestial
            yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
            ra, dec = w_ref.all_pix2world(xx, yy, 0)
            del xx, yy
            xin, yin = w_in.all_world2pix(ra, dec, 0)
            del ra, dec
            self._good = np.isfinite(xin) & np.isfinite(yin)
            self._all_good = bool(self._good.all())
            self._xin = np.clip(xin, -1, self._data.shape[2])
            self._yin = np.clip(yin, -1, self._data.shape[1])
            self._spatial = True

        self.regridded = self._spectral or self._spatial

    def _input_plane(self, k):
        """Input channel k as float32 (the original casts the cube to float32)."""
        if k not in self._cache:
            if len(self._cache) >= 2:
                self._cache.pop(next(iter(self._cache)))
            self._cache[k] = np.asarray(self._data[k], dtype=np.float32)
        return (self._cache[k])

    def get_plane(self, ichan):
        """Channel ichan of the cube on the data-cube grid (float32)."""

        if self._same_shape:
            return (np.asarray(self._data[ichan], dtype=np.float32))

        if self._spectral:
            if self._spec_out[ichan]:
                plane = np.full(self._data.shape[1:], np.nan, dtype=np.float32)
            else:
                # scipy interp1d on the two neighbouring channels: the
                # same interval and weights as on the whole cube, with
                # the arithmetic of the installed scipy version
                from scipy.interpolate import interp1d
                y_lo = self._input_plane(int(self._spec_lo[ichan]))
                y_hi = self._input_plane(int(self._spec_hi[ichan]))
                f = interp1d([self._spec_xlo[ichan], self._spec_xhi[ichan]],
                             np.stack([y_lo, y_hi]), axis=0, kind='linear',
                             bounds_error=False, fill_value=np.nan,
                             assume_sorted=True)
                plane = f(self._spec_xnew[ichan:ichan + 1])[0].astype(np.float32)
        else:
            plane = self._input_plane(ichan)

        if self._spatial:
            from scipy.ndimage import map_coordinates
            plane = map_coordinates(plane, [self._yin, self._xin], order=self.order,
                                    mode='constant', cval=np.nan)
            if not self._all_good:
                plane = np.where(self._good, plane, np.nan)
            plane = plane.astype(np.float32, copy=False)

        return (plane)


##############################################################
# Noise units
##############################################################

def get_noise_unit_factor(noise_header, cube_header):
    """
    Factor that converts the noise cube to the unit of the data cube,
    as convert_noise_to_cube_unit in the original: a noise cube in K
    and a data cube in Jy/beam are divided by radio_beam
    Beam.jtok(RESTFRQ), with the beam of the data cube. Any other
    mismatch: no conversion, only a note.

    If the conversion fails or isn't possible, the noise stays in its
    own unit, with a note; load_cube_show_inputs then records that unit
    as the noise unit (fixed, issue #37: the original labels the
    unconverted noise with the data unit).

    Returns:
        tuple: (divisor or None, converted, note).
    """
    n_bunit = str(noise_header.get('BUNIT', '')).strip()
    c_bunit = str(cube_header.get('BUNIT', '')).strip()
    if n_bunit == c_bunit:
        return ((None, False, ''))
    if n_bunit.upper().startswith('K') and 'JY' in c_bunit.upper():
        try:
            from radio_beam import Beam
            from astropy import units as u
            bmaj, bmin, bpa = get_beam_from_header(cube_header)
            if not np.isfinite(bmaj) or not np.isfinite(bmin):
                return ((None, False, 'could not convert K -> Jy/beam (no beam)'))
            beam = Beam(major=bmaj * u.deg, minor=bmin * u.deg, pa=bpa * u.deg)
            restfrq = float(cube_header.get('RESTFRQ', np.nan))
            kelvin_per_jybeam = beam.jtok(restfrq * u.Hz).value
            if not np.isfinite(kelvin_per_jybeam) or kelvin_per_jybeam == 0:
                return ((None, False, 'could not convert K -> Jy/beam'))
            return ((kelvin_per_jybeam, True, 'noise cube converted from K to Jy/beam'))
        except Exception as e:
            return ((None, False, 'K -> Jy/beam conversion failed: %s' % str(e)))
    return ((None, False, 'noise cube BUNIT %s not convertible to %s' % (n_bunit, c_bunit)))


##############################################################
# Inputs
##############################################################

class CubeShowInputs(object):
    """
    The cubes of one cube_show analysis, read one channel at a time.
    The port of CubeShowInputs in the original, which holds the full
    arrays; here it holds readers (see load_cube_show_inputs). Use
    inside a with block.

    Attributes:
        header: Header of the data cube (with _FITSFILE if it has no
            BMAJ, for the BEAMS table, as in the original).
        shape (tuple): (nchan, ny, nx) of the data cube.
        files (dict): Files used ('' if missing), keys c1, n1, r1, m1, pb.
        flags (dict): m1_rgd, n1_rgd, r1_rgd (1 if regridded).
        notes (list): Notes, as in the original.
        noise_bunit (str): Unit of the noise values that get_planes
            returns: the data cube's BUNIT if the noise cube has it or
            was converted to it, else the noise cube's own BUNIT.
        has_noise, has_mask, has_residual (bool).
    """

    def __init__(self):
        self.header = None
        self.shape = None
        self.files = {}
        self.flags = {}
        self.notes = []
        self.noise_divisor = None
        self.noise_bunit = ''
        self._stack = contextlib.ExitStack()
        self._c1 = None
        self._n1 = None
        self._m1 = None
        self._r1 = None
        self._pb = None

    def __enter__(self):
        return (self)

    def __exit__(self, *exc):
        return (self._stack.__exit__(*exc))

    @property
    def has_noise(self):
        return (self._n1 is not None)

    @property
    def has_mask(self):
        return (self._m1 is not None)

    @property
    def has_residual(self):
        return (self._r1 is not None)

    def get_planes(self, ichan):
        """
        (c1, n1, m1, r1) planes of channel ichan on the data-cube grid:
        float32 data; noise in the data unit (an all-NaN plane if
        there is no noise cube, like the original's placeholder);
        boolean mask (all False if none); residual or None.
        """
        c1p = np.asarray(self._c1[ichan], dtype=np.float32)
        if self._n1 is not None:
            n1p = self._n1.get_plane(ichan)
            if self.noise_divisor is not None:
                n1p = n1p / self.noise_divisor
        else:
            n1p = np.full(self.shape[1:], np.nan, dtype=np.float32)
        if self._m1 is not None:
            m1p = (self._m1.get_plane(ichan) > 0.5)
        else:
            m1p = np.zeros(self.shape[1:], dtype=bool)
        r1p = self._r1.get_plane(ichan) if self._r1 is not None else None
        return ((c1p, n1p, m1p, r1p))

    def get_pb_plane(self, ichan):
        """
        Primary-beam plane of channel ichan as float32 (as the original's
        driver), or an all-NaN plane if there is no pb cube of the
        shape of the data cube (the pb is never regridded).
        """
        if self._pb is None:
            return (np.full(self.shape[1:], np.nan, dtype=np.float32))
        return (np.array(self._pb[ichan], dtype=np.float32))


def load_cube_show_inputs(cube_file, noise_file='', mask_file='',
                          residual_file='', pb_file=''):
    """
    Open the data cube and the cubes that go with it, on the grid of
    the data cube (port of load_cube_show_inputs; see RegriddedCube).
    Nothing is read in full: use the result in a with block and read
    channels with get_planes.

    As in the original: the mask is regridded with order 0 and read as
    > 0.5; the noise with order 1 and converted to the data unit (see
    get_noise_unit_factor); the residual with order 1; the pb is only
    checked (same shape as the data cube, else ignored) and never
    regridded. A missing noise cube gives the note 'noise cube not
    found; noise diagnostics unavailable'.

    Args:
        cube_file (str): Data cube.
        noise_file, mask_file, residual_file, pb_file (str): The other
            cubes ('' or a missing file if not available).

    Returns:
        CubeShowInputs
    """
    from astropy.io import fits

    inputs = CubeShowInputs()

    try:
        header, c1 = inputs._stack.enter_context(utilsQACubePlots.open_qa_cube(infile=cube_file))
        inputs.header = header.copy()
        if 'BMAJ' not in inputs.header:
            inputs.header['_FITSFILE'] = cube_file
        inputs.shape = tuple(c1.shape)
        inputs._c1 = c1
        inputs.files['c1'] = cube_file
        ref_header = inputs.header
        ref_shape = inputs.shape

        if mask_file and os.path.isfile(mask_file):
            m1 = inputs._stack.enter_context(
                RegriddedCube(mask_file, ref_header, ref_shape, order=0))
            inputs._m1 = m1
            inputs.flags['m1_rgd'] = 1 if m1.regridded else 0
            if m1.wcs_note:
                inputs.notes.append(m1.wcs_note)
            inputs.files['m1'] = mask_file
        else:
            inputs.files['m1'] = ''

        if noise_file and os.path.isfile(noise_file):
            n1 = inputs._stack.enter_context(
                RegriddedCube(noise_file, ref_header, ref_shape, order=1))
            divisor, converted, note = get_noise_unit_factor(n1.header, ref_header)
            if note:
                inputs.notes.append(note)
            inputs.noise_divisor = divisor
            c_bunit = str(ref_header.get('BUNIT', '')).strip()
            n_bunit = str(n1.header.get('BUNIT', '')).strip()
            if converted or n_bunit == c_bunit:
                inputs.noise_bunit = c_bunit
            else:
                inputs.noise_bunit = n_bunit
                inputs.notes.append('noise kept in its own unit %r (data unit %r)'
                                    % (n_bunit, c_bunit))
                logger.warning(inputs.notes[-1])
            inputs._n1 = n1
            inputs.flags['n1_rgd'] = 1 if n1.regridded else 0
            if n1.wcs_note:
                inputs.notes.append(n1.wcs_note)
            inputs.files['n1'] = noise_file
        else:
            inputs.files['n1'] = ''
            inputs.notes.append('noise cube not found; noise diagnostics unavailable')

        if residual_file and os.path.isfile(residual_file):
            r1 = inputs._stack.enter_context(
                RegriddedCube(residual_file, ref_header, ref_shape, order=1))
            inputs._r1 = r1
            inputs.flags['r1_rgd'] = 1 if r1.regridded else 0
            if r1.wcs_note:
                inputs.notes.append(r1.wcs_note)
            inputs.files['r1'] = residual_file
        else:
            inputs.flags['r1_rgd'] = 0
            inputs.files['r1'] = ''

        inputs.files['pb'] = ''
        if pb_file and os.path.isfile(pb_file):
            try:
                pb_header = fits.getheader(pb_file)
                pb_shape = tuple(int(pb_header['NAXIS%d' % k])
                                 for k in range(int(pb_header['NAXIS']), 0, -1))
                if pb_shape != ref_shape:
                    logger.warning("pb cube %s has shape %s != data %s; ignoring pb"
                                   % (pb_file, pb_shape, ref_shape))
                else:
                    _, inputs._pb = inputs._stack.enter_context(
                        utilsQACubePlots.open_qa_cube(infile=pb_file))
                    # Only once it opened (review of #76)
                    inputs.files['pb'] = pb_file
            except Exception as e:
                logger.warning("Could not open pb cube %s: %s" % (pb_file, str(e)))
    except Exception:
        inputs._stack.close()
        raise

    return (inputs)


##############################################################
# Sampling of the whole-cube values
##############################################################

class Sampler(object):
    """
    Collects the finite values of one set (e.g. the whole data cube)
    channel by channel, for basic_stats: min, max, sum and ndata are
    kept exactly; the values themselves (for the median and robust
    rms) are kept exactly up to max_samples, and decimated above it
    (QA_PLAN §9, 2026-12-15).

    Decimation: the k-th finite value seen (k = 0, 1, ...) is kept if
    k is a multiple of the stride. The stride starts at 1; whenever
    more than max_samples values are kept, every second kept value is
    dropped and the stride doubles. So the sample is every stride-th
    value in reading order (channel by channel, row by row):
    deterministic, and exact if the set has at most max_samples
    values. max_samples=None never decimates. The sample is even in
    reading order, not necessarily in space: when the number of
    finite values per row is a multiple of the stride, every row (and
    channel) keeps the same columns. On NGC 1097 this moves the
    sampled median and rms by at most 4e-4 of the rms (review of
    #67).

    Note on the mean: the original's np.mean of the full float64
    array and the sum here (per channel in float64, then added) can
    differ at ~1e-12 relative.
    """

    def __init__(self, max_samples=DEFAULT_MAX_SAMPLES):
        self.max_samples = max_samples
        self.stride = 1
        self.n_seen = 0
        self.sum = 0.0
        self.min = np.inf
        self.max = -np.inf
        self._chunks = []
        self._n_kept = 0

    def add(self, values):
        """Add values (any shape); non-finite values are ignored."""
        v = np.asarray(values).ravel()
        v = v[np.isfinite(v)]
        if v.size == 0:
            return
        v64 = v.astype(np.float64)
        self.sum += float(np.sum(v64))
        self.min = min(self.min, float(np.min(v64)))
        self.max = max(self.max, float(np.max(v64)))
        start = (-self.n_seen) % self.stride
        kept = v[start::self.stride].copy()
        self.n_seen += v.size
        if kept.size:
            self._chunks.append(kept)
            self._n_kept += kept.size
        if self.max_samples is not None:
            while self._n_kept > self.max_samples:
                self._decimate()

    def _decimate(self):
        # Kept values are those with index k % stride == 0, in order;
        # keep every second one (k % (2 stride) == 0).
        allv = np.concatenate(self._chunks) if self._chunks else np.array([], dtype=np.float32)
        allv = allv[::2].copy()
        self._chunks = [allv]
        self._n_kept = allv.size
        self.stride *= 2

    def values(self):
        """The kept values (float32 or the input dtype)."""
        if not self._chunks:
            return (np.array([], dtype=np.float32))
        if len(self._chunks) > 1:
            self._chunks = [np.concatenate(self._chunks)]
        return (self._chunks[0])

    @property
    def exact(self):
        return (self.stride == 1)

    def basic_stats(self):
        """
        basic_stats of the set: min, max, sum and ndata exact, mean =
        sum / ndata, median and rms (robust_sigma) of the kept values.
        """
        if self.n_seen == 0:
            return (basic_stats(np.array([], dtype=float)))
        v = np.asarray(self.values(), dtype=np.float64)
        return ({
            'min': self.min,
            'max': self.max,
            'mean': self.sum / self.n_seen,
            'median': float(np.median(v)),
            'rms': robust_sigma(v),
            'sum': self.sum,
            'ndata': int(self.n_seen),
        })

    def info(self):
        return ({'n_finite': int(self.n_seen), 'n_sample': int(self._n_kept),
                 'stride': int(self.stride), 'exact': self.exact})


##############################################################
# Statistics
##############################################################

def _per_channel_plane_stats(plane, sel, base, suffix, out, with_rms=True):
    """
    Statistics of one channel (port): flux (sum of the pixel values),
    med, rms (robust_sigma, if with_rms), p1, p25, p75, p99
    (idl_percentile, percent of the data above) of plane[sel], under
    the keys base + name + suffix (e.g. c1_chanflux_m). An empty
    selection gives flux 0 and NaN for the rest.
    """
    v = plane[sel] if sel is not None else plane[np.isfinite(plane)]
    v = v[np.isfinite(v)]
    if v.size == 0:
        out[base + 'flux' + suffix].append(0.0)
        for name in ('med', 'p1', 'p25', 'p75', 'p99'):
            out[base + name + suffix].append(np.nan)
        if with_rms:
            out[base + 'rms' + suffix].append(np.nan)
        return
    out[base + 'flux' + suffix].append(float(np.nansum(v)))
    out[base + 'med' + suffix].append(float(np.median(v)))
    if with_rms:
        out[base + 'rms' + suffix].append(robust_sigma(v))
    out[base + 'p1' + suffix].append(idl_percentile(v, 1))
    out[base + 'p25' + suffix].append(idl_percentile(v, 25))
    out[base + 'p75' + suffix].append(idl_percentile(v, 75))
    out[base + 'p99' + suffix].append(idl_percentile(v, 99))


def compute_cube_show_stats(cube_file=None, noise_file='', mask_file='',
                            residual_file='', pb_file='', galaxy='',
                            max_samples=DEFAULT_MAX_SAMPLES, inputs=None):
    """
    Port of compute_cube_show_stats (the statistics part of
    phangs_cube_show.pro), reading every cube one channel at a time.

    The keys of the returned dictionary are those of the original:
    the files and flags; the header values (c1_pixscale in arcsec,
    c1_beam in degrees, c1_chanw in km/s, c1_bunit, c1_vunit, c1_casa,
    c1_dims, vchans); the per-channel statistics (c1_chan*, n1_chan*,
    r1_chan* for the whole plane, inside (_m) and outside (_nom) the
    mask); emission_startchan, emission_endchan, rms0; the totals and
    peaks (c1_totflux, c1_peak, ..._signalmask, ..._nosignalmask,
    npix_signalmask, r1_*); the whole-cube statistics (c1_stats,
    c1_stats_quarter, c1_stats_nosignal, n1_stats, n1_stats_quarter,
    avn1_stats, avn1_stats_quarter, r1_stats, r1_stats_quarter); and
    avnoise_map. New: 'sampling', the sample size and stride of each
    whole-cube set (see Sampler), 'max_samples'; c1_percentiles,
    r1_percentiles and n1_percentiles (dicts percent -> idl_percentile
    value of the whole cube, for the x ranges of the histograms and
    the colour ranges of the channel maps, see CUBE_PERCENTILES); and
    c1_chansum_map, the sum over the channels of the data cube
    (np.nansum(c1, axis=0) of the original moment-0 map, float32);
    c1_anyfinite_map, True where any channel of the data cube is
    finite (the field of view, #38).

    Args:
        cube_file (str): Data cube.
        noise_file, mask_file, residual_file, pb_file (str): The
            other cubes ('' if not available).
        galaxy (str): Galaxy name.
        max_samples (int or None): Cap on the values kept per set for
            the whole-cube median and rms; None for exact values.
        inputs (CubeShowInputs, optional): Already opened inputs,
            instead of the file names.

    Returns:
        dict: cstr.
    """

    if inputs is None:
        with load_cube_show_inputs(cube_file, noise_file=noise_file, mask_file=mask_file,
                                   residual_file=residual_file, pb_file=pb_file) as inputs:
            return (compute_cube_show_stats(galaxy=galaxy, max_samples=max_samples,
                                            inputs=inputs))

    header = inputs.header
    nchans, ny, nx = inputs.shape
    has_r1 = inputs.has_residual

    cstr = {}
    cstr['galaxy'] = galaxy
    for k in ('c1', 'n1', 'r1', 'm1'):
        cstr[k + '_file'] = inputs.files.get(k, '')
    cstr.update(copy.deepcopy(inputs.flags))
    cstr['notes'] = list(inputs.notes)

    # Header values (phangs_check_header)

    from astropy.wcs import WCS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            w2 = WCS(header, naxis=2)
    except Exception:
        w2 = None
    cstr['c1_pixscale'] = get_pixscale_deg(header, w2) * 3600.0
    cstr['c1_beam'] = get_beam_from_header(header)
    cstr['c1_chanw'] = get_channel_width_kms(header)
    cstr['c1_bunit'] = str(header.get('BUNIT', '')).strip()
    cstr['c1_vunit'] = 'km/s'
    cstr['c1_casa'] = get_casa_version(header)
    cstr['c1_dims'] = (int(header.get('NAXIS1', nx)),
                       int(header.get('NAXIS2', ny)),
                       int(nchans))
    cstr['vchans'] = get_velocity_axis_kms(header)
    if velocity_axis_note(header):
        cstr['notes'].append(velocity_axis_note(header))
    cstr['n1_bunit'] = inputs.noise_bunit if inputs.has_noise else cstr['c1_bunit']

    # Per-channel statistics (IDL l. 541-642)

    prefixes = [('c1_chan', True), ('n1_chan', False)]
    if has_r1:
        prefixes.append(('r1_chan', True))

    stats = {}
    for base, with_rms in prefixes:
        for suffix in ('', '_m', '_nom'):
            stats[base + 'flux' + suffix] = []
            stats[base + 'med' + suffix] = []
            if with_rms:
                stats[base + 'rms' + suffix] = []
            for p in ('p1', 'p25', 'p75', 'p99'):
                stats[base + p + suffix] = []

    # Whole-cube sets and running totals

    set_names = ['c1', 'c1_quarter', 'c1_nosignal', 'n1', 'n1_quarter']
    if has_r1:
        set_names += ['r1', 'r1_quarter']
    samplers = {name: Sampler(max_samples=max_samples) for name in set_names}

    qsl = inner_quarter_slices(inputs.shape)
    qy, qx = qsl[1], qsl[2]

    tot = {'c1_totflux': 0.0, 'c1_peak': -np.inf,
           'c1_totflux_signalmask': 0.0, 'c1_peak_signalmask': -np.inf,
           'c1_totflux_nosignalmask': 0.0, 'c1_peak_nosignalmask': -np.inf,
           'npix_signalmask': 0, 'r1_totflux': 0.0, 'r1_peak': -np.inf,
           'r1_totflux_signalmask': 0.0, 'r1_peak_signalmask': -np.inf,
           'r1_totflux_nosignalmask': 0.0, 'r1_peak_nosignalmask': -np.inf}
    n_any = {'c1': 0, 'c1_sig': 0, 'c1_nosig': 0, 'r1': 0, 'r1_sig': 0, 'r1_nosig': 0}

    # Channel-averaged noise map, as np.nanmean(n1, axis=0) of the
    # original: the planes added one by one in the dtype of the noise
    # (float32, or float64 once converted to Jy/beam), then divided by
    # the number of finite values
    n1_sum = None
    n1_count = np.zeros((ny, nx), dtype=np.intp)

    # Sum of the data cube over the channels, as np.nansum(c1, axis=0)
    # in the moment-0 map of the original: the planes added one by one
    # in float32, NaN counted as 0
    c1_sum = np.zeros((ny, nx), dtype=np.float32)
    # Pixels with a finite value in any channel (the field of view; #38)
    c1_any = np.zeros((ny, nx), dtype=bool)

    def _add_total(key, values, nkey):
        if values.size:
            tot[key] += float(np.sum(values, dtype=np.float64))
            n_any[nkey] += values.size

    def _add_peak(key, values):
        if values.size:
            tot[key] = max(tot[key], float(np.max(values)))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        for i in range(nchans):

            c1p, n1p, m1p, r1p = inputs.get_planes(i)
            c1fin = np.isfinite(c1p)
            n1fin = np.isfinite(n1p) & c1fin

            _per_channel_plane_stats(c1p, c1fin, 'c1_chan', '', stats)
            _per_channel_plane_stats(c1p, m1p & c1fin, 'c1_chan', '_m', stats)
            _per_channel_plane_stats(c1p, (~m1p) & c1fin, 'c1_chan', '_nom', stats)

            _per_channel_plane_stats(n1p, n1fin, 'n1_chan', '', stats, with_rms=False)
            _per_channel_plane_stats(n1p, m1p & n1fin, 'n1_chan', '_m', stats, with_rms=False)
            _per_channel_plane_stats(n1p, (~m1p) & n1fin, 'n1_chan', '_nom', stats,
                                     with_rms=False)

            if has_r1:
                r1fin = np.isfinite(r1p) & c1fin
                _per_channel_plane_stats(r1p, r1fin, 'r1_chan', '', stats)
                _per_channel_plane_stats(r1p, m1p & r1fin, 'r1_chan', '_m', stats)
                _per_channel_plane_stats(r1p, (~m1p) & r1fin, 'r1_chan', '_nom', stats)

            # Totals and peaks inside and outside the mask

            c1v = c1p[c1fin]
            _add_total('c1_totflux', c1v, 'c1')
            _add_peak('c1_peak', c1v)
            sig = m1p & c1fin
            c1s = c1p[sig]
            _add_total('c1_totflux_signalmask', c1s, 'c1_sig')
            _add_peak('c1_peak_signalmask', c1s)
            tot['npix_signalmask'] += int(np.count_nonzero(sig))
            c1n = c1p[(~m1p) & c1fin]
            _add_total('c1_totflux_nosignalmask', c1n, 'c1_nosig')
            _add_peak('c1_peak_nosignalmask', c1n)

            if has_r1:
                rfin = np.isfinite(r1p)
                r1v = r1p[rfin]
                _add_total('r1_totflux', r1v, 'r1')
                _add_peak('r1_peak', np.abs(r1v))
                r1s = r1p[sig & rfin]
                _add_total('r1_totflux_signalmask', r1s, 'r1_sig')
                _add_peak('r1_peak_signalmask', r1s)
                r1n = r1p[(~m1p) & rfin]
                _add_total('r1_totflux_nosignalmask', r1n, 'r1_nosig')
                _add_peak('r1_peak_nosignalmask', r1n)

            # Whole-cube sets

            samplers['c1'].add(c1p)
            samplers['c1_quarter'].add(c1p[qy, qx])
            samplers['c1_nosignal'].add(c1p[~m1p])
            samplers['n1'].add(n1p)
            samplers['n1_quarter'].add(n1p[qy, qx])
            if has_r1:
                samplers['r1'].add(r1p)
                samplers['r1_quarter'].add(r1p[qy, qx])

            c1_sum += np.where(c1fin, c1p, np.float32(0))
            c1_any |= c1fin

            n1f = np.isfinite(n1p)
            if n1_sum is None:
                n1_sum = np.zeros((ny, nx), dtype=n1p.dtype)
            n1_sum += np.where(n1f, n1p, 0)
            n1_count += n1f

    for k, v in stats.items():
        cstr[k] = np.asarray(v, dtype=float)

    # Emission channel range and rms0 (IDL l. 644-661)

    emission_startchan = 0
    emission_endchan = nchans - 1
    em = np.where(cstr['c1_chanflux_m'] > 0)[0]
    if em.size > 0:
        emission_startchan = int(em[0])
        emission_endchan = int(em[-1])
    cstr['emission_startchan'] = emission_startchan
    cstr['emission_endchan'] = emission_endchan

    rms0 = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        v = cstr['n1_chanmed_m'][emission_startchan:emission_endchan + 1]
        if np.any(np.isfinite(v)):
            rms0 = float(np.nanmedian(v))
        if not np.isfinite(rms0) or rms0 <= 0:
            v = cstr['n1_chanmed'][emission_startchan:emission_endchan + 1]
            if np.any(np.isfinite(v)):
                rms0 = float(np.nanmedian(v))
        if not np.isfinite(rms0) or rms0 <= 0:
            v = cstr['n1_chanmed']
            if np.any(np.isfinite(v)):
                rms0 = float(np.nanmedian(v))
    cstr['rms0'] = rms0

    # Totals and peaks: as the original, the sum of no value is 0 and
    # the peak of no value NaN (the whole-cube nanmax gives NaN too)

    for key in ['c1_totflux', 'c1_peak', 'c1_totflux_signalmask', 'c1_peak_signalmask',
                'c1_totflux_nosignalmask', 'c1_peak_nosignalmask']:
        val = tot[key]
        if 'peak' in key and not np.isfinite(val):
            val = np.nan
        cstr[key] = float(val)
    cstr['npix_signalmask'] = int(tot['npix_signalmask'])
    if has_r1:
        for key in ['r1_totflux', 'r1_peak', 'r1_totflux_signalmask', 'r1_peak_signalmask',
                    'r1_totflux_nosignalmask', 'r1_peak_nosignalmask']:
            val = tot[key]
            if 'peak' in key and not np.isfinite(val):
                val = np.nan
            cstr[key] = float(val)

    # Whole-cube statistics

    cstr['c1_stats'] = samplers['c1'].basic_stats()
    cstr['c1_stats_quarter'] = samplers['c1_quarter'].basic_stats()
    cstr['c1_stats_nosignal'] = samplers['c1_nosignal'].basic_stats()
    cstr['n1_stats'] = samplers['n1'].basic_stats()
    cstr['n1_stats_quarter'] = samplers['n1_quarter'].basic_stats()

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if n1_sum is None:
            n1_sum = np.zeros((ny, nx), dtype=np.float32)
        # In place, as numpy's nanmean (0 / 0 gives NaN)
        avn1 = n1_sum
        np.true_divide(avn1, n1_count, out=avn1, casting='unsafe')
    cstr['avn1_stats'] = basic_stats(avn1)
    cstr['avn1_stats_quarter'] = basic_stats(avn1[inner_quarter_slices((1,) + avn1.shape)[1:]])

    if has_r1:
        cstr['r1_stats'] = samplers['r1'].basic_stats()
        cstr['r1_stats_quarter'] = samplers['r1_quarter'].basic_stats()

    cstr['avnoise_map'] = avn1

    # New: the whole-cube percentiles of the plots (x ranges of the
    # histograms, colour ranges of the channel maps; the original calls
    # idl_percentile on the full cube in the plot functions). From the
    # same values as the median and rms, so exact unless sampled.

    for key in ('c1', 'r1', 'n1'):
        if key not in samplers:
            continue
        values = samplers[key].values()
        cstr[key + '_percentiles'] = {perc: idl_percentile(values, perc)
                                      for perc in CUBE_PERCENTILES[key]}

    cstr['c1_chansum_map'] = c1_sum
    cstr['c1_anyfinite_map'] = c1_any

    cstr['max_samples'] = max_samples
    cstr['sampling'] = {name: s.info() for name, s in samplers.items()}
    not_exact = [name for name, s in samplers.items() if not s.exact]
    if not_exact:
        logger.info("cube_show: median and rms from a sample for %s (max_samples=%s)"
                    % (', '.join('%s (1 in %d)' % (n, samplers[n].stride) for n in not_exact),
                       max_samples))

    logger.info("cube_show stats done: %d channels, rms0 = %.4g %s"
                % (nchans, rms0, cstr['c1_bunit']))

    return (cstr)


##############################################################
# Histograms (second pass)
##############################################################

def histogram_nbins(size, per_bin):
    """
    Number of bins of the cube_show histograms, as in the original:
    max(round(size / per_bin), 10). per_bin is 1e3 (data, residual,
    average noise map) or 1e4 (noise cube).

    Fixed (issue #37): compute_cube_show_histograms passes the number
    of finite values as size; the original (and IDL n_elements) counts
    the NaN pixels too, e.g. ~7e6 bins for the NGC 1097 imaging cube,
    95 % NaN.
    """
    return (int(max(round(size / per_bin), 10)))


class _Histogram(object):
    """
    np.histogram of a set of values accumulated channel by channel,
    with the bins of one np.histogram call on the whole set (fixed
    range and number of bins): each value falls in the same bin, so
    the counts are exactly those of the original.
    """

    def __init__(self, nbins, value_range, names):
        self.nbins = int(nbins)
        self.range = (float(value_range[0]), float(value_range[1]))
        self.counts = {name: np.zeros(self.nbins, dtype=np.int64) for name in names}
        self.edges = None

    def add(self, name, values):
        v = np.asarray(values).ravel()
        v = v[np.isfinite(v)]
        if self.edges is None:
            # The bin edges depend on the dtype of the values, as in
            # np.histogram (float32 data give float32 edges)
            _, self.edges = np.histogram(v[:0], bins=self.nbins, range=self.range)
        if v.size:
            h, _ = np.histogram(v, bins=self.nbins, range=self.range)
            self.counts[name] += h

    def result(self):
        return ({'nbins': self.nbins, 'range': self.range, 'edges': self.edges,
                 'counts': self.counts})


##############################################################
# Density spectra (#30)
##############################################################

# The density spectra of plot_all_density_spectra: (file name, cube,
# inside the mask, zoomed y range)

DENSITY_VARIANTS = [
    ('c1_stats_per_channel', 'c1', False, False),
    ('c1_stats_per_channel_zoom', 'c1', False, True),
    ('c1_stats_per_channel_mask', 'c1', True, False),
    ('c1_stats_per_channel_zoom_mask', 'c1', True, True),
    ('r1_stats_per_channel', 'r1', False, False),
    ('r1_stats_per_channel_mask', 'r1', True, False),
    ('n1_stats_per_channel', 'n1', False, False),
    ('n1_stats_per_channel_mask', 'n1', True, False),
]


def has_noise(cstr):
    """The original driver's has_noise: the noise cube has a finite value."""
    return (cstr['n1_stats']['ndata'] > 0)


def density_variant_applies(cstr, key, has_residual, mask=False, has_mask=True):
    """
    As plot_all_density_spectra: the c1 variants always, r1 with a
    residual cube, n1 if the noise cube has a finite value; the _mask
    variants only with a mask (fixed, #38: the original also makes them
    without a mask, empty).
    """
    if mask and not has_mask:
        return (False)
    if key == 'r1':
        return (bool(has_residual))
    if key == 'n1':
        return (has_noise(cstr))
    return (True)


def density_spectrum_setup(cstr, key, mask, zoom):
    """
    Channel range and value range of a density spectrum, as in
    plot_density_spectrum of the original (IDL logic): all channels,
    or the emission range for the mask variants; for c1 the range of
    the per-channel percentiles, for r1 +-1.3 max(r1), for n1
    [0.6 min(n1), 1.3 max(n1)] (whole cubes: the exact min and max of
    compute_cube_show_stats, the values of np.nanmax/np.nanmin of the
    original). Same expressions and types as the original, so the
    histogram bin edges are the same.

    Returns:
        tuple: (x0, x1, [y0, y1]), x0 and x1 0-based channel indices,
        x1 included.
    """
    nchans = int(cstr['c1_dims'][2])
    if mask:
        x0 = cstr['emission_startchan']
        x1 = cstr['emission_endchan']
    else:
        x0, x1 = 0, nchans - 1

    if key == 'c1':
        if zoom:
            ymax = abs(np.nanmax(cstr['c1_chanp1'])) / 5.
            ymin = np.nanmin(cstr['c1_chanp99']) / 3.
            ylim = max(ymax, abs(ymin))
            yr = [-1.25 * ylim, 1.25 * ylim]
        else:
            ymin = np.nanmin(cstr['c1_chanp99'])
            ymax = abs(np.nanmax(cstr['c1_chanp1']))
            if ymin < 0:
                yr = [1.25 * ymin, 1.25 * ymax]
            elif ymin > 0:
                yr = [0.75 * ymin, 1.25 * ymax]
            else:
                yr = [-0.1 * ymax, 1.25 * ymax]
    elif key == 'r1':
        ymax = 1.3 * abs(float(cstr['r1_stats']['max']))
        ymin = -ymax
        yr = [ymin, ymax]
    else:
        ymax = 1.3 * abs(float(cstr['n1_stats']['max']))
        ymin = 0.6 * float(cstr['n1_stats']['min'])
        yr = [ymin, ymax]
    return ((x0, x1, yr))


def _add_channel_density(d, i, plane, mask_plane):
    """One channel of compute_channel_value_density of the original:
    np.histogram of the finite values with y0 <= v < y1."""
    y0, y1 = d['yrange']
    v = plane
    sel = np.isfinite(v) & (v >= y0) & (v < y1)
    if mask_plane is not None:
        sel = sel & mask_plane
    if not sel.any():
        return
    h, _ = np.histogram(v[sel], bins=DENSITY_NBINS, range=(y0, y1))
    d['density'][i - d['x0']] = h


def density_peak_line(density, ylocations):
    """
    Port of density_peak_line: ylocations[j] of the densest bin j of
    each channel, NaN for channels without values. The original (and
    IDL) pass the left bin edges; the plot passes the bin centres
    (#38).
    """
    pk = np.full(density.shape[0], np.nan)
    for i in range(density.shape[0]):
        if density[i].sum() > 0:
            pk[i] = ylocations[int(np.argmax(density[i]))]
    return (pk)


def compute_cube_show_second_pass(inputs, cstr):
    """
    Second pass over the channels, for what needs the results of
    compute_cube_show_stats:

    - the exact histograms of the cube_show histogram plots (port of
      the histogram part of plot_data_histograms,
      plot_residuals_histogram, plot_noise_cube_histogram and
      plot_avnoise_histogram, #26-#29): the range is the exact min and
      max from compute_cube_show_stats, the number of bins
      histogram_nbins of the number of finite values of the set
      (fixed, issue #37: the original uses the full cube size, NaN
      included). The residual histogram has three curves on the bins
      of the residuals (min to max of the residuals): all residuals,
      the inner quarter, and the data cube outside the mask (fixed,
      issue #37: the IDL 'Signal-free Cube', c1[c1nosigidx]; the
      original Python uses the residuals outside the mask). As in IDL
      histogram and np.histogram, data values outside the residual
      range are not counted;
    - the density spectra (compute_channel_value_density of the
      original, #30), for each variant of DENSITY_VARIANTS that
      applies (see density_spectrum_setup).

    Args:
        inputs (CubeShowInputs): The opened inputs (in a with block).
        cstr (dict): compute_cube_show_stats of the same inputs.

    Returns:
        dict: 'histograms': 'data' (counts 'all', 'quarter'), 'resid'
        ('all', 'quarter', 'signal_free': the data cube outside the
        mask), 'noise' ('all', 'quarter') and 'avnoise' ('all',
        'quarter'); each with 'nbins', 'range' and 'edges', or None if
        the set has no finite value (or no residual cube). 'density':
        variant name -> dict with 'x0', 'x1', 'yrange', 'density'
        (channels x0..x1 by DENSITY_NBINS counts) and 'ylocations'; only
        the variants that apply.
    """

    qsl = inner_quarter_slices(inputs.shape)
    qy, qx = qsl[1], qsl[2]

    hists = {}
    if cstr['c1_stats']['ndata'] > 0:
        hists['data'] = _Histogram(histogram_nbins(cstr['c1_stats']['ndata'], 1.e3),
                                   (cstr['c1_stats']['min'], cstr['c1_stats']['max']),
                                   ['all', 'quarter'])
    if inputs.has_residual and cstr['r1_stats']['ndata'] > 0:
        hists['resid'] = _Histogram(histogram_nbins(cstr['r1_stats']['ndata'], 1.e3),
                                    (cstr['r1_stats']['min'], cstr['r1_stats']['max']),
                                    ['all', 'quarter', 'signal_free'])
    if cstr['n1_stats']['ndata'] > 0:
        hists['noise'] = _Histogram(histogram_nbins(cstr['n1_stats']['ndata'], 1.e4),
                                    (cstr['n1_stats']['min'], cstr['n1_stats']['max']),
                                    ['all', 'quarter'])

    dens = {}
    for name, key, mask, zoom in DENSITY_VARIANTS:
        if not density_variant_applies(cstr, key, has_residual=inputs.has_residual,
                                       mask=mask, has_mask=inputs.has_mask):
            continue
        # An error in the setup of one variant fails only that check
        # (review of #76), as an error while filling it
        try:
            x0, x1, yr = density_spectrum_setup(cstr, key, mask, zoom)
            dens[name] = {'key': key, 'mask': mask, 'x0': x0, 'x1': x1, 'yrange': yr,
                          'density': np.zeros((int(x1 - x0 + 1), DENSITY_NBINS),
                                              dtype=np.float64)}
        except Exception as e:
            dens[name] = {'key': key, 'mask': mask, 'error': e}

    if hists or dens:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for i in range(inputs.shape[0]):
                c1p, n1p, m1p, r1p = inputs.get_planes(i)
                planes = {'c1': c1p, 'n1': n1p, 'r1': r1p}
                for d in dens.values():
                    if 'error' not in d and d['x0'] <= i <= d['x1']:
                        # An error in one density spectrum fails only that
                        # check (plot_cube_show_density raises it), not the
                        # histograms computed in the same pass
                        try:
                            _add_channel_density(d, i, planes[d['key']],
                                                 m1p if d['mask'] else None)
                        except Exception as e:
                            d['error'] = e
                if 'data' in hists:
                    hists['data'].add('all', c1p)
                    hists['data'].add('quarter', c1p[qy, qx])
                if 'resid' in hists:
                    hists['resid'].add('all', r1p)
                    hists['resid'].add('quarter', r1p[qy, qx])
                    hists['resid'].add('signal_free', c1p[~m1p])
                if 'noise' in hists:
                    hists['noise'].add('all', n1p)
                    hists['noise'].add('quarter', n1p[qy, qx])

    # The channel-averaged noise map is in memory: one call, as in the
    # original

    avn1 = cstr['avnoise_map']
    if np.any(np.isfinite(avn1)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            h = _Histogram(histogram_nbins(int(np.isfinite(avn1).sum()), 1.e3),
                           (float(np.nanmin(avn1)), float(np.nanmax(avn1))),
                           ['all', 'quarter'])
            h.add('all', avn1)
            h.add('quarter', avn1[inner_quarter_slices((1,) + avn1.shape)[1:]])
        hists['avnoise'] = h

    out = {}
    for key in ('data', 'resid', 'noise', 'avnoise'):
        out[key] = hists[key].result() if key in hists else None
    for d in dens.values():
        if 'yrange' not in d:
            continue
        y0, y1 = d['yrange']
        d['ylocations'] = y0 + np.arange(DENSITY_NBINS) * ((y1 - y0) / float(DENSITY_NBINS))
    return ({'histograms': out, 'density': dens})


def compute_cube_show_histograms(inputs, cstr):
    """The histograms of compute_cube_show_second_pass."""
    return (compute_cube_show_second_pass(inputs, cstr)['histograms'])
