"""Tests for utilsQACubeShow (cube_show statistics core, issue #25).

The per-channel core is compared with in-memory references written as
the original package computes them (diagnostics/cube_show_stats.py:
regrid_cube_to_reference, compute_cube_show_stats on full arrays).
"""

import numpy as np
import pytest
from astropy.io import fits


##############################################################
# Helpers
##############################################################

def _header(nchan, ny, nx, bunit="K", cdelt3=-2000.0, crval3=1500000.0,
            cdelt12=(-1.0 / 3600.0, 1.0 / 3600.0), crval12=(40.0, -30.0),
            crpix12=None, beam=True):
    hdr = fits.Header()
    hdr["NAXIS"] = 3
    hdr["NAXIS1"], hdr["NAXIS2"], hdr["NAXIS3"] = nx, ny, nchan
    hdr["CTYPE1"] = "RA---SIN"
    hdr["CTYPE2"] = "DEC--SIN"
    hdr["CTYPE3"] = "VRAD"
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["CUNIT3"] = "m/s"
    hdr["CDELT1"], hdr["CDELT2"] = cdelt12
    hdr["CDELT3"] = cdelt3
    hdr["CRVAL1"], hdr["CRVAL2"] = crval12
    hdr["CRVAL3"] = crval3
    if crpix12 is None:
        crpix12 = ((nx + 1) / 2.0, (ny + 1) / 2.0)
    hdr["CRPIX1"], hdr["CRPIX2"] = crpix12
    hdr["CRPIX3"] = 1.0
    hdr["RESTFRQ"] = 230.538e9
    hdr["BUNIT"] = bunit
    if beam:
        hdr["BMAJ"] = 3.0 / 3600.0
        hdr["BMIN"] = 2.0 / 3600.0
        hdr["BPA"] = 30.0
    return hdr


def _write(path, data, hdr):
    fits.PrimaryHDU(np.asarray(data), header=hdr).writeto(str(path), overwrite=True)
    return str(path)


def _cube_set(tmp_path, nchan=8, ny=20, nx=24, seed=1, residual=True):
    """Data, noise, mask and residual cubes on the same grid, with NaN
    padding, a line in the middle channels and an empty channel."""
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 1.0, (nchan, ny, nx)).astype(np.float32)
    data[:, :, :2] = np.nan
    data[:, :1, :] = np.nan
    data[3:6, 8:12, 10:15] += 8.0
    data[-1] = np.nan
    noise = np.abs(rng.normal(1.0, 0.1, (nchan, ny, nx))).astype(np.float32)
    noise[:, :, :2] = np.nan
    mask = np.zeros((nchan, ny, nx), dtype=np.uint8)
    mask[3:6, 7:13, 9:16] = 1
    resid = rng.normal(0.0, 0.5, (nchan, ny, nx)).astype(np.float32)
    resid[:, :, -1] = np.nan
    hdr = _header(nchan, ny, nx)
    files = {
        "cube_file": _write(tmp_path / "gal_C1_co21.fits", data, hdr),
        "noise_file": _write(tmp_path / "gal_C1_co21_noise.fits", noise, hdr),
        "mask_file": _write(tmp_path / "gal_C1_co21_mask.fits", mask, hdr),
    }
    if residual:
        files["residual_file"] = _write(tmp_path / "gal_C1_co21_residual.fits", resid, hdr)
    return files


def _reference_stats(c1, n1, m1, r1):
    """The statistics of compute_cube_show_stats in the original, on full
    arrays (copied from diagnostics/cube_show_stats.py)."""
    from phangsPipeline import utilsQACubeShow as qacs

    nchans = c1.shape[0]
    prefixes = [("c1_chan", c1, True), ("n1_chan", n1, False)]
    if r1 is not None:
        prefixes.append(("r1_chan", r1, True))
    stats = {}
    for base, _, with_rms in prefixes:
        for suffix in ("", "_m", "_nom"):
            stats[base + "flux" + suffix] = []
            stats[base + "med" + suffix] = []
            if with_rms:
                stats[base + "rms" + suffix] = []
            for p in ("p1", "p25", "p75", "p99"):
                stats[base + p + suffix] = []
    for i in range(nchans):
        c1p, m1p, n1p = c1[i], m1[i], n1[i]
        c1fin = np.isfinite(c1p)
        n1fin = np.isfinite(n1p) & c1fin
        qacs._per_channel_plane_stats(c1p, c1fin, "c1_chan", "", stats)
        qacs._per_channel_plane_stats(c1p, m1p & c1fin, "c1_chan", "_m", stats)
        qacs._per_channel_plane_stats(c1p, (~m1p) & c1fin, "c1_chan", "_nom", stats)
        qacs._per_channel_plane_stats(n1p, n1fin, "n1_chan", "", stats, with_rms=False)
        qacs._per_channel_plane_stats(n1p, m1p & n1fin, "n1_chan", "_m", stats, with_rms=False)
        qacs._per_channel_plane_stats(n1p, (~m1p) & n1fin, "n1_chan", "_nom", stats,
                                      with_rms=False)
        if r1 is not None:
            r1p = r1[i]
            r1fin = np.isfinite(r1p) & c1fin
            qacs._per_channel_plane_stats(r1p, r1fin, "r1_chan", "", stats)
            qacs._per_channel_plane_stats(r1p, m1p & r1fin, "r1_chan", "_m", stats)
            qacs._per_channel_plane_stats(r1p, (~m1p) & r1fin, "r1_chan", "_nom", stats)
    cstr = {k: np.asarray(v, dtype=float) for k, v in stats.items()}

    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sigidx = m1 & np.isfinite(c1)
            cstr["c1_totflux"] = float(np.nansum(c1))
            cstr["c1_peak"] = float(np.nanmax(c1))
            cstr["c1_totflux_signalmask"] = float(np.nansum(c1[sigidx]))
            cstr["c1_peak_signalmask"] = float(np.nanmax(c1[sigidx])) if sigidx.any() else np.nan
            cstr["c1_totflux_nosignalmask"] = float(np.nansum(c1[~m1 & np.isfinite(c1)]))
            cstr["c1_peak_nosignalmask"] = float(np.nanmax(c1[~m1 & np.isfinite(c1)]))
            cstr["npix_signalmask"] = int(np.count_nonzero(sigidx))
            if r1 is not None:
                rfin = np.isfinite(r1)
                cstr["r1_totflux"] = float(np.nansum(r1))
                cstr["r1_peak"] = float(np.nanmax(np.abs(r1)))
                cstr["r1_totflux_signalmask"] = float(np.nansum(r1[sigidx & rfin]))
                cstr["r1_peak_signalmask"] = float(np.nanmax(r1[sigidx & rfin]))
                cstr["r1_totflux_nosignalmask"] = float(np.nansum(r1[(~m1) & rfin]))
                cstr["r1_peak_nosignalmask"] = float(np.nanmax(r1[(~m1) & rfin]))
            cstr["c1_stats"] = qacs.basic_stats(c1)
            qsl = qacs.inner_quarter_slices(c1.shape)
            cstr["c1_stats_quarter"] = qacs.basic_stats(c1[qsl])
            cstr["c1_stats_nosignal"] = qacs.basic_stats(c1[~m1])
            cstr["n1_stats"] = qacs.basic_stats(n1)
            cstr["n1_stats_quarter"] = qacs.basic_stats(n1[qsl])
            avn1 = np.nanmean(n1, axis=0)
            cstr["avn1_stats"] = qacs.basic_stats(avn1)
            cstr["avn1_stats_quarter"] = qacs.basic_stats(
                avn1[qacs.inner_quarter_slices((1,) + n1.shape[1:])[1:]])
            if r1 is not None:
                cstr["r1_stats"] = qacs.basic_stats(r1)
                cstr["r1_stats_quarter"] = qacs.basic_stats(r1[qsl])
            cstr["avnoise_map"] = avn1
    return cstr


STATS_KEYS = ["c1_stats", "c1_stats_quarter", "c1_stats_nosignal", "n1_stats",
              "n1_stats_quarter", "avn1_stats", "avn1_stats_quarter", "r1_stats",
              "r1_stats_quarter"]


def _compare(cstr, ref, rtol_sum=1e-6):
    """Exact for everything but the sums, means and avn1 (summation order)."""
    for key, val in ref.items():
        got = cstr[key]
        if isinstance(val, dict):
            for name, v in val.items():
                tol = rtol_sum if name in ("sum", "mean") or key.startswith("avn1") else 0
                np.testing.assert_allclose(got[name], v, rtol=tol, atol=0,
                                           err_msg=key + " " + name)
        elif "flux" in key or key == "avnoise_map":
            np.testing.assert_allclose(got, val, rtol=rtol_sum, err_msg=key)
        else:
            np.testing.assert_array_equal(got, val, err_msg=key)


##############################################################
# Robust statistics
##############################################################

def test_robust_sigma():
    from phangsPipeline import utilsQACubeShow as qacs

    rng = np.random.default_rng(3)
    y = rng.normal(5.0, 2.0, 200000)
    assert qacs.robust_sigma(y) == pytest.approx(2.0, rel=0.01)
    y_nan = np.concatenate([y, [np.nan, np.inf]])
    assert qacs.robust_sigma(y_nan) == qacs.robust_sigma(y)
    # A spike (all values equal) gives 0; nothing finite gives 0
    assert qacs.robust_sigma(np.ones(10)) == 0.0
    assert qacs.robust_sigma([np.nan]) == 0.0
    # zero=True centres on 0, so an offset increases the dispersion
    assert qacs.robust_sigma(y, zero=True) > 2.0


def test_idl_percentile():
    from phangsPipeline import utilsQACubeShow as qacs

    a = np.arange(1, 101, dtype=float)
    # Rank N - floor(N perc / 100) from the bottom: 5 % of the data above
    assert qacs.idl_percentile(a, 5) == 96.0
    assert qacs.idl_percentile(a, 50) == 51.0
    assert qacs.idl_percentile(a, 0) == 100.0
    assert qacs.idl_percentile(a, 100) == 1.0
    assert qacs.idl_percentile(np.append(a, np.nan), 5) == 96.0
    assert np.isnan(qacs.idl_percentile([np.nan], 5))


def test_basic_stats_and_quarter():
    from phangsPipeline import utilsQACubeShow as qacs

    stats = qacs.basic_stats([1.0, 2.0, np.nan, 4.0])
    assert (stats["min"], stats["max"], stats["sum"], stats["ndata"]) == (1.0, 4.0, 7.0, 3)
    assert stats["median"] == 2.0
    assert qacs.basic_stats([])["ndata"] == 0
    assert np.isnan(qacs.basic_stats([])["median"])

    # IDL: x0 = nx/4, x1 = 3*x0, hextract includes x1 (fixed, #37)
    _, ys, xs = qacs.inner_quarter_slices((2, 9, 10))
    assert (ys.start, ys.stop, xs.start, xs.stop) == (2, 7, 2, 7)
    cube = np.arange(2 * 9 * 10).reshape(2, 9, 10)
    np.testing.assert_array_equal(cube[qacs.inner_quarter_slices(cube.shape)],
                                  cube[:, 2:6 + 1, 2:6 + 1])
    assert qacs.sigfig(0.012345) == "1.23e-2"
    assert qacs.sigfig(np.nan) == "--"


##############################################################
# Sampler
##############################################################

def test_sampler_exact_below_cap():
    from phangsPipeline import utilsQACubeShow as qacs

    rng = np.random.default_rng(5)
    chunks = [rng.normal(size=(30, 40)).astype(np.float32) for _ in range(5)]
    chunks[2][:5] = np.nan
    s = qacs.Sampler(max_samples=10000)
    for c in chunks:
        s.add(c)
    allv = np.concatenate([c[np.isfinite(c)] for c in chunks])
    assert s.exact and s.info()["n_sample"] == allv.size
    ref = qacs.basic_stats(allv)
    got = s.basic_stats()
    for name in ["min", "max", "median", "rms", "ndata"]:
        assert got[name] == ref[name]
    assert got["sum"] == pytest.approx(ref["sum"], rel=1e-12)
    assert got["mean"] == pytest.approx(ref["mean"], rel=1e-12)


def test_sampler_decimation_is_every_stride_th_value():
    from phangsPipeline import utilsQACubeShow as qacs

    rng = np.random.default_rng(6)
    chunks = [rng.normal(size=n).astype(np.float32) for n in [1000, 337, 2501, 7, 1200]]
    chunks[1][::3] = np.nan
    allv = np.concatenate([c[np.isfinite(c)] for c in chunks])

    s = qacs.Sampler(max_samples=1000)
    for c in chunks:
        s.add(c)
    info = s.info()
    assert info["stride"] in (2, 4, 8) and not s.exact
    assert info["n_finite"] == allv.size
    np.testing.assert_array_equal(s.values(), allv[::info["stride"]])
    assert info["n_sample"] <= 1000

    # Deterministic, and min/max/sum/ndata stay exact
    s2 = qacs.Sampler(max_samples=1000)
    for c in chunks:
        s2.add(c)
    np.testing.assert_array_equal(s.values(), s2.values())
    got = s.basic_stats()
    assert (got["min"], got["max"], got["ndata"]) == (float(allv.min()), float(allv.max()), allv.size)
    assert got["sum"] == pytest.approx(float(np.sum(allv, dtype=np.float64)), rel=1e-12)

    # max_samples=None never decimates
    s3 = qacs.Sampler(max_samples=None)
    for c in chunks:
        s3.add(c)
    assert s3.exact and s3.info()["n_sample"] == allv.size


##############################################################
# Statistics core
##############################################################

@pytest.mark.parametrize("residual", [True, False])
def test_compute_cube_show_stats_matches_in_memory(tmp_path, residual):
    """Exact mode equals the original's in-memory computation."""
    from phangsPipeline import utilsQACubeShow as qacs

    files = _cube_set(tmp_path, residual=residual)
    cstr = qacs.compute_cube_show_stats(max_samples=None, galaxy="gal", **files)

    c1 = fits.getdata(files["cube_file"]).astype(np.float32)
    n1 = fits.getdata(files["noise_file"]).astype(np.float32)
    m1 = fits.getdata(files["mask_file"]).astype(np.float32) > 0.5
    r1 = fits.getdata(files["residual_file"]).astype(np.float32) if residual else None
    ref = _reference_stats(c1, n1, m1, r1)
    _compare(cstr, ref)

    assert all(v["exact"] for v in cstr["sampling"].values())
    assert cstr["m1_rgd"] == 0 and cstr["n1_rgd"] == 0 and cstr["r1_rgd"] == 0
    assert cstr["c1_dims"] == (24, 20, 8)
    assert cstr["c1_pixscale"] == pytest.approx(1.0)
    np.testing.assert_allclose(cstr["vchans"], 1500.0 - 2.0 * np.arange(8))
    assert cstr["c1_chanw"] == 2.0
    # Emission range from the channels with positive flux in the mask
    assert (cstr["emission_startchan"], cstr["emission_endchan"]) == (3, 5)
    assert cstr["rms0"] == pytest.approx(np.nanmedian(cstr["n1_chanmed_m"][3:6]))
    # The empty last channel: flux 0, other values NaN
    assert cstr["c1_chanflux"][-1] == 0.0 and np.isnan(cstr["c1_chanmed"][-1])
    assert ("r1_stats" in cstr) == residual


def _plain_robust_sigma(values):
    """IDLAstro robust_sigma.pro, written out with plain numpy for the tests
    (independent of utilsQACubeShow.robust_sigma)."""
    y = np.asarray(values, dtype=np.float64)
    y0 = np.median(y)
    mad = np.median(np.abs(y - y0)) / 0.6745
    u2 = ((y - y0) / (6.0 * mad)) ** 2
    inside = u2 <= 1.0
    num = np.sum((y[inside] - y0) ** 2 * (1.0 - u2[inside]) ** 4)
    den = np.sum((1.0 - u2[inside]) * (1.0 - 5.0 * u2[inside]))
    return np.sqrt(y.size * num / (den * (den - 1.0)))


def _plain_percentile(values, perc):
    """JPBlib percentile.pro: the value with perc % of the data above it,
    rank N - floor(N perc / 100) of the sorted values (clipped to N - 1)."""
    s = np.sort(np.asarray(values, dtype=np.float64))
    return s[min(s.size - int(np.floor(s.size * perc / 100.0)), s.size - 1)]


def test_plain_references_by_hand():
    """The plain-numpy references of the next test, on values worked out by hand."""
    a = np.arange(1.0, 11.0)
    # N = 10: perc 1 -> rank 10 clipped to 9 -> 10; 25 -> rank 8 -> 9;
    # 75 -> rank 3 -> 4; 99 -> rank 1 -> 2
    assert [_plain_percentile(a, p) for p in (1, 25, 75, 99)] == [10.0, 9.0, 4.0, 2.0]
    # [-1, 0, 1]: median 0, MAD 1 -> 1 / 0.6745 = 1.48258; u^2 = (1 / 8.89548)^2
    # = 0.0126375 for +-1 and 0 for 0. numerator = 2 (1 - 0.0126375)^4 = 1.900800,
    # den = 1 + 2 (1 - 0.0126375)(1 - 0.0631876) = 2.849947,
    # sigma^2 = 3 * 1.900800 / (2.849947 * 1.849947) = 1.081588 -> 1.039994
    assert _plain_robust_sigma([-1.0, 0.0, 1.0]) == pytest.approx(1.039994, abs=1e-6)


def test_compute_cube_show_stats_against_plain_numpy(tmp_path):
    """A few per-channel and whole-cube statistics in exact mode against plain
    numpy and the IDL formulas, not against utilsQACubeShow's own functions
    (review of #67): median, IDL percentiles, robust rms, flux, and the
    whole-cube basic statistics."""
    from phangsPipeline import utilsQACubeShow as qacs

    files = _cube_set(tmp_path)
    cstr = qacs.compute_cube_show_stats(max_samples=None, galaxy="gal", **files)

    # The per-channel values are computed on the cube's float32 values, as in
    # the original (np.median of an even number of float32 values averages
    # the middle two in float32); basic_stats converts to float64 first.
    c1 = fits.getdata(files["cube_file"]).astype(np.float32)
    m1 = fits.getdata(files["mask_file"]) > 0
    r1 = fits.getdata(files["residual_file"]).astype(np.float32)

    for ichan in (0, 4):  # a noise channel and a channel with the line
        plane, mask = c1[ichan], m1[ichan]
        fin = np.isfinite(plane)
        for suffix, sel in [("", fin), ("_m", mask & fin), ("_nom", ~mask & fin)]:
            v = plane[sel]
            if v.size == 0:  # e.g. no mask in channel 0: flux 0, the rest NaN
                assert cstr["c1_chanflux" + suffix][ichan] == 0.0
                assert np.isnan(cstr["c1_chanmed" + suffix][ichan])
                assert np.isnan(cstr["c1_chanrms" + suffix][ichan])
                continue
            assert cstr["c1_chanflux" + suffix][ichan] == pytest.approx(np.sum(v), rel=1e-6)
            assert cstr["c1_chanmed" + suffix][ichan] == np.median(v)
            assert cstr["c1_chanrms" + suffix][ichan] == pytest.approx(
                _plain_robust_sigma(v), rel=1e-12)
            for p in (1, 25, 75, 99):
                assert cstr["c1_chanp%d" % p + suffix][ichan] == _plain_percentile(v, p)
        rv = r1[ichan][np.isfinite(r1[ichan]) & fin]
        assert cstr["r1_chanmed"][ichan] == np.median(rv)
        assert cstr["r1_chanp99"][ichan] == _plain_percentile(rv, 99)

    # The empty last channel
    assert cstr["c1_chanflux"][-1] == 0.0 and np.isnan(cstr["c1_chanp1"][-1])

    # Whole cube (float64, as basic_stats)
    c1 = c1.astype(np.float64)
    v = c1[np.isfinite(c1)]
    stats = cstr["c1_stats"]
    assert (stats["min"], stats["max"], stats["ndata"]) == (v.min(), v.max(), v.size)
    assert stats["median"] == np.median(v)
    assert stats["sum"] == pytest.approx(np.sum(v), rel=1e-6)
    assert stats["rms"] == pytest.approx(_plain_robust_sigma(v), rel=1e-12)
    quarter = c1[:, 5:16, 6:19]  # ny = 20, nx = 24: IDL y 5..15, x 6..18 inclusive
    q = quarter[np.isfinite(quarter)]
    assert cstr["c1_stats_quarter"]["median"] == np.median(q)
    assert cstr["c1_stats_quarter"]["ndata"] == q.size


def test_histogram_range_as_python_floats():
    """The original turns the histogram range into Python floats
    (cube_show_plots.py: czmin = float(np.nanmin(c1)), l. 92-93, 202-203,
    243-244). Under NumPy 2 the edges differ for a float32 range, so
    _Histogram must give the Python-float edges and counts even when it is
    given float32 scalars (review of #67)."""
    from phangsPipeline import utilsQACubeShow as qacs

    v = np.random.default_rng(5).normal(0, 1, 200000).astype(np.float32)
    lo, hi = np.nanmin(v), np.nanmax(v)
    assert isinstance(lo, np.float32)
    h_orig, e_orig = np.histogram(v, bins=200, range=(float(lo), float(hi)))
    h_f32, e_f32 = np.histogram(v, bins=200, range=(lo, hi))
    # The test can tell the two apart (169 of 201 edges differ here)
    assert np.any(e_orig != e_f32) and np.any(h_orig != h_f32)

    hist = qacs._Histogram(200, (lo, hi), ["all"])
    hist.add("all", v[:120000])
    hist.add("all", v[120000:])
    res = hist.result()
    np.testing.assert_array_equal(res["edges"], e_orig)
    np.testing.assert_array_equal(res["counts"]["all"], h_orig)


def test_compute_cube_show_stats_no_noise_no_mask(tmp_path):
    """Missing noise and mask: the values of the original's placeholders
    (NaN noise, empty mask) without full-size cubes."""
    from phangsPipeline import utilsQACubeShow as qacs

    files = _cube_set(tmp_path, residual=False)
    cstr = qacs.compute_cube_show_stats(cube_file=files["cube_file"], max_samples=None)

    c1 = fits.getdata(files["cube_file"]).astype(np.float32)
    n1 = np.full(c1.shape, np.nan, dtype=np.float32)
    m1 = np.zeros(c1.shape, dtype=bool)
    ref = _reference_stats(c1, n1, m1, None)
    _compare(cstr, ref)
    assert cstr["notes"] == ["noise cube not found; noise diagnostics unavailable"]
    assert cstr["n1_file"] == "" and cstr["m1_file"] == ""
    assert "m1_rgd" not in cstr and "n1_rgd" not in cstr
    assert cstr["n1_stats"]["ndata"] == 0 and np.isnan(cstr["rms0"])
    assert np.all(np.isnan(cstr["avnoise_map"]))
    # No mask: the emission range is all channels, nothing in the mask
    assert (cstr["emission_startchan"], cstr["emission_endchan"]) == (0, 7)
    assert cstr["npix_signalmask"] == 0 and np.isnan(cstr["c1_peak_signalmask"])


def test_compute_cube_show_stats_sampled(tmp_path):
    """With a small cap, the median and rms come from a sample and stay
    close to the exact values; everything else is unchanged."""
    from phangsPipeline import utilsQACubeShow as qacs

    files = _cube_set(tmp_path, nchan=10, ny=60, nx=70, residual=True)
    exact = qacs.compute_cube_show_stats(max_samples=None, **files)
    sampled = qacs.compute_cube_show_stats(max_samples=3000, **files)

    assert sampled["max_samples"] == 3000
    assert sampled["sampling"]["c1"]["stride"] > 1
    for key in ["c1_stats", "c1_stats_nosignal", "n1_stats", "r1_stats"]:
        e, s = exact[key], sampled[key]
        for name in ["min", "max", "sum", "ndata", "mean"]:
            assert s[name] == e[name], key + " " + name
        assert abs(s["median"] - e["median"]) < 0.05 * e["rms"], key
        assert s["rms"] == pytest.approx(e["rms"], rel=0.05), key
    for key, val in exact.items():
        if key.startswith(("c1_chan", "n1_chan", "r1_chan")) or key in ("rms0", "c1_totflux"):
            np.testing.assert_array_equal(sampled[key], val, err_msg=key)


def test_noise_converted_from_k_to_jy_per_beam(tmp_path):
    """A noise cube in K for a data cube in Jy/beam is divided by
    Beam.jtok(RESTFRQ) with the data cube's beam, as in the original."""
    pytest.importorskip("radio_beam")
    from astropy import units as u
    from radio_beam import Beam
    from phangsPipeline import utilsQACubeShow as qacs

    nchan, ny, nx = 4, 10, 12
    data = np.ones((nchan, ny, nx), dtype=np.float32)
    noise = np.full((nchan, ny, nx), 2.0, dtype=np.float32)
    cube_file = _write(tmp_path / "c.fits", data, _header(nchan, ny, nx, bunit="Jy/beam"))
    noise_file = _write(tmp_path / "n.fits", noise, _header(nchan, ny, nx, bunit="K"))

    cstr = qacs.compute_cube_show_stats(cube_file=cube_file, noise_file=noise_file,
                                        max_samples=None)
    k_per_jy = Beam(major=3 * u.arcsec, minor=2 * u.arcsec,
                    pa=30 * u.deg).jtok(230.538e9 * u.Hz).value
    assert cstr["notes"] == ["noise cube converted from K to Jy/beam"]
    assert cstr["n1_bunit"] == "Jy/beam"
    np.testing.assert_allclose(cstr["n1_chanmed"], 2.0 / k_per_jy, rtol=1e-6)


##############################################################
# Regridding
##############################################################

def _reference_regrid(cube_file, ref_header, ref_shape, order):
    """regrid_cube_to_reference of the original, on the full array."""
    from astropy.wcs import WCS
    from scipy.interpolate import interp1d
    from scipy.ndimage import map_coordinates
    from phangsPipeline import utilsQACubeShow as qacs

    with fits.open(cube_file) as hdul:
        header = hdul[0].header.copy()
        data = np.array(hdul[0].data, dtype=np.float32)
    if data.shape == tuple(ref_shape):
        return data
    nz, ny, nx = ref_shape
    if not qacs._same_spectral_axis(header, ref_header):
        v_old = qacs._spectral_coords(header)
        v_new = qacs._spectral_coords(ref_header)
        f = interp1d(v_old, data, axis=0, kind="linear", bounds_error=False,
                     fill_value=np.nan)
        data = f(v_new).astype(np.float32)
        for key in ("CRVAL3", "CDELT3", "CRPIX3", "CUNIT3", "CTYPE3"):
            header[key] = ref_header[key]
        header["NAXIS3"] = data.shape[0]
    if not qacs._same_celestial(header, ref_header):
        w_in = WCS(header, naxis=2).celestial
        w_ref = WCS(ref_header, naxis=2).celestial
        yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        ra, dec = w_ref.all_pix2world(xx, yy, 0)
        xin, yin = w_in.all_world2pix(ra, dec, 0)
        good = np.isfinite(xin) & np.isfinite(yin)
        xin = np.clip(xin, -1, data.shape[2])
        yin = np.clip(yin, -1, data.shape[1])
        out = np.empty((data.shape[0], ny, nx), dtype=np.float32)
        for k in range(data.shape[0]):
            plane = map_coordinates(data[k], [yin, xin], order=order, mode="constant",
                                    cval=np.nan)
            if not good.all():
                plane = np.where(good, plane, np.nan)
            out[k] = plane
        data = out
    return data


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("case", ["spatial", "spectral", "both"])
def test_regridded_cube_matches_original(tmp_path, order, case):
    """Per-channel regridding equals the original's full-cube
    interp1d + map_coordinates."""
    from phangsPipeline import utilsQACubeShow as qacs

    nchan, ny, nx = 12, 30, 34
    ref_header = _header(nchan, ny, nx)
    rng = np.random.default_rng(7)

    if case in ("spectral", "both"):
        # Coarser, offset channels, increasing velocity (reversed axis),
        # one NaN pixel
        in_nchan = 7
        in_hdr_kw = dict(cdelt3=3500.0, crval3=1478000.0)
    else:
        in_nchan = nchan
        in_hdr_kw = {}
    if case in ("spatial", "both"):
        in_ny, in_nx = 16, 18
        in_hdr_kw.update(cdelt12=(-2.0 / 3600.0, 2.0 / 3600.0), crpix12=(9.3, 8.6))
    else:
        in_ny, in_nx = ny, nx
    in_header = _header(in_nchan, in_ny, in_nx, **in_hdr_kw)
    data = rng.normal(size=(in_nchan, in_ny, in_nx)).astype(np.float32)
    data[2, 5, 5] = np.nan
    infile = _write(tmp_path / "in.fits", data, in_header)

    ref = _reference_regrid(infile, ref_header, (nchan, ny, nx), order)
    with qacs.RegriddedCube(infile, ref_header, (nchan, ny, nx), order=order) as rc:
        assert rc.regridded
        got = np.array([rc.get_plane(k) for k in range(nchan)])
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, ref)
    assert np.isnan(got).any()


def test_regridded_cube_same_shape_used_as_is(tmp_path):
    """The original's shortcut: same shape, used as it is; a different WCS
    is now reported in wcs_note (#37), not regridded."""
    from phangsPipeline import utilsQACubeShow as qacs

    data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    infile = _write(tmp_path / "in.fits", data, _header(2, 3, 4, crval12=(10.0, 10.0)))
    with qacs.RegriddedCube(infile, _header(2, 3, 4), (2, 3, 4), order=1) as rc:
        assert not rc.regridded
        np.testing.assert_array_equal(rc.get_plane(1), data[1])
        assert rc.wcs_note == ("in.fits: same shape as the data cube but different "
                               "celestial WCS; used as it is, not regridded")
    # Same WCS: no note
    same = _write(tmp_path / "same.fits", data, _header(2, 3, 4))
    with qacs.RegriddedCube(same, _header(2, 3, 4), (2, 3, 4), order=1) as rc:
        assert rc.wcs_note == ""
    # A different spectral axis
    spec = _write(tmp_path / "spec.fits", data, _header(2, 3, 4, crval3=1.6e6))
    with qacs.RegriddedCube(spec, _header(2, 3, 4), (2, 3, 4), order=1) as rc:
        assert "different spectral WCS" in rc.wcs_note
        np.testing.assert_array_equal(rc.get_plane(0), data[0])


def test_same_shape_wcs_note_in_cstr(tmp_path):
    """The note of a same-shape mask with another WCS reaches cstr['notes'];
    the mask is still used as it is (#37)."""
    from phangsPipeline import utilsQACubeShow as qacs

    files = _cube_set(tmp_path, residual=False)
    m1 = fits.getdata(files["mask_file"])
    shifted = _write(tmp_path / "shifted_mask.fits", m1,
                     _header(8, 20, 24, crval12=(40.01, -30.0)))
    cstr = qacs.compute_cube_show_stats(cube_file=files["cube_file"], mask_file=shifted,
                                        max_samples=None)
    ref = qacs.compute_cube_show_stats(cube_file=files["cube_file"],
                                       mask_file=files["mask_file"], max_samples=None)
    assert any("shifted_mask.fits: same shape" in n for n in cstr["notes"])
    assert not any("same shape" in n for n in ref["notes"])
    assert cstr["m1_rgd"] == 0
    np.testing.assert_array_equal(cstr["c1_chanflux_m"], ref["c1_chanflux_m"])


##############################################################
# Spectral axis and noise unit (#37)
##############################################################

@pytest.mark.parametrize("ctype3, cunit3, cdelt3, expected", [
    ("VRAD", "m/s", -2000.0, 2.0),
    ("VRAD", "", -2000.0, 2.0),          # FITS default m/s (was read as Hz)
    ("VRAD", "km/s", 2.5, 2.5),
    ("VRAD", "m s-1", 500.0, 0.5),
    ("FREQ", "Hz", 1.0e6, 1.0e6 / 230.538e9 * 299792.458),
    ("FREQ", "", 1.0e6, 1.0e6 / 230.538e9 * 299792.458),   # FITS default Hz
    ("FREQ", "MHz", 1.0, 1.0e6 / 230.538e9 * 299792.458),
    ("VRAD", "furlong", 1.0, np.nan),    # unknown unit: NaN (was read as Hz)
    ("VRAD", "deg", 1.0, np.nan),
])
def test_channel_width_units(ctype3, cunit3, cdelt3, expected):
    from phangsPipeline import utilsQACubeShow as qacs

    hdr = _header(3, 4, 5, cdelt3=cdelt3)
    hdr["CTYPE3"] = ctype3
    if cunit3:
        hdr["CUNIT3"] = cunit3
    else:
        del hdr["CUNIT3"]
    width = qacs.get_channel_width_kms(hdr)
    if np.isnan(expected):
        assert np.isnan(width)
    else:
        assert width == pytest.approx(expected, rel=1e-12)


def test_freq_axis_without_restfrq_noted(tmp_path):
    """A FREQ axis without RESTFRQ: channel indices, as in the original,
    but with a note in cstr['notes'] (#37)."""
    from phangsPipeline import utilsQACubeShow as qacs

    hdr = _header(4, 6, 8)
    hdr["CTYPE3"], hdr["CUNIT3"] = "FREQ", "Hz"
    hdr["CRVAL3"], hdr["CDELT3"] = 230.5e9, 1.0e6
    del hdr["RESTFRQ"]
    note = "FREQ axis without RESTFRQ: channel velocities are channel indices"
    assert qacs.velocity_axis_note(hdr) == note
    np.testing.assert_array_equal(qacs.get_velocity_axis_kms(hdr), np.arange(4.0))
    cube = _write(tmp_path / "c.fits", np.ones((4, 6, 8), dtype=np.float32), hdr)
    cstr = qacs.compute_cube_show_stats(cube_file=cube, max_samples=None)
    assert note in cstr["notes"]
    hdr["RESTFRQ"] = 230.538e9
    assert qacs.velocity_axis_note(hdr) == ""
    assert qacs.velocity_axis_note(_header(4, 6, 8)) == ""


def test_unconverted_noise_keeps_its_unit(tmp_path):
    """A noise cube that can't be converted keeps its own unit in
    cstr['n1_bunit'], with a note (#37; the original labels it with the
    data unit)."""
    from phangsPipeline import utilsQACubeShow as qacs

    nchan, ny, nx = 3, 8, 10
    data = np.ones((nchan, ny, nx), dtype=np.float32)
    noise = np.full((nchan, ny, nx), 2.0, dtype=np.float32)
    # Data in Jy/beam without a beam: K -> Jy/beam fails
    cube = _write(tmp_path / "c.fits", data,
                  _header(nchan, ny, nx, bunit="Jy/beam", beam=False))
    nfile = _write(tmp_path / "n.fits", noise, _header(nchan, ny, nx, bunit="K"))
    cstr = qacs.compute_cube_show_stats(cube_file=cube, noise_file=nfile, max_samples=None)
    assert cstr["n1_bunit"] == "K" and cstr["c1_bunit"] == "Jy/beam"
    assert "noise kept in its own unit 'K' (data unit 'Jy/beam')" in cstr["notes"]
    np.testing.assert_array_equal(cstr["n1_chanmed"], 2.0)   # not converted

    # Same unit, and no noise: the data unit
    same = _write(tmp_path / "n2.fits", noise, _header(nchan, ny, nx, bunit="Jy/beam"))
    assert qacs.compute_cube_show_stats(cube_file=cube, noise_file=same,
                                        max_samples=None)["n1_bunit"] == "Jy/beam"
    assert qacs.compute_cube_show_stats(cube_file=cube, max_samples=None)["n1_bunit"] == "Jy/beam"


def test_compute_cube_show_stats_regridded_noise_and_mask(tmp_path):
    """Noise and mask on another grid: the statistics equal the original's
    on the regridded full arrays."""
    from phangsPipeline import utilsQACubeShow as qacs

    nchan, ny, nx = 10, 24, 28
    hdr = _header(nchan, ny, nx)
    rng = np.random.default_rng(9)
    data = rng.normal(size=(nchan, ny, nx)).astype(np.float32)
    data[4:7, 8:14, 9:16] += 6.0
    cube_file = _write(tmp_path / "c.fits", data, hdr)
    in_hdr = _header(6, 13, 15, cdelt3=-3700.0, crval3=1499000.0,
                     cdelt12=(-2.0 / 3600.0, 2.0 / 3600.0), crpix12=(8.1, 7.2))
    noise = np.abs(rng.normal(1.0, 0.1, (6, 13, 15))).astype(np.float32)
    mask = np.zeros((6, 13, 15), dtype=np.float32)
    mask[2:4, 5:9, 5:10] = 1
    noise_file = _write(tmp_path / "n.fits", noise, in_hdr)
    mask_file = _write(tmp_path / "m.fits", mask, in_hdr)

    cstr = qacs.compute_cube_show_stats(cube_file=cube_file, noise_file=noise_file,
                                        mask_file=mask_file, max_samples=None)
    n1 = _reference_regrid(noise_file, hdr, data.shape, 1)
    m1 = _reference_regrid(mask_file, hdr, data.shape, 0) > 0.5
    assert m1.any()
    ref = _reference_stats(data, n1, m1, None)
    _compare(cstr, ref)
    assert cstr["m1_rgd"] == 1 and cstr["n1_rgd"] == 1


def test_pb_checked_not_read(tmp_path):
    """The pb is kept only if it has the data cube's shape."""
    from phangsPipeline import utilsQACubeShow as qacs

    files = _cube_set(tmp_path, residual=False)
    pb_ok = _write(tmp_path / "pb.fits", np.ones((8, 20, 24), dtype=np.float32), _header(8, 20, 24))
    pb_bad = _write(tmp_path / "pb2.fits", np.ones((8, 10, 24), dtype=np.float32), _header(8, 10, 24))
    with qacs.load_cube_show_inputs(files["cube_file"], pb_file=pb_ok) as inputs:
        assert inputs.files["pb"] == pb_ok
    with qacs.load_cube_show_inputs(files["cube_file"], pb_file=pb_bad) as inputs:
        assert inputs.files["pb"] == ""


def test_pb_recorded_only_once_opened(tmp_path, monkeypatch):
    """Review of #76 (optional): a pb with the right shape that can't be
    opened is not recorded as used."""
    from phangsPipeline import utilsQACubePlots as qacp
    from phangsPipeline import utilsQACubeShow as qacs

    files = _cube_set(tmp_path, residual=False)
    pb = _write(tmp_path / "pb.fits", np.ones((8, 20, 24), dtype=np.float32), _header(8, 20, 24))
    orig = qacp.open_qa_cube

    def broken(infile=None, **kwargs):
        if infile == pb:
            raise OSError("pb unreadable")
        return orig(infile=infile, **kwargs)

    monkeypatch.setattr(qacp, "open_qa_cube", broken)
    with qacs.load_cube_show_inputs(files["cube_file"], pb_file=pb) as inputs:
        assert inputs.files["pb"] == ""
