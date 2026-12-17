"""Tests for utilsQACubeShowPlots (cube_show histograms, issues #26-#29;
density spectra, rms per channel, moment 0 and channel maps, #30-#33).

The plotted values are compared with the original's computation on
full arrays (diagnostics/cube_show_plots.py and cube_show_stats.py).
The histograms are compared with the fixes of issue #37: the IDL inner
quarter (last row and column included), bins from the number of
finite values, and the data cube outside the mask as the green
residshisto curve. The expected values use explicit slices and
counts, not the functions under test.
"""

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

pytest.importorskip("matplotlib")

from .test_utilsQACubeShow import _cube_set, _header, _write  # noqa: E402


def _full_hist(values, nbins, vrange):
    """The original: np.histogram of the finite values of the full array.
    vrange must be Python floats, as in the original (float(np.nanmin(...)),
    cube_show_plots.py l. 92-93); see test_histogram_range_as_python_floats."""
    v = np.asarray(values)
    h, edges = np.histogram(v[np.isfinite(v)], bins=nbins, range=vrange)
    return h, edges


def _rebuild(table, col):
    """Full histogram (all bins) from the non-empty rows of the ECSV."""
    nbins = table.meta["nbins"]
    edges = np.histogram(np.zeros(0, dtype=table.meta["bin_dtype"]), bins=nbins,
                         range=(table.meta["hist_min"], table.meta["hist_max"]))[1]
    full = np.zeros(nbins, dtype=np.int64)
    idx = np.searchsorted(np.asarray(edges[:-1], dtype=float), table["bin_lo"])
    full[idx] = table["count_" + col]
    return full


def _idl_quarter(arr):
    """IDL hextract of the inner quarter, x0 = nx/4 .. x1 = 3*x0 inclusive,
    on the last two axes."""
    ny, nx = arr.shape[-2:]
    x0, y0 = nx // 4, ny // 4
    return arr[..., y0:3 * y0 + 1, x0:3 * x0 + 1]


def _nbins(values, per_bin):
    """max(round(N / per_bin), 10), N the number of finite values (#37)."""
    return int(max(round(np.isfinite(values).sum() / per_bin), 10))


def _data(files):
    c1 = fits.getdata(files["cube_file"]).astype(np.float32)
    m1 = fits.getdata(files["mask_file"]) > 0.5
    n1 = fits.getdata(files["noise_file"]).astype(np.float32)
    r1 = fits.getdata(files["residual_file"]).astype(np.float32)
    return c1, n1, m1, r1


@pytest.fixture
def cube_show(tmp_path):
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=12, ny=40, nx=44)
    cs = qacsp.CubeShowData(max_samples=None, **files)
    return cs, files, tmp_path


@pytest.mark.parametrize("zoom", [False, True])
def test_datahisto_matches_original(cube_show, zoom):
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    root = str(tmp_path / ("datahisto_zoom" if zoom else "datahisto"))
    png = qacsp.plot_cube_show_datahisto(infile=files["cube_file"], outfile_root=root,
                                         stage="postprocess", zoom=zoom, cube_show=cs)
    assert png == root + ".png" and os.path.isfile(png)
    from PIL import Image
    assert Image.open(png).size == (1000, 1000)

    c1, n1, m1, r1 = _data(files)
    nbins = _nbins(c1, 1.e3)
    vrange = (float(np.nanmin(c1)), float(np.nanmax(c1)))
    hh, edges = _full_hist(c1, nbins, vrange)
    hhq, _ = _full_hist(_idl_quarter(c1), nbins, vrange)

    t = Table.read(root + ".ecsv")
    assert t.meta["nbins"] == nbins
    np.testing.assert_array_equal(_rebuild(t, "all"), hh)
    np.testing.assert_array_equal(_rebuild(t, "quarter"), hhq)
    # Only non-empty bins are saved
    assert np.all((t["count_all"] > 0) | (t["count_quarter"] > 0))
    np.testing.assert_array_equal(t["frac_all"], t["count_all"] / hh.sum())
    keep = (hh > 0) | (hhq > 0)
    np.testing.assert_array_equal(t["bin_lo"], edges[:-1][keep])

    p_lo, p_hi = (90, 10) if zoom else (99.5, 0.5)
    assert t.meta["xmin"] == qacs.idl_percentile(c1, p_lo)
    assert t.meta["xmax"] == qacs.idl_percentile(c1, p_hi)
    assert t.meta["ymax"] == 1.2 * max(hh.max() / hh.sum(), hhq.max() / hhq.sum())
    stats = qacs.basic_stats(c1)
    assert t.meta["mean"] == "Mean: " + qacs.sigfig(stats["mean"], 3)
    assert t.meta["rms"] == "RMS: " + qacs.sigfig(stats["rms"], 3)


def test_residshisto_matches_original(cube_show):
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    root = str(tmp_path / "residshisto")
    qacsp.plot_cube_show_residshisto(infile=files["cube_file"], outfile_root=root,
                                     stage="imaging", cube_show=cs)

    c1, n1, m1, r1 = _data(files)
    nbins = _nbins(r1, 1.e3)
    vrange = (float(np.nanmin(r1)), float(np.nanmax(r1)))
    hh, _ = _full_hist(r1, nbins, vrange)
    hhq, _ = _full_hist(_idl_quarter(r1), nbins, vrange)
    # IDL: hhc = histogram(c1[c1nosigidx], min=rzmin, max=rzmax): the data
    # cube outside the mask, on the residual bins (#37)
    hhc, _ = _full_hist(c1[~m1], nbins, vrange)
    assert not np.array_equal(hhc, _full_hist(r1[~m1], nbins, vrange)[0])

    t = Table.read(root + ".ecsv")
    assert t.meta["nbins"] == nbins
    np.testing.assert_array_equal(_rebuild(t, "all"), hh)
    np.testing.assert_array_equal(_rebuild(t, "quarter"), hhq)
    np.testing.assert_array_equal(_rebuild(t, "signal_free"), hhc)
    xlim = max(abs(qacs.idl_percentile(r1, 99)), abs(qacs.idl_percentile(r1, 1)))
    assert t.meta["xlim"] == xlim
    assert t.meta["ymax"] == 1.2 * max(hh.max() / hh.sum(), hhc.max() / hhc.sum(),
                                       hhq.max() / hhq.sum())
    assert t.meta["has_mask"]


@pytest.mark.parametrize("which", ["noise", "avnoise"])
def test_noise_histograms_match_original(cube_show, which):
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    root = str(tmp_path / (which + "histo"))
    fn = (qacsp.plot_cube_show_noisehisto if which == "noise"
          else qacsp.plot_cube_show_avnoisehisto)
    fn(infile=files["cube_file"], outfile_root=root, stage="postprocess", cube_show=cs)

    c1, n1, m1, r1 = _data(files)
    if which == "noise":
        vals, per_bin = n1, 1.e4
        quarter = _idl_quarter(n1)
    else:
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vals = np.nanmean(n1, axis=0)
        quarter = _idl_quarter(vals)
        per_bin = 1.e3
    nbins = _nbins(vals, per_bin)
    vrange = (float(np.nanmin(vals)), float(np.nanmax(vals)))
    hh, _ = _full_hist(vals, nbins, vrange)
    hhq, _ = _full_hist(quarter, nbins, vrange)

    t = Table.read(root + ".ecsv")
    assert t.meta["nbins"] == nbins
    np.testing.assert_array_equal(_rebuild(t, "all"), hh)
    np.testing.assert_array_equal(_rebuild(t, "quarter"), hhq)
    assert t.meta[which + "_min"] == pytest.approx(vrange[0], rel=1e-6)
    assert t.meta[which + "_max"] == pytest.approx(vrange[1], rel=1e-6)


def test_histograms_share_one_computation(cube_show, monkeypatch):
    """The statistics and histograms are computed once for all plots."""
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    calls = {"stats": 0, "hists": 0}
    orig_stats, orig_hists = qacs.compute_cube_show_stats, qacs.compute_cube_show_second_pass

    def count_stats(**kw):
        calls["stats"] += 1
        return orig_stats(**kw)

    def count_hists(*a):
        calls["hists"] += 1
        return orig_hists(*a)

    monkeypatch.setattr(qacs, "compute_cube_show_stats", count_stats)
    monkeypatch.setattr(qacs, "compute_cube_show_second_pass", count_hists)
    for name in ["datahisto", "datahisto_zoom", "residshisto", "noisehisto", "avnoisehisto",
                 "c1_stats_per_channel", "r1_stats_per_channel_mask"]:
        fn = getattr(qacsp, "plot_cube_show_" + name)
        assert fn(infile=files["cube_file"], outfile_root=str(tmp_path / name),
                  stage="imaging", cube_show=cs) is not None
    assert calls == {"stats": 1, "hists": 1}


def test_skipped_and_existing(tmp_path):
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, residual=False)
    cube = files["cube_file"]
    # No residual, no noise: skipped, before any computation
    cs = qacsp.CubeShowData(cube_file=cube)
    for name in ["residshisto", "noisehisto", "avnoisehisto"]:
        with pytest.raises(utilsQA.QACheckSkipped):
            getattr(qacsp, "plot_cube_show_" + name)(
                infile=cube, outfile_root=str(tmp_path / name), stage="imaging", cube_show=cs)
    assert cs._stats is None

    # Without a shared object, the files are given directly
    root = str(tmp_path / "datahisto")
    assert qacsp.plot_cube_show_datahisto(infile=cube, outfile_root=root, stage="imaging")
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        qacsp.plot_cube_show_datahisto(infile=cube, outfile_root=root, stage="imaging",
                                       overwrite=False)

    # All-NaN noise: skipped as in the original (has_noise False)
    nan_noise = _write(tmp_path / "nan_noise.fits",
                       np.full((8, 20, 24), np.nan, dtype=np.float32), _header(8, 20, 24))
    cs = qacsp.CubeShowData(cube_file=cube, noise_file=nan_noise)
    with pytest.raises(utilsQA.QACheckSkipped, match="no finite value"):
        qacsp.plot_cube_show_noisehisto(infile=cube, outfile_root=str(tmp_path / "n"),
                                        stage="imaging", cube_show=cs)


def test_all_nan_cube_skipped_and_error_cached(tmp_path, monkeypatch):
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cube = _write(tmp_path / "nan.fits", np.full((3, 10, 12), np.nan, dtype=np.float32),
                  _header(3, 10, 12))
    with pytest.raises(utilsQA.QACheckSkipped, match="no finite value"):
        qacsp.plot_cube_show_datahisto(infile=cube, outfile_root=str(tmp_path / "d"),
                                       stage="imaging")

    # A failure is raised again without recomputing
    calls = []

    def boom(**kw):
        calls.append(1)
        raise ValueError("broken")

    monkeypatch.setattr(qacs, "compute_cube_show_stats", boom)
    cs = qacsp.CubeShowData(cube_file=cube)
    for root in ["a", "b"]:
        with pytest.raises(ValueError, match="broken"):
            qacsp.plot_cube_show_datahisto(infile=cube, outfile_root=str(tmp_path / root),
                                           stage="imaging", cube_show=cs)
    assert len(calls) == 1


def test_density_all_nan_skipped(tmp_path):
    """An all-NaN data cube or residual: the density spectra are skipped
    (no finite value), not failed on NaN axis limits (PR #68 review)."""
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path)
    nan_resid = _write(tmp_path / "nan_resid.fits",
                       np.full((8, 20, 24), np.nan, dtype=np.float32), _header(8, 20, 24))
    cs = qacsp.CubeShowData(cube_file=files["cube_file"], noise_file=files["noise_file"],
                            mask_file=files["mask_file"], residual_file=nan_resid)
    for variant in ["r1_stats_per_channel", "r1_stats_per_channel_mask"]:
        with pytest.raises(utilsQA.QACheckSkipped, match="no finite value in the residual"):
            qacsp.plot_cube_show_density(infile=files["cube_file"],
                                         outfile_root=str(tmp_path / variant),
                                         stage="imaging", cube_show=cs, variant=variant)
    # The data cube variants are still made
    assert qacsp.plot_cube_show_density(infile=files["cube_file"],
                                        outfile_root=str(tmp_path / "c1"), stage="imaging",
                                        cube_show=cs, variant="c1_stats_per_channel")

    cube = _write(tmp_path / "nan.fits", np.full((3, 10, 12), np.nan, dtype=np.float32),
                  _header(3, 10, 12))
    cs = qacsp.CubeShowData(cube_file=cube)
    for variant in [v[0] for v in qacs.DENSITY_VARIANTS if v[1] == "c1"]:
        # Without a mask the _mask variants are skipped before (#38)
        reason = "no mask cube" if variant.endswith("_mask") else "no finite value in the data"
        with pytest.raises(utilsQA.QACheckSkipped, match=reason):
            qacsp.plot_cube_show_density(infile=cube, outfile_root=str(tmp_path / variant),
                                         stage="imaging", cube_show=cs, variant=variant)


def test_density_error_fails_only_that_variant(tmp_path, monkeypatch):
    """An error in one density spectrum of the second pass fails that
    check only; the histograms of the same pass are still made."""
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path)
    orig = qacs._add_channel_density

    def broken(d, i, plane, mask_plane):
        if d['key'] == 'r1':
            raise ValueError("density broken")
        return orig(d, i, plane, mask_plane)

    monkeypatch.setattr(qacs, "_add_channel_density", broken)
    cs = qacsp.CubeShowData(**files)
    with pytest.raises(ValueError, match="density broken"):
        qacsp.plot_cube_show_density(infile=files["cube_file"], outfile_root=str(tmp_path / "r"),
                                     stage="imaging", cube_show=cs,
                                     variant="r1_stats_per_channel")
    assert qacsp.plot_cube_show_density(infile=files["cube_file"],
                                        outfile_root=str(tmp_path / "c"), stage="imaging",
                                        cube_show=cs, variant="c1_stats_per_channel")
    assert qacsp.plot_cube_show_residshisto(infile=files["cube_file"],
                                            outfile_root=str(tmp_path / "h"), stage="imaging",
                                            cube_show=cs)


def test_empty_quarter_does_not_fail(tmp_path):
    """An inner quarter without finite pixels gives a NaN blue curve;
    as in the original (Python max ignores the NaN fraction when it
    comes second), the figure is still made."""
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    data = np.random.default_rng(2).normal(size=(4, 20, 24)).astype(np.float32)
    data[:, 5:16, 6:19] = np.nan
    cube = _write(tmp_path / "c.fits", data, _header(4, 20, 24))
    root = str(tmp_path / "datahisto")
    assert qacsp.plot_cube_show_datahisto(infile=cube, outfile_root=root, stage="imaging")
    t = Table.read(root + ".ecsv")
    assert t["count_quarter"].sum() == 0 and np.isfinite(t.meta["ymax"])


# Density spectra, rms per channel, moment 0, channel maps (#30-#33)

def _ref_density(cube, x0, x1, y0, y1, mask=None):
    """compute_channel_value_density of the original, on the full cube."""
    density = np.zeros((x1 - x0 + 1, 1000))
    for i in range(x0, x1 + 1):
        v = cube[i]
        sel = np.isfinite(v) & (v >= y0) & (v < y1)
        if mask is not None:
            sel = sel & mask[i]
        if sel.any():
            density[i - x0] = np.histogram(v[sel], bins=1000, range=(y0, y1))[0]
    return density


@pytest.mark.parametrize("variant", ["c1_stats_per_channel", "c1_stats_per_channel_zoom",
                                     "c1_stats_per_channel_mask",
                                     "c1_stats_per_channel_zoom_mask",
                                     "r1_stats_per_channel", "r1_stats_per_channel_mask",
                                     "n1_stats_per_channel", "n1_stats_per_channel_mask"])
def test_density_matches_original(cube_show, variant):
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    root = str(tmp_path / variant)
    png = getattr(qacsp, "plot_cube_show_" + variant)(
        infile=files["cube_file"], outfile_root=root, stage="imaging", cube_show=cs)
    assert png == root + ".png"
    from PIL import Image
    assert Image.open(png).size == (1500, 1000)

    c1, n1, m1, r1 = _data(files)
    cstr = cs.stats()
    key = variant[:2]
    mask = variant.endswith("_mask")
    zoom = "_zoom" in variant
    nchan = c1.shape[0]
    x0, x1 = ((cstr["emission_startchan"], cstr["emission_endchan"]) if mask
              else (0, nchan - 1))
    # y ranges as in plot_density_spectrum, on the full arrays
    if key == "c1":
        p1, p99 = cstr["c1_chanp1"], cstr["c1_chanp99"]
        if zoom:
            ylim = max(abs(np.nanmax(p1)) / 5., abs(np.nanmin(p99) / 3.))
            yr = [-1.25 * ylim, 1.25 * ylim]
        else:
            ymin, ymax = np.nanmin(p99), abs(np.nanmax(p1))
            yr = ([1.25 * ymin, 1.25 * ymax] if ymin < 0 else
                  [0.75 * ymin, 1.25 * ymax] if ymin > 0 else [-0.1 * ymax, 1.25 * ymax])
        cube = c1
    elif key == "r1":
        ymax = 1.3 * abs(float(np.nanmax(r1)))
        yr = [-ymax, ymax]
        cube = r1
    else:
        yr = [0.6 * float(np.nanmin(n1)), 1.3 * abs(float(np.nanmax(n1)))]
        cube = n1
    ref = _ref_density(cube, x0, x1, yr[0], yr[1], mask=m1 if mask else None)

    t = Table.read(root + ".ecsv")
    assert (t.meta["x0"], t.meta["x1"]) == (x0, x1)
    assert [t.meta["y0"], t.meta["y1"]] == [float(yr[0]), float(yr[1])]
    np.testing.assert_array_equal(np.asarray(t["density"]), ref)
    assert list(t["channel"]) == list(range(x0 + 1, x1 + 2))
    np.testing.assert_array_equal(t["median"], cstr[key + "_chanmed" + ("_m" if mask else "")][x0:x1 + 1])
    assert ("rms" in t.colnames) == (key != "n1")
    assert t.meta["vmin"] == 0.0
    # Peak line: centre of the densest bin (fixed, #38; the original: left edge)
    yloc = yr[0] + (np.arange(1000) + 0.5) * ((yr[1] - yr[0]) / 1000.)
    for i, row in enumerate(ref):
        if row.sum() > 0:
            assert t["peak_density"][i] == pytest.approx(yloc[np.argmax(row)], rel=1e-12)
        else:
            assert np.isnan(t["peak_density"][i])


def test_density_conditions(tmp_path):
    """As plot_all_density_spectra: r1 only with a residual, n1 only with
    a finite noise value; the _mask variants only with a mask (fixed,
    #38)."""
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, residual=False)
    cube = files["cube_file"]
    cs = qacsp.CubeShowData(cube_file=cube)
    for variant in ["r1_stats_per_channel", "n1_stats_per_channel_mask"]:
        with pytest.raises(utilsQA.QACheckSkipped):
            getattr(qacsp, "plot_cube_show_" + variant)(
                infile=cube, outfile_root=str(tmp_path / variant), stage="imaging",
                cube_show=cs)
    with pytest.raises(utilsQA.QACheckSkipped):
        qacsp.plot_cube_show_rms_per_channel(infile=cube, outfile_root=str(tmp_path / "rms"),
                                             stage="imaging", cube_show=cs)
    for variant in ["c1_stats_per_channel_mask", "c1_stats_per_channel_zoom_mask"]:
        with pytest.raises(utilsQA.QACheckSkipped, match="no mask"):
            getattr(qacsp, "plot_cube_show_" + variant)(
                infile=cube, outfile_root=str(tmp_path / variant), stage="imaging",
                cube_show=cs)
        assert not os.path.exists(str(tmp_path / variant) + ".png")
    # A mask file that doesn't exist counts as no mask
    cs2 = qacsp.CubeShowData(cube_file=cube, mask_file=str(tmp_path / "missing.fits"))
    with pytest.raises(utilsQA.QACheckSkipped, match="no mask"):
        qacsp.plot_cube_show_c1_stats_per_channel_mask(
            infile=cube, outfile_root=str(tmp_path / "m2"), stage="imaging", cube_show=cs2)
    assert "c1_stats_per_channel_mask" not in cs2.density()
    root = str(tmp_path / "c1_stats_per_channel")
    assert qacsp.plot_cube_show_c1_stats_per_channel(
        infile=cube, outfile_root=root, stage="imaging", cube_show=cs)


def test_rms_per_channel(cube_show):
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    root = str(tmp_path / "rms_per_channel")
    png = qacsp.plot_cube_show_rms_per_channel(infile=files["cube_file"], outfile_root=root,
                                               stage="imaging", cube_show=cs)
    from PIL import Image
    assert Image.open(png).size == (1500, 670)
    c1, n1, m1, r1 = _data(files)
    cstr = cs.stats()
    t = Table.read(root + ".ecsv")
    cols = ["c1_chanrms", "n1_chanmed", "c1_chanrms_nom", "n1_chanmed_nom"]
    # Fixed (#38): the range covers all curves and the zero line
    vals = np.concatenate([np.asarray(cstr[c], dtype=float) for c in cols])
    vals = vals[np.isfinite(vals)]
    assert t.meta["ymax"] == pytest.approx(1.1 * vals.max())
    assert t.meta["ymin"] < 0 <= vals.min()
    assert t.meta["ymax"] >= vals.max()
    assert t.meta["has_mask"] and t.meta["curves_drawn"] == cols
    for col in cols:
        np.testing.assert_array_equal(t[col], cstr[col])
    assert list(t["channel"]) == list(range(1, c1.shape[0] + 1))


def test_rms_per_channel_without_mask(tmp_path):
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=6, residual=False)
    files.pop("mask_file")
    root = str(tmp_path / "rms_per_channel")
    assert qacsp.plot_cube_show_rms_per_channel(infile=files["cube_file"], outfile_root=root,
                                                stage="postprocess",
                                                noise_file=files["noise_file"])
    t = Table.read(root + ".ecsv")
    assert not t.meta["has_mask"]
    assert t.meta["curves_drawn"] == ["c1_chanrms", "n1_chanmed"]


def test_rms_per_channel_yrange():
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    lo, hi = qacsp.rms_per_channel_yrange([[1.0, 2.0, np.nan], [10.0]])
    assert hi == pytest.approx(11.0) and lo == pytest.approx(-0.55)
    lo, hi = qacsp.rms_per_channel_yrange([[-1.0, 1.0]])
    assert lo < -1.0 and hi == pytest.approx(1.1)
    assert qacsp.rms_per_channel_yrange([[np.nan]]) == (0.0, 1.0)


@pytest.mark.parametrize("saturated", [False, True])
def test_c1mom0(cube_show, saturated):
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    name = "c1mom0_sat" if saturated else "c1mom0"
    root = str(tmp_path / name)
    png = getattr(qacsp, "plot_cube_show_" + name)(
        infile=files["cube_file"], outfile_root=root, stage="imaging", cube_show=cs)
    from PIL import Image
    assert Image.open(png).size == (1000, 1000)
    c1, n1, m1, r1 = _data(files)
    cstr = cs.stats()
    # The original: np.nansum over the channels (all-NaN pixels become 0)
    mom0_orig = np.nansum(c1, axis=0) * cstr["c1_chanw"]
    np.testing.assert_array_equal(cstr["c1_chansum_map"] * cstr["c1_chanw"], mom0_orig)
    # Fixed (#38): NaN where no channel is finite, out of the percentile
    fov = np.any(np.isfinite(c1), axis=0)
    assert not fov.all()
    np.testing.assert_array_equal(cstr["c1_anyfinite_map"], fov)
    mom0 = np.where(fov, mom0_orig, np.nan)
    t = Table.read(root + ".ecsv")
    assert t["vmin"][0] == float(np.nanmin(mom0))
    assert t["vmax"][0] == qacs.idl_percentile(mom0, 30 if saturated else 5)
    assert t["n_finite"][0] == np.count_nonzero(fov)
    assert t["n_zero"][0] == np.count_nonzero(mom0 == 0)
    assert t.meta["colorbar_label"].endswith("km/s")


def test_c1mom0_unit_without_channel_width(cube_show, monkeypatch):
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    cstr = cs.stats()
    monkeypatch.setitem(cstr, "c1_chanw", np.nan)
    root = str(tmp_path / "c1mom0")
    qacsp.plot_cube_show_c1mom0(infile=files["cube_file"], outfile_root=root,
                                stage="imaging", cube_show=cs)
    t = Table.read(root + ".ecsv")
    assert t.meta["colorbar_label"] == cstr["c1_bunit"] + " x channel"
    assert "km/s" not in t.meta["colorbar_label"]


def test_loadct20_cmap_under():
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    grey = (0.5019607843137255, 0.5019607843137255, 0.5019607843137255, 1.0)
    orig = qacsp.loadct20_cmap()
    assert orig(-1.0) == grey and orig(0.0) == grey and orig(np.nan) == grey
    fixed = qacsp.loadct20_cmap(grey_under=False)
    assert fixed(np.nan) == grey
    assert fixed(-1.0) == fixed(0.0) != grey
    assert orig(0.5) == fixed(0.5)


def test_fov_box():
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    m = np.zeros((100, 200), dtype=bool)
    assert qacsp.fov_box(m) == (0, 100, 0, 200)
    m[40:60, 50:90] = True
    assert qacsp.fov_box(m) == (39, 61, 48, 92)
    m[0, 0] = True
    assert qacsp.fov_box(m) == (0, 63, 0, 95)


def test_channel_maps(cube_show):
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    root = str(tmp_path / "cube_show_channel_maps")
    out = qacsp.plot_cube_show_channel_maps(infile=files["cube_file"], outfile_root=root,
                                            stage="imaging", cube_show=cs)
    assert out == root + ".ecsv"
    c1, n1, m1, r1 = _data(files)
    nchan = c1.shape[0]
    t = Table.read(out)
    assert len(t) == 5 * nchan
    assert sorted(set(t["kind"])) == ["c1", "n1", "r1", "s1", "t1"]
    for f in t["png_file"]:
        assert os.path.isfile(os.path.join(root, f))
    from PIL import Image
    assert Image.open(os.path.join(root, "c1_chan001.png")).size == (536, 536)

    # Colour ranges: 15th to 99.5th percentile of the whole cube
    for kind, cube in (("c1", c1), ("n1", n1)):
        rows = t[t["kind"] == kind]
        assert np.all(rows["vmin"] == qacs.idl_percentile(cube, 85))
        assert np.all(rows["vmax"] == qacs.idl_percentile(cube, 0.5))
    # r1: symmetric, +-max(|1st|, |99th| percentile) (fixed, #38)
    lim = max(abs(qacs.idl_percentile(r1, 99)), abs(qacs.idl_percentile(r1, 1)))
    rows = t[t["kind"] == "r1"]
    assert np.all(rows["vmin"] == -lim) and np.all(rows["vmax"] == lim)
    assert t.meta["has_mask"]
    assert list(t.meta["fov_box_y0y1x0x1"]) == list(
        qacsp.fov_box(np.any(np.isfinite(c1), axis=0)))
    # s1 = |c1/n1| only inside the mask
    for k in range(nchan):
        s1 = np.abs(c1[k] / n1[k])
        s1[~m1[k] | ~np.isfinite(c1[k])] = np.nan
        row = t[(t["kind"] == "s1") & (t["chan_index"] == k)][0]
        assert row["n_finite"] == np.count_nonzero(np.isfinite(s1))
        assert row["contour"] == False  # noqa: E712
    c1rows = t[t["kind"] == "c1"]
    assert list(c1rows["contour"]) == [bool(m1[k].any()) for k in range(nchan)]

    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        qacsp.plot_cube_show_channel_maps(infile=files["cube_file"], outfile_root=root,
                                          stage="imaging", cube_show=cs, overwrite=False)


def test_channel_maps_without_noise_and_residual(tmp_path):
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=4, residual=False)
    files.pop("noise_file")
    root = str(tmp_path / "cube_show_channel_maps")
    out = qacsp.plot_cube_show_channel_maps(infile=files["cube_file"], outfile_root=root,
                                            stage="postprocess", mask_file=files["mask_file"])
    t = Table.read(out)
    assert list(t["kind"]) == ["c1"] * 4


def test_channel_maps_without_mask(tmp_path):
    """Fixed (#38): without a mask, s1 and t1 are not blanked."""
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=4)
    mask_file = files.pop("mask_file")
    root = str(tmp_path / "cube_show_channel_maps")
    cube = files.pop("cube_file")
    out = qacsp.plot_cube_show_channel_maps(infile=cube, outfile_root=root,
                                            stage="imaging", **files)
    t = Table.read(out)
    assert not t.meta["has_mask"]
    c1 = fits.getdata(cube).astype(np.float32)
    n1 = fits.getdata(files["noise_file"]).astype(np.float32)
    for k in range(4):
        row = t[(t["kind"] == "s1") & (t["chan_index"] == k)][0]
        with np.errstate(all="ignore"):
            s1 = np.abs(c1[k] / n1[k])
        assert row["n_finite"] == np.count_nonzero(np.isfinite(s1))
        assert row["n_mask"] == 0
        row_t1 = t[(t["kind"] == "t1") & (t["chan_index"] == k)][0]
        assert (row["n_finite"] > 0) == (row_t1["n_finite"] > 0) == np.isfinite(c1[k]).any()
    assert os.path.isfile(mask_file)


def test_missing_residual_file_not_used(tmp_path):
    """Review of #76: a residual path whose file is missing is not
    loaded, and the plots don't ask for r1 statistics (KeyError
    'r1_percentiles' before)."""
    from phangsPipeline import utilsQAChannelPanels as qacp
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=4, residual=False)
    files["residual_file"] = str(tmp_path / "missing_residual.fits")
    files["pb_file"] = ""
    cube = files["cube_file"]
    cs = qacsp.CubeShowData(**files)
    assert "r1_stats" not in cs.stats()
    out = qacsp.plot_cube_show_channel_maps(infile=cube, outfile_root=str(tmp_path / "maps"),
                                            stage="imaging", cube_show=cs)
    t = Table.read(out)
    assert set(t["kind"]) == {"c1", "s1", "n1"}
    out = qacp.plot_channel_panels(infile=cube, outfile_root=str(tmp_path / "panels"),
                                   stage="imaging", cube_show=cs)
    t = Table.read(out)
    assert not t.meta["has_residual"]
    assert not any("residual" in c.lower() for c in t.colnames if "figure" in t[c].meta)


@pytest.mark.parametrize("bad", ["equal", "nan"])
def test_bad_end_velocities_do_not_fail_savefig(cube_show, bad):
    """Review of #76: the velocity axis functions run only in savefig;
    equal or NaN end velocities must not fail the density spectra or
    rms_per_channel."""
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    cstr = cs.stats()
    v = np.array(cstr["vchans"], dtype=float)
    if bad == "equal":
        v[:] = 1000.0
    else:
        v[0] = v[-1] = np.nan
    cstr["vchans"] = v
    assert qacsp.plot_cube_show_density(infile=files["cube_file"],
                                        outfile_root=str(tmp_path / "d"), stage="imaging",
                                        cube_show=cs, variant="c1_stats_per_channel")
    assert qacsp.plot_cube_show_rms_per_channel(infile=files["cube_file"],
                                                outfile_root=str(tmp_path / "r"),
                                                stage="imaging", cube_show=cs)


def test_density_setup_error_fails_only_that_variant(tmp_path, monkeypatch):
    """Review of #76 (optional): an error in the setup of one density
    spectrum fails that check only, not the histograms of the pass."""
    from phangsPipeline import utilsQACubeShow as qacs
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path)
    orig = qacs.density_spectrum_setup

    def broken(cstr, key, mask, zoom):
        if key == "r1":
            raise ValueError("setup broken")
        return orig(cstr, key, mask, zoom)

    monkeypatch.setattr(qacs, "density_spectrum_setup", broken)
    cs = qacsp.CubeShowData(**files)
    with pytest.raises(ValueError, match="setup broken"):
        qacsp.plot_cube_show_density(infile=files["cube_file"], outfile_root=str(tmp_path / "r"),
                                     stage="imaging", cube_show=cs,
                                     variant="r1_stats_per_channel")
    assert qacsp.plot_cube_show_density(infile=files["cube_file"],
                                        outfile_root=str(tmp_path / "c"), stage="imaging",
                                        cube_show=cs, variant="c1_stats_per_channel")
    assert qacsp.plot_cube_show_datahisto(infile=files["cube_file"],
                                          outfile_root=str(tmp_path / "h"), stage="imaging",
                                          cube_show=cs)


def test_nbins_count_finite_values_only(tmp_path):
    """The number of bins counts the finite values, not the NaN pixels
    (#37; the original and IDL n_elements count them all)."""
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    nchan, ny, nx = 10, 60, 60
    rng = np.random.default_rng(5)
    data = rng.normal(size=(nchan, ny, nx)).astype(np.float32)
    data[:, :, 6:] = np.nan                 # 90 % NaN, like a padded cube
    noise = np.abs(rng.normal(1.0, 0.1, (nchan, ny, nx))).astype(np.float32)
    noise[:, :30, :] = np.nan
    resid = rng.normal(size=(nchan, ny, nx)).astype(np.float32)
    resid[:, 40:, :] = np.nan
    hdr = _header(nchan, ny, nx)
    cube = _write(tmp_path / "c.fits", data, hdr)
    nfile = _write(tmp_path / "n.fits", noise, hdr)
    rfile = _write(tmp_path / "r.fits", resid, hdr)
    cs = qacsp.CubeShowData(cube_file=cube, noise_file=nfile, residual_file=rfile,
                            max_samples=None)
    hists = cs.histograms()
    assert hists["data"]["nbins"] == 10            # round(3600 / 1e3) -> 10; with NaN: 36
    assert hists["resid"]["nbins"] == round(24000 / 1e3)   # 24; with NaN: 36
    assert hists["noise"]["nbins"] == 10           # round(18000 / 1e4) = 2 -> 10
    assert hists["avnoise"]["nbins"] == 10         # 1800 finite map pixels -> 10; with NaN: 10
    # Sums of the counts are the finite values
    assert hists["data"]["counts"]["all"].sum() == 3600
    assert hists["resid"]["counts"]["all"].sum() == 24000


def test_labels_and_legend(cube_show, monkeypatch):
    """y labels 'Fraction of pixels'; residshisto legend colours match the
    curves (black all, blue quarter, green signal-free); the noise plots
    use the noise unit (#37)."""
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    cs, files, tmp_path = cube_show
    seen = {}
    orig = qacsp._draw_histogram

    def spy(hist, curves, xr, yr, bunit, ylabel, text, text_kw, legend=None):
        seen[len(seen)] = dict(curves=curves, bunit=bunit, ylabel=ylabel, legend=legend)
        return orig(hist, curves, xr, yr, bunit, ylabel, text, text_kw, legend=legend)

    monkeypatch.setattr(qacsp, "_draw_histogram", spy)
    for name in ["datahisto", "residshisto", "noisehisto", "avnoisehisto"]:
        getattr(qacsp, "plot_cube_show_" + name)(
            infile=files["cube_file"], outfile_root=str(tmp_path / name), stage="imaging",
            cube_show=cs)
    assert [v["ylabel"] for v in seen.values()] == ["Fraction of pixels"] * 4
    resid = seen[1]
    colours = {name: colour for name, colour, _ in resid["curves"]}
    assert colours == {"all": "black", "quarter": "blue", "signal_free": "green"}
    assert resid["legend"] == [("Residuals", "black"), ("Residuals Q", "blue"),
                               ("Signal-free Cube", "green")]
    assert seen[2]["bunit"] == seen[3]["bunit"] == cs.stats()["n1_bunit"] == "K"


def test_noise_plots_labelled_with_noise_unit(tmp_path, monkeypatch):
    """An unconvertible noise cube: the noise plots are labelled with the
    noise unit, not the data unit (#37)."""
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, residual=False)
    data = fits.getdata(files["cube_file"])
    cube = _write(tmp_path / "jy.fits", data, _header(8, 20, 24, bunit="Jy/beam", beam=False))
    cs = qacsp.CubeShowData(cube_file=cube, noise_file=files["noise_file"], max_samples=None)
    labels = []
    orig = qacsp._draw_histogram

    def spy(hist, curves, xr, yr, bunit, *a, **kw):
        labels.append(bunit)
        return orig(hist, curves, xr, yr, bunit, *a, **kw)

    monkeypatch.setattr(qacsp, "_draw_histogram", spy)
    root = str(tmp_path / "noisehisto")
    qacsp.plot_cube_show_noisehisto(infile=cube, outfile_root=root, stage="imaging",
                                    cube_show=cs)
    qacsp.plot_cube_show_datahisto(infile=cube, outfile_root=str(tmp_path / "d"),
                                   stage="imaging", cube_show=cs)
    assert labels == ["K", "Jy/beam"]
    t = Table.read(root + ".ecsv")
    assert t.meta["noise_bunit"] == "K" and t.meta["bunit"] == "Jy/beam"
    assert any("own unit" in n for n in t.meta["notes"])
