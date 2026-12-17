"""Tests for utilsQACubeShowPlots (cube_show histograms, issues #26-#29).

The histograms are compared with the original's computation on full
arrays (diagnostics/cube_show_plots.py: plot_data_histograms,
plot_residuals_histogram, plot_noise_cube_histogram,
plot_avnoise_histogram), with the fixes of issue #37: the IDL inner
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
    orig_stats, orig_hists = qacs.compute_cube_show_stats, qacs.compute_cube_show_histograms

    def count_stats(**kw):
        calls["stats"] += 1
        return orig_stats(**kw)

    def count_hists(*a):
        calls["hists"] += 1
        return orig_hists(*a)

    monkeypatch.setattr(qacs, "compute_cube_show_stats", count_stats)
    monkeypatch.setattr(qacs, "compute_cube_show_histograms", count_hists)
    for name in ["datahisto", "datahisto_zoom", "residshisto", "noisehisto", "avnoisehisto"]:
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
