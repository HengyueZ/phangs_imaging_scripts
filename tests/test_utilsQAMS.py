"""Tests of the MS QA (utilsQAMS, issues #53-#57) on fake measurement sets (no CASA)."""

import os
import sys

import numpy as np
import pytest
from astropy.table import Table

from phangsPipeline import utilsQA, utilsQAMS

from . import qa_ms_fakes as fakes


@pytest.fixture
def fake_ms(tmp_path, monkeypatch):
    """A fake MS read through CasacoreOrderTable; returns (path, columns)."""

    def make(same_nchan=True, **kwargs):
        ms = fakes.make_fake_ms(same_nchan=same_nchan, **kwargs)
        path = fakes.write_fake_ms_dir(str(tmp_path / "uid_test.ms"))
        monkeypatch.setattr(utilsQAMS, "table_factory", fakes.casatools_factory(ms, path))
        return path, ms
    return make


def test_casacore_order_table_reverses_axes(tmp_path, monkeypatch):
    """casatools returns the row last; the reader gives python-casacore's row-first order."""

    ms = fakes.make_fake_ms()
    path = str(tmp_path / "x.ms")
    tb = utilsQAMS.CasacoreOrderTable(path, tb=fakes.FakeCasatoolsTool(ms, path))
    raw = fakes.FakeCasatoolsTool(ms, path)
    raw.open(path)
    assert raw.getcol("UVW").shape == (3, 50)
    assert tb.getcol("UVW").shape == (50, 3)
    np.testing.assert_array_equal(tb.getcol("UVW"), ms["MAIN"]["UVW"])

    # A subtable keyword ('Table: /path/FIELD') is opened as the path
    opened = []
    monkeypatch.setattr(utilsQAMS, "table_factory", lambda p: opened.append(p) or p)
    utilsQAMS.table(tb.getkeyword("FIELD"))
    assert opened == [os.path.join(path, "FIELD")]

    field = utilsQAMS.CasacoreOrderTable(os.path.join(path, "FIELD"),
                                         tb=fakes.FakeCasatoolsTool(ms, path))
    assert field.getcol("PHASE_DIR").shape == (4, 1, 2)


C = 299792458.0


def _cross_rows(ms):
    main = ms["MAIN"]
    return main["ANTENNA1"] != main["ANTENNA2"]


def test_spectral_windows_from_their_own_rows(fake_ms):
    """Each window's frequencies come from its own row, with channel edges (#58);
    windows of different lengths are read too; the WVR window isn't in the data."""

    for same_nchan in (True, False):
        path, ms = fake_ms(same_nchan=same_nchan)
        info = utilsQAMS.get_ms_info(path)

        assert info["read_errors"] == {}
        spw = info["spw"]
        for s, freq in zip(spw, ms["SPECTRAL_WINDOW"]["CHAN_FREQ"]):
            assert s["freq_min"] == freq[0] - 0.5e6
            assert s["freq_max"] == freq[-1] + 0.5e6
            assert s["channel_width"] == 1.0e6
            assert s["centre_frequency"] == (s["freq_min"] + s["freq_max"]) / 2
        assert [s["num_channels"] for s in spw] == list(ms["SPECTRAL_WINDOW"]["NUM_CHAN"])
        assert [s["in_data"] for s in spw] == [True, True, True, False]


def test_baselines_from_the_data(fake_ms):
    """The baselines are the antenna pairs of the cross-correlation rows (#58): (3, 4)
    is never correlated, so 9 of the 10 pairs; the median is given once."""

    path, ms = fake_ms()
    info, baselines = utilsQAMS.get_ms_info(path, return_baseline_table=True)

    pairs = [(i, j) for i, j in fakes.ROW_PAIRS if i != j]
    assert sorted(zip(baselines["antenna1"], baselines["antenna2"])) == sorted(pairs)
    pos = ms["ANTENNA"]["POSITION"]
    lengths = [np.sqrt(np.sum((pos[i] - pos[j])**2)) for i, j in sorted(pairs)]
    np.testing.assert_allclose(baselines["length"], lengths)
    assert info["baselines"]["num_baselines"] == 9
    assert info["baselines"]["max"] == pytest.approx(max(lengths))
    assert info["baselines"]["median"] == pytest.approx(np.median(lengths))
    assert "percentile_50" not in info["baselines"]
    assert all(a["in_data"] for a in info["antennas"])


def test_uv_coverage_all_cross_rows(fake_ms):
    """Every cross-correlation row, in the reader's axis order, with exact statistics in m
    and in kλ at each row's window frequency; the same in any chunk size (#58)."""

    path, ms = fake_ms()
    info, _, sample = utilsQAMS.read_ms(path)
    uv = info["uv_coverage"]

    cross = _cross_rows(ms)
    uvw = ms["MAIN"]["UVW"][cross]
    centre = [(f[0] + f[-1]) / 2 for f in ms["SPECTRAL_WINDOW"]["CHAN_FREQ"]]
    freq = np.array(centre)[ms["MAIN"]["DATA_DESC_ID"][cross]]
    dist = np.hypot(uvw[:, 0], uvw[:, 1])

    assert uv["num_rows"] == 50
    assert uv["num_cross_rows"] == cross.sum()
    assert uv["num_auto_rows"] == (~cross).sum()
    assert uv["num_points"] == cross.sum()
    for key, values in [("uv_distance_m", dist), ("uv_distance_klambda", dist * freq / C / 1e3)]:
        assert uv[key]["min"] == pytest.approx(values.min())
        assert uv[key]["max"] == pytest.approx(values.max())
        assert uv[key]["mean"] == pytest.approx(values.mean())
        assert uv[key]["std"] == pytest.approx(values.std())
        assert uv[key]["median"] == pytest.approx(np.median(values))
    np.testing.assert_array_equal(np.sort(sample["u"]), np.sort(uvw[:, 0]))

    chunked, _, _ = utilsQAMS.read_ms(path, chunk_rows=7)
    for key in ["uv_distance_m", "uv_distance_klambda"]:
        for stat in ["min", "max", "mean", "std", "median"]:
            assert chunked["uv_coverage"][key][stat] == pytest.approx(uv[key][stat])


def test_uv_sample_seeded(fake_ms):
    """Above max_points, the plotted points are a seeded sample: the same on every read."""

    path, ms = fake_ms(nrow=400)
    first = utilsQAMS.read_ms(path, max_points=20)
    again = utilsQAMS.read_ms(path, max_points=20, chunk_rows=33)
    other = utilsQAMS.read_ms(path, max_points=20, seed=5)

    assert first[0]["uv_coverage"]["num_points"] == 20
    np.testing.assert_array_equal(first[2]["u"], again[2]["u"])
    assert not np.array_equal(first[2]["u"], other[2]["u"])
    # Only cross-correlations
    cross_u = ms["MAIN"]["UVW"][_cross_rows(ms), 0]
    assert np.all(np.isin(first[2]["u"], cross_u))


def test_target_fields_and_primary_beam(fake_ms):
    """Fields with an OBSERVE_TARGET state are targets, the calibrator isn't; the primary
    beam is 1.13 λ/D at the median frequency of the science windows (no WVR) (#58)."""

    path, ms = fake_ms()
    info = utilsQAMS.get_ms_info(path)

    assert [f["target"] for f in info["fields"]] == [True, True, True, False]
    assert [f["in_data"] for f in info["fields"]] == [True] * 4

    beam = info["primary_beam"]
    centre = [(f[0] + f[-1]) / 2 for f in ms["SPECTRAL_WINDOW"]["CHAN_FREQ"][:3]]
    assert beam["spw_ids"] == [0, 1, 2]
    assert beam["frequency_hz"] == pytest.approx(np.median(centre))
    assert beam["dish_diameter_m"] == 12.0
    fwhm = 1.13 * C / np.median(centre) / 12.0
    assert beam["radius_arcsec"] == pytest.approx(np.degrees(fwhm) * 3600 / 2)
    assert 12 < beam["radius_arcsec"] < 13  # FWHM 25.1" at 232 GHz


def test_without_states_all_fields_are_targets(fake_ms):
    """An MS without states (e.g. simulated): every field in the data is a target."""

    path, ms = fake_ms()
    ms["STATE"]["OBS_MODE"] = []
    info = utilsQAMS.get_ms_info(path)
    assert [f["target"] for f in info["fields"]] == [True] * 4


def test_without_casatools(tmp_path, monkeypatch):
    """Without casatools the reader returns an error, and the checks fail with it."""

    monkeypatch.setattr(utilsQAMS, "table_factory", None)
    monkeypatch.setattr(utilsQAMS, "_check_casatools", lambda: False)
    path = fakes.write_fake_ms_dir(str(tmp_path / "x.ms"))

    assert utilsQAMS.get_ms_info(path) == {"error": "casatools not available"}
    with pytest.raises(RuntimeError, match="casatools not available"):
        utilsQAMS.write_ms_info(infile=path, outfile_root=str(tmp_path / "ms_info"))


@pytest.mark.parametrize("error", [RuntimeError("measures data not found"),
                                   OSError("libcasacore.so: cannot open shared object file"),
                                   ImportError("No module named 'casatools'")])
def test_check_casatools_any_import_error(monkeypatch, caplog, error):
    """Any error on importing casatools means "not available", not a crash (review of #70)."""

    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "casatools":
            raise error
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(utilsQAMS, "table_factory", None)
    monkeypatch.delitem(sys.modules, "casatools", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with caplog.at_level("WARNING"):
        assert utilsQAMS._check_casatools() is False
    assert "casatools not usable" in caplog.text


def test_read_errors_fail_the_checks_that_need_them(fake_ms, tmp_path):
    """A subtable that can't be read is recorded, and fails the checks that need it,
    with the reason (#58); ms_info is still written; the other checks run."""

    pytest.importorskip("matplotlib")

    path, ms = fake_ms()
    del ms["FIELD"]
    ms_data = utilsQAMS.MSData(path)
    out = str(tmp_path / "qa") + "/"

    assert "field" in ms_data.info["read_errors"]
    with pytest.raises(RuntimeError, match="Could not read the field"):
        utilsQAMS.write_ms_info(infile=path, outfile_root=out + "ms_info", ms_data=ms_data)
    assert os.path.isfile(out + "ms_info.ecsv")
    with pytest.raises(RuntimeError, match="Could not read the field"):
        utilsQAMS.plot_field_coverage(infile=path, outfile_root=out + "field", ms_data=ms_data)
    for check in ["uv_coverage", "spw_coverage", "baseline_distribution"]:
        assert os.path.isfile(getattr(utilsQAMS, "plot_" + check)(
            infile=path, outfile_root=out + check, ms_data=ms_data))


def test_no_primary_beam_fails_only_field_coverage(fake_ms, tmp_path):
    """A dish diameter of 0 gives no primary beam: only field_coverage fails, not all five checks (review of #71)."""

    pytest.importorskip("matplotlib")

    path, ms = fake_ms()
    ms["ANTENNA"]["DISH_DIAMETER"] = np.zeros_like(ms["ANTENNA"]["DISH_DIAMETER"])
    ms_data = utilsQAMS.MSData(path)
    out = str(tmp_path / "qa") + "/"

    assert "primary_beam" not in ms_data.info
    with pytest.raises(RuntimeError, match="no frequency or dish diameter"):
        utilsQAMS.plot_field_coverage(infile=path, outfile_root=out + "field", ms_data=ms_data)
    assert os.path.isfile(utilsQAMS.write_ms_info(infile=path, outfile_root=out + "ms_info",
                                                  ms_data=ms_data))
    for check in ["uv_coverage", "spw_coverage", "baseline_distribution"]:
        assert os.path.isfile(getattr(utilsQAMS, "plot_" + check)(
            infile=path, outfile_root=out + check, ms_data=ms_data))


def test_failed_read_is_not_repeated(tmp_path, monkeypatch):
    """A read that raised is kept and raised again, not repeated by every check (review of #71)."""

    calls = []

    def failing_read(infile):
        calls.append(infile)
        raise IOError("cannot open " + infile)

    monkeypatch.setattr(utilsQAMS, "read_ms", failing_read)
    ms_data = utilsQAMS.MSData(str(tmp_path / "x.ms"))

    for _ in range(3):
        with pytest.raises(IOError, match="cannot open"):
            ms_data.info
    assert len(calls) == 1


def test_main_table_closed_when_reading_fails(tmp_path, monkeypatch):
    """The main table is closed, and the read finishes, when its row count can't be read (review of #71)."""

    ms = fakes.make_fake_ms()
    path = fakes.write_fake_ms_dir(str(tmp_path / "x.ms"))
    opened, closed = [], []

    class Tool(fakes.FakeCasatoolsTool):
        def open(self, p, nomodify=True):
            super().open(p, nomodify)
            opened.append(self._name)

        def nrows(self):
            if self._name == "MAIN":
                raise RuntimeError("table is locked")
            return super().nrows()

        def close(self):
            closed.append(self._name)
            super().close()

    monkeypatch.setattr(utilsQAMS, "table_factory",
                        lambda p: utilsQAMS.CasacoreOrderTable(p, tb=Tool(ms, path)))

    info, _, _ = utilsQAMS.read_ms(path)

    assert "main" in info["read_errors"]
    assert "num_rows" in info["read_errors"]
    assert opened.count("MAIN") == closed.count("MAIN") == 1


def test_uv_coverage_without_valid_frequency(fake_ms, tmp_path):
    """No cross-correlation row with a valid frequency fails with the reason, not a KeyError (review of #71)."""

    pytest.importorskip("matplotlib")

    path, ms = fake_ms()
    ms["MAIN"]["DATA_DESC_ID"] = np.full_like(ms["MAIN"]["DATA_DESC_ID"], 99)

    with pytest.raises(RuntimeError, match="no uv points with a valid frequency"):
        utilsQAMS.plot_uv_coverage(infile=path, outfile_root=str(tmp_path / "uv"))


def test_plot_closes_its_figure_on_error(fake_ms, tmp_path, monkeypatch):
    """A plot that fails before saving closes its figure (review of #71)."""

    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    path, _ = fake_ms()

    def failing_save(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(utilsQA, "save_qa_plot", failing_save)
    before = set(plt.get_fignums())

    for check in ["uv_coverage", "field_coverage", "spw_coverage", "baseline_distribution"]:
        with pytest.raises(OSError, match="disk full"):
            getattr(utilsQAMS, "plot_" + check)(infile=path, outfile_root=str(tmp_path / check))
    assert set(plt.get_fignums()) == before


def test_checks_write_plots_and_tables(fake_ms, tmp_path):
    """Every check writes its PNG and ECSV; the MS is read once for all."""

    pytest.importorskip("matplotlib")

    path, ms = fake_ms()
    ms_data = utilsQAMS.MSData(path)
    out = str(tmp_path / "qa") + "/"

    table_file = utilsQAMS.write_ms_info(infile=path, outfile_root=out + "ms_info", ms_data=ms_data)
    tab = Table.read(table_file)
    assert list(tab["type"]) == ["12m"] * 4 + ["7m"]
    assert tab.meta["info"]["num_rows"] == 50
    assert tab.meta["info"]["file_name"] == "uid_test.ms"
    assert tab.meta["stats"]["uv_coverage"]["num_cross_rows"] == _cross_rows(ms).sum()
    assert tab.meta["stats"]["spectral_windows"]["spw_info"][0]["freq_range_ghz"] == \
        pytest.approx([229.9995, 230.0035])
    assert tab.meta["stats"]["primary_beam"]["dish_diameter_m"] == 12.0

    for check in ["uv_coverage", "field_coverage", "spw_coverage", "baseline_distribution"]:
        png = getattr(utilsQAMS, "plot_" + check)(infile=path, outfile_root=out + check,
                                                   ms_data=ms_data)
        assert png == out + check + ".png"
        assert os.path.isfile(png)

    tab = Table.read(out + "uv_coverage.ecsv")
    assert len(tab) == _cross_rows(ms).sum()
    assert tab.meta["title"] == "UV Coverage - uid_test_ms"
    np.testing.assert_allclose(tab["u_klambda"], tab["u"] * tab["frequency"] / C / 1e3)

    tab = Table.read(out + "field_coverage.ecsv")
    assert list(tab["plotted"]) == [True, True, True, False]
    # RA offsets scaled by cos(Dec), in arcsec
    dra = np.degrees(1e-4) * 3600 * np.cos(np.mean(ms["FIELD"]["PHASE_DIR"][:3, 0, 1]))
    assert tab["dra_arcsec"][1] - tab["dra_arcsec"][0] == pytest.approx(dra, rel=1e-6)
    assert tab.meta["primary_beam"]["radius_arcsec"] == pytest.approx(
        np.degrees(1.13 * C / 232.0015e9 / 12.0) * 3600 / 2)

    tab = Table.read(out + "spw_coverage.ecsv")
    assert list(tab["plotted"]) == [True, True, True, False]
    assert list(tab["total_bandwidth"]) == [4.0e6] * 4

    tab = Table.read(out + "baseline_distribution.ecsv")
    assert len(tab) == 9
    assert tab.meta["baselines"]["num_baselines"] == 9


def test_plot_axes(fake_ms, tmp_path):
    """The spw bars and the field circles are inside the axes (the original's patches
    left the spw plot at 0-1 GHz); RA increases to the left (#58)."""

    pytest.importorskip("matplotlib")
    import matplotlib.figure

    path, ms = fake_ms()
    ms_data = utilsQAMS.MSData(path)
    seen = {}
    orig = matplotlib.figure.Figure.savefig

    def savefig(self, *args, **kwargs):
        seen[self.axes[0].get_title().split(" - ")[0]] = (self.axes[0].get_xlim(),
                                                         self.axes[0].get_ylim())
        return orig(self, *args, **kwargs)

    matplotlib.figure.Figure.savefig = savefig
    try:
        utilsQAMS.plot_spw_coverage(infile=path, outfile_root=str(tmp_path / "spw"),
                                    ms_data=ms_data)
        utilsQAMS.plot_field_coverage(infile=path, outfile_root=str(tmp_path / "field"),
                                      ms_data=ms_data)
    finally:
        matplotlib.figure.Figure.savefig = orig

    xlim, _ = seen["Spectral Window Coverage"]
    assert xlim[0] <= 229.9995 and xlim[1] >= 234.0035
    xlim, ylim = seen["Field Coverage"]
    assert xlim[0] > xlim[1]
    tab = Table.read(str(tmp_path / "field.ecsv"))
    radius = tab.meta["primary_beam"]["radius_arcsec"]
    for dx, dy in zip(tab["dra_arcsec"][:3], tab["ddec_arcsec"][:3]):
        assert xlim[1] <= dx - radius and dx + radius <= xlim[0]
        assert ylim[0] <= dy - radius and dy + radius <= ylim[1]


def test_skipped_checks(fake_ms, tmp_path):
    """No fields, no spectral windows or no cross-correlations: skipped, with the reason."""

    path, ms = fake_ms()
    for key in ["NAME", "CODE", "PHASE_DIR"]:
        ms["FIELD"][key] = ms["FIELD"][key][:0]
    for key in list(ms["SPECTRAL_WINDOW"]):
        ms["SPECTRAL_WINDOW"][key] = ms["SPECTRAL_WINDOW"][key][:0]
    ms["MAIN"]["ANTENNA2"] = ms["MAIN"]["ANTENNA1"].copy()

    ms_data = utilsQAMS.MSData(path)
    for check, reason in [("field_coverage", "no fields"), ("spw_coverage", "no spectral windows"),
                          ("baseline_distribution", "no baselines"),
                          ("uv_coverage", "no cross-correlation")]:
        with pytest.raises(utilsQA.QACheckSkipped, match=reason):
            getattr(utilsQAMS, "plot_" + check)(infile=path, outfile_root=str(tmp_path / check),
                                                ms_data=ms_data)


def test_existing_output_skipped(fake_ms, tmp_path):
    """overwrite=False keeps existing output, for the table-only ms_info too."""

    pytest.importorskip("matplotlib")

    path, _ = fake_ms()
    root = str(tmp_path / "qa")
    utilsQAMS.write_ms_info(infile=path, outfile_root=root + "_info")
    utilsQAMS.plot_uv_coverage(infile=path, outfile_root=root + "_uv")
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQAMS.write_ms_info(infile=path, outfile_root=root + "_info", overwrite=False)
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQAMS.plot_uv_coverage(infile=path, outfile_root=root + "_uv", overwrite=False)
