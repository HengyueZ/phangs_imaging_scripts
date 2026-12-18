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
    assert field.getcol("PHASE_DIR").shape == (3, 1, 2)


def test_get_ms_info_as_original(fake_ms):
    """The info of the original get_ms_info, bugs included (#53 bugs 2 and 4)."""

    path, ms = fake_ms()
    info = utilsQAMS.get_ms_info(path)

    assert info["num_rows"] == 50
    # Window i: range over windows i..N-1 (getcol's startrow), bug 2
    assert [s["freq_min"] for s in info["spw"]] == [230.0e9, 232.0e9, 234.0e9]
    assert [s["freq_max"] for s in info["spw"]] == [234.003e9] * 3
    assert info["spw"][0]["num_channels"] == 4

    field = info["fields"][1]
    assert field["ra"] == ms["FIELD"]["PHASE_DIR"][1, 0, 0]
    assert field["dec_deg"] == np.degrees(ms["FIELD"]["PHASE_DIR"][1, 0, 1])

    assert info["antenna_summary"] == {"total": 5, "num_12m": 4, "num_7m": 1}
    assert [a["type"] for a in info["antennas"]] == ["12m"] * 4 + ["7m"]

    # All pairs of antennas in the ANTENNA table (bug 4)
    pos = ms["ANTENNA"]["POSITION"]
    lengths = [np.sqrt(np.sum((pos[i] - pos[j])**2)) for i in range(5) for j in range(i + 1, 5)]
    assert info["baselines"]["num_baselines"] == 10
    assert info["baselines"]["max"] == max(lengths)
    assert info["baselines"]["median"] == info["baselines"]["percentile_50"]

    assert info["observations"][0]["duration_hours"] == 2.0


def test_get_ms_info_windows_of_different_lengths(fake_ms):
    """Windows with different numbers of channels: no frequency range but the last (bug 2 kept)."""

    path, _ = fake_ms(same_nchan=False)
    info = utilsQAMS.get_ms_info(path)

    assert ["freq_min" in s for s in info["spw"]] == [False, False, True]
    assert info["spw"][1]["num_channels"] == 8


def test_get_uv_coverage_three_points(fake_ms):
    """UVW read row first but used as (3, nrow): three points, the first three rows (#53 bug 1)."""

    path, ms = fake_ms()
    uv = utilsQAMS.get_uv_coverage(path)
    uvw = ms["MAIN"]["UVW"]

    assert uv["num_points"] == 3
    assert uv["u"] == uvw[0].tolist()
    assert uv["v"] == uvw[1].tolist()
    assert uv["uv_distance_max"] == float(np.max(np.sqrt(uvw[0]**2 + uvw[1]**2)))

    stats = utilsQAMS.calculate_uv_stats(uv)
    assert stats["num_points"] == 3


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
    assert tab.meta["stats"]["uv_coverage"]["num_points"] == 3
    assert tab.meta["stats"]["spectral_windows"]["spw_info"][0]["freq_range_ghz"] == [230.0, 234.003]

    for check in ["uv_coverage", "field_coverage", "spw_coverage", "baseline_distribution"]:
        png = getattr(utilsQAMS, "plot_" + check)(infile=path, outfile_root=out + check,
                                                   ms_data=ms_data)
        assert png == out + check + ".png"
        assert os.path.isfile(png)

    tab = Table.read(out + "uv_coverage.ecsv")
    assert len(tab) == 3
    assert tab.meta["title"] == "UV Coverage - uid_test_ms"

    tab = Table.read(out + "field_coverage.ecsv")
    assert list(tab["name"]) == ["NGC1097_0", "NGC1097_1", "NGC1097_2"]
    assert tab.meta["radius_deg"] == 60.0 / 3600.0

    tab = Table.read(out + "spw_coverage.ecsv")
    assert list(tab["bandwidth_ghz"]) == pytest.approx([4.003, 2.003, 0.003])

    tab = Table.read(out + "baseline_distribution.ecsv")
    assert len(tab) == 10
    assert tab.meta["baselines"]["num_baselines"] == 10
    assert list(tab["name1"][:4]) == ["DA00"] * 4


def test_spw_coverage_axes_not_rescaled(fake_ms, tmp_path):
    """The original adds the bars as patches without rescaling: the x axis stays 0-1 GHz (bug kept)."""

    pytest.importorskip("matplotlib")
    import matplotlib.figure

    path, _ = fake_ms()
    seen = {}
    orig = matplotlib.figure.Figure.savefig

    def savefig(self, *args, **kwargs):
        seen["xlim"] = self.axes[0].get_xlim()
        return orig(self, *args, **kwargs)

    matplotlib.figure.Figure.savefig = savefig
    try:
        utilsQAMS.plot_spw_coverage(infile=path, outfile_root=str(tmp_path / "spw"))
    finally:
        matplotlib.figure.Figure.savefig = orig
    assert seen["xlim"] == (0.0, 1.0)


def test_skipped_checks(fake_ms, tmp_path):
    """No fields, no spectral windows or fewer than two antennas: skipped, with the reason."""

    path, ms = fake_ms()
    for key in ["NAME", "CODE", "PHASE_DIR"]:
        ms["FIELD"][key] = ms["FIELD"][key][:0]
    for key in list(ms["SPECTRAL_WINDOW"]):
        ms["SPECTRAL_WINDOW"][key] = ms["SPECTRAL_WINDOW"][key][:0]
    for key in list(ms["ANTENNA"]):
        ms["ANTENNA"][key] = ms["ANTENNA"][key][:1]

    ms_data = utilsQAMS.MSData(path)
    for check, reason in [("field_coverage", "no fields"), ("spw_coverage", "no spectral windows"),
                          ("baseline_distribution", "no baselines")]:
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
