"""Tests for utilsQAChannelPanels (per-channel panels and step plots of
the diagnostics, issues #34-#36).

The diagnostics are compared with the original's formulas
(diagnostics/channel_panels.py) on the same planes.
"""

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

pytest.importorskip("matplotlib")

from .test_utilsQACubeShow import _cube_set, _header, _write  # noqa: E402


def _pb(tmp_path, nchan, ny, nx, zero=False):
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(yy - ny / 2., xx - nx / 2.)
    pb = np.exp(-(r / 15.) ** 2).astype(np.float32)
    pb[r > 0.4 * min(ny, nx)] = 0.0 if zero else np.nan
    return _write(tmp_path / "pb.fits", np.repeat(pb[None], nchan, 0), _header(nchan, ny, nx))


@pytest.fixture
def imaging(tmp_path):
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=6, ny=40, nx=44)
    files["pb_file"] = _pb(tmp_path, 6, 40, 44)
    cs = qacsp.CubeShowData(max_samples=None, **files)
    return cs, files, tmp_path


def _planes(files, k):
    c1 = fits.getdata(files["cube_file"])[k].astype(np.float32)
    n1 = fits.getdata(files["noise_file"])[k].astype(np.float32)
    m1 = fits.getdata(files["mask_file"])[k] > 0.5
    r1 = fits.getdata(files["residual_file"])[k].astype(np.float32) \
        if "residual_file" in files else None
    pb = fits.getdata(files["pb_file"])[k].astype(np.float32) if "pb_file" in files else None
    return c1, n1, m1, r1, pb


def test_imaging_panels_and_diagnostics(imaging):
    from phangsPipeline import utilsQAChannelPanels as qacp

    cs, files, tmp_path = imaging
    root = str(tmp_path / "imaging_cube_and_mask")
    out = qacp.plot_channel_panels(infile=files["cube_file"], outfile_root=root,
                                   stage="imaging", cube_show=cs)
    assert out == root + ".ecsv"
    t = Table.read(out)
    assert len(t) == 6
    from PIL import Image
    png = os.path.join(root, "Plot_imaging_cube_and_mask_at_channel_0.png")
    assert Image.open(png).size == (2500, 800)
    assert list(t["png_file"]) == ["Plot_imaging_cube_and_mask_at_channel_%d.png" % k
                                   for k in range(6)]

    cstr = cs.stats()
    for k in range(6):
        c1, n1, m1, r1, pb = _planes(files, k)
        row = t[k]
        with np.errstate(all="ignore"):
            assert row["Total image flux"] == float(np.nansum(c1))
            assert row["Total image flux inside mask"] == float(np.nansum(c1[m1 & np.isfinite(c1)]))
            assert row["Total residual flux"] == float(np.nansum(r1))
            rim = np.where(m1, r1, np.nan)
            assert row["RMS in residual inside mask"] == pytest.approx(
                float(np.sqrt(np.nanmean(rim ** 2))), nan_ok=True)
            assert row["Derived noise median"] == float(np.nanmedian(n1))
            # Fixed (#39): fraction of the field of view (finite image pixels)
            fov = np.isfinite(c1)
            if fov.any():
                assert row["Masked areal fraction"] == \
                    np.count_nonzero(m1 & fov) / float(np.count_nonzero(fov))
            else:
                assert np.ma.is_masked(row["Masked areal fraction"])
            assert row["Max pbcorr"] == float(1.0 / np.nanmin(pb))
        assert row["velocity_kms"] == float(cstr["vchans"][k])
        assert row["channel"] == k + 1
    assert t["Total image flux"].meta == {"figure": "total_flux_per_channel",
                                          "label": "total flux"}
    # Fixed (#39): the residual panels take a symmetric range of the residual
    for k in range(6):
        r1 = _planes(files, k)[3]
        lim = float(np.nanmax(np.abs(r1)))
        assert t["residual_vmin"][k] == -lim and t["residual_vmax"][k] == lim
        m1 = _planes(files, k)[2]
        if np.isfinite(r1[m1]).any():
            assert t["residual_in_mask_vmin"][k] == -lim
        else:
            assert np.isnan(t["residual_in_mask_vmin"][k])
    assert np.all(t["mask_vmin"] == 0) and np.all(t["mask_vmax"] == 1)
    assert t.meta["has_mask"] and t.meta["has_residual"]
    assert t.meta["failed_chan_index"] == []

    # The table gives back the original's dicts, keys in order
    diags = qacp.diagnostics_from_table(t)
    ref = qacp.get_imaging_channel_diagnostics(*[_planes(files, 2)[i] for i in (0, 3)],
                                               _planes(files, 2)[2].astype(float),
                                               _planes(files, 2)[4], _planes(files, 2)[1],
                                               velocity=float(cstr["vchans"][2]))
    assert list(diags[2]) == list(ref)
    for key in ref:
        if key != "_velocity_kms":
            assert diags[2][key]["value"] == pytest.approx(ref[key]["value"], nan_ok=True)


def test_imaging_diagnostics_fixed():
    """Fixed (#39): no residual entries without a residual; the areal
    fraction is that of the field of view; pb with 0: Max pbcorr from
    the positive values; no mask entries without a mask."""
    from phangsPipeline import utilsQAChannelPanels as qacp

    image = np.ones((4, 5), dtype=np.float32)
    image[3] = np.nan
    mask = np.zeros((4, 5))
    mask[0, :2] = 1
    mask[3, :] = 1  # outside the field of view
    pb = np.full((4, 5), 0.5, dtype=np.float32)
    pb[0, 0] = 0
    pb[1, 1] = 0.25
    info = qacp.get_imaging_channel_diagnostics(image, None, mask, pb,
                                                np.full((4, 5), np.nan), velocity=1.5)
    assert not any("residual" in q.lower() for q in info)
    assert info["Masked areal fraction"]["value"] == 2 / 15.
    assert info["Max pbcorr"]["value"] == 4.0
    assert "Derived noise median" not in info
    assert info["_velocity_kms"] == 1.5

    info = qacp.get_imaging_channel_diagnostics(image, np.zeros((4, 5)), None, None,
                                                np.full((4, 5), np.nan))
    assert list(info) == ["Total image flux", "Total residual flux", "RMS in residual"]

    assert qacp.max_pbcorr(np.zeros((2, 2))) is None
    assert qacp.max_pbcorr(None) is None
    assert qacp.masked_areal_fraction(mask, np.full((4, 5), np.nan)) is None


def test_panels_without_mask_and_residual(tmp_path):
    """Fixed (#39): N/A mask and residual panels, no such entries; the
    channel is written in the figure; a failing channel doesn't stop
    the others."""
    from phangsPipeline import utilsQAChannelPanels as qacp
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=3, ny=20, nx=24, residual=False)
    files.pop("mask_file")
    files["pb_file"] = _pb(tmp_path, 3, 20, 24)
    for stage in ["imaging", "postprocess"]:
        cs = qacsp.CubeShowData(**files)
        root = str(tmp_path / qacp.PANEL_CHECKS[stage])
        out = qacp.plot_channel_panels(infile=files["cube_file"], outfile_root=root,
                                       stage=stage, cube_show=cs)
        t = Table.read(out)
        assert not t.meta["has_mask"]
        assert not any("mask" in c.lower() and "vm" not in c for c in t.colnames
                       if "figure" in t[c].meta)
        assert not any("residual" in c.lower() for c in t.colnames if "figure" in t[c].meta)
        assert np.all(np.isnan(t["mask_vmin"]))
        for f in t["png_file"]:
            assert os.path.isfile(os.path.join(root, f))

    import matplotlib
    matplotlib.use("Agg")
    texts = []
    orig = qacp._draw_postprocess

    def spy(panels, header, pngfile, label=None):
        texts.append(label)
        if "channel_1." in pngfile:
            raise ValueError("boom")
        return orig(panels, header, pngfile, label=label)

    cs = qacsp.CubeShowData(**files)
    root = str(tmp_path / "pp2")
    qacp._draw_postprocess = spy
    try:
        with pytest.raises(RuntimeError, match=r"\[1\]"):
            qacp.plot_channel_panels(infile=files["cube_file"], outfile_root=root,
                                     stage="postprocess", cube_show=cs)
    finally:
        qacp._draw_postprocess = orig
    assert texts[0].startswith("channel 1 (index 0), ") and texts[0].endswith(" km/s")
    t = Table.read(root + ".ecsv")
    assert len(t) == 3 and t.meta["failed_chan_index"] == [1]
    assert os.path.isfile(os.path.join(root, t["png_file"][2]))
    assert len(cs.channel_diagnostics["diagnostics"]) == 3


def test_step_plots(imaging):
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQAChannelPanels as qacp

    cs, files, tmp_path = imaging
    qacp.plot_channel_panels(infile=files["cube_file"],
                             outfile_root=str(tmp_path / "imaging_cube_and_mask"),
                             stage="imaging", cube_show=cs)
    diags = cs.channel_diagnostics["diagnostics"]
    for tag in qacp.DIAGNOSTIC_FIGURES:
        root = str(tmp_path / ("Plot_diagnostic_info_" + tag))
        png = getattr(qacp, "plot_diagnostic_info_" + tag)(
            infile=files["cube_file"], outfile_root=root, stage="imaging", cube_show=cs)
        assert png == root + ".png"
        t = Table.read(root + ".ecsv")
        assert list(t["chan_index"]) == list(range(6))
        assert list(t["channel"]) == list(range(1, 7))
        names = [c for c in t.colnames if c not in ("chan_index", "channel", "velocity_kms")]
        assert names == [q for q in diags[0] if isinstance(diags[0][q], dict)
                         and diags[0][q]["figure"] == tag]
        np.testing.assert_array_equal(t["velocity_kms"], cs.stats()["vchans"])
        for q in names:
            np.testing.assert_array_equal(t[q], [d[q]["value"] if q in d else np.nan
                                                 for d in diags])
        assert t.meta["linestyles"] == ["-", "--", "-.", ":"][:len(names)]
        unit = {"total_flux_per_channel": " [K x pixel]",
                "total_residual_per_channel": " [K x pixel]",
                "rms_noise_per_channel": " [K]",
                "masked_areal_fraction": " [fraction of the field of view]",
                "max_pbcorr": ""}[tag]
        assert t.meta["ylabel"] == tag.replace("_", " ").capitalize() + unit
    from PIL import Image
    assert Image.open(png).size == (1440, 432)
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        qacp.plot_diagnostic_info_max_pbcorr(infile=files["cube_file"], outfile_root=root,
                                             stage="imaging", cube_show=cs, overwrite=False)


def test_step_plots_without_panels_and_postprocess(tmp_path):
    """The step plots compute the diagnostics themselves if the panel
    check did not run; postprocess without noise has no rms figure, and
    no residual figure; pb with 0 outside: Max pbcorr from the positive
    values (fixed, #39)."""
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQAChannelPanels as qacp
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=4, residual=False)
    files.pop("noise_file")
    files["pb_file"] = _pb(tmp_path, 4, 20, 24, zero=True)
    cs = qacsp.CubeShowData(**files)
    root = str(tmp_path / "Plot_diagnostic_info_total_flux_per_channel")
    assert qacp.plot_diagnostic_info_total_flux_per_channel(
        infile=files["cube_file"], outfile_root=root, stage="postprocess", cube_show=cs)
    t = Table.read(root + ".ecsv")
    assert t.colnames == ["chan_index", "channel", "velocity_kms", "Total image flux",
                          "Total image flux inside mask", "Total image flux outside mask"]
    assert qacp.plot_diagnostic_info_max_pbcorr(
        infile=files["cube_file"], outfile_root=str(tmp_path / "pbcorr"), stage="postprocess",
        cube_show=cs)
    for tag in ["total_residual_per_channel", "rms_noise_per_channel"]:
        with pytest.raises(utilsQA.QACheckSkipped, match="no diagnostic quantity"):
            getattr(qacp, "plot_diagnostic_info_" + tag)(
                infile=files["cube_file"], outfile_root=str(tmp_path / tag),
                stage="postprocess", cube_show=cs)


def test_postprocess_panels(tmp_path):
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQAChannelPanels as qacp
    from phangsPipeline import utilsQACubeShowPlots as qacsp

    files = _cube_set(tmp_path, nchan=3, residual=False)
    files["pb_file"] = _pb(tmp_path, 3, 20, 24)
    cs = qacsp.CubeShowData(**files)
    root = str(tmp_path / "postprocess_cubes")
    out = qacp.plot_channel_panels(infile=files["cube_file"], outfile_root=root,
                                   stage="postprocess", cube_show=cs)
    t = Table.read(out)
    assert "Total residual flux" not in t.colnames
    assert "cube_hist_min" in t.colnames and "residual_vmin" not in t.colnames
    from PIL import Image
    assert Image.open(os.path.join(root, "Plot_postprocess_cubes_at_channel_0.png")).size == \
        (2100, 800)
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        qacp.plot_channel_panels(infile=files["cube_file"], outfile_root=root,
                                 stage="postprocess", cube_show=cs, overwrite=False)
    # A missing PNG remakes the whole set: the ranges of every row
    # survive (PR #68 review: they were NaN for the PNGs kept)
    range_cols = [c for c in t.colnames if c.endswith(("_vmin", "_vmax", "_hist_min",
                                                        "_hist_max"))]
    os.remove(os.path.join(root, "Plot_postprocess_cubes_at_channel_1.png"))
    assert qacp.plot_channel_panels(infile=files["cube_file"], outfile_root=root,
                                    stage="postprocess", cube_show=cs, overwrite=False)
    assert os.path.isfile(os.path.join(root, "Plot_postprocess_cubes_at_channel_1.png"))
    t2 = Table.read(out)
    for c in range_cols:
        np.testing.assert_array_equal(np.asarray(t2[c]), np.asarray(t[c]), err_msg=c)
    # Same with all PNGs there but the ECSV missing
    os.remove(out)
    assert qacp.plot_channel_panels(infile=files["cube_file"], outfile_root=root,
                                    stage="postprocess", cube_show=cs, overwrite=False)
    t3 = Table.read(out)
    for c in range_cols:
        np.testing.assert_array_equal(np.asarray(t3[c]), np.asarray(t[c]), err_msg=c)
