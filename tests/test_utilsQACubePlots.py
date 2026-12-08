"""Tests of the per-cube QA plots in utilsQACubePlots."""

import os

import numpy as np
import pytest
from astropy.table import Table

from .qa_test_utils import write_test_cube


def test_plot_cube_statistics_postprocess(tmp_path):
    """Per-channel stats match numpy on the finite pixels; postprocess saves 4 columns."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    data = write_test_cube(infile)
    outfile_root = str(tmp_path / "qa" / "cube_statistics")

    png_file = utilsQACubePlots.plot_cube_statistics(
        infile=infile, outfile_root=outfile_root, stage="postprocess")

    assert png_file == outfile_root + ".png"
    table = Table.read(outfile_root + ".ecsv")
    assert sorted(table.colnames) == ["channels", "max", "mean", "std"]
    np.testing.assert_array_equal(table["channels"], [0, 1, 2])
    plane = data[0][np.isfinite(data[0])]
    # Exact equality: ECSV writes floats at full precision
    assert table["mean"][0] == float(np.nanmean(plane))
    assert table["std"][1] == float(np.nanstd(data[1]))
    # All-NaN channel gives NaN, not an error
    assert np.isnan(table["max"][2])

    # Existing output is kept, and the check is skipped, unless overwrite is set
    from phangsPipeline import utilsQA
    mtime = os.path.getmtime(outfile_root + ".ecsv")
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQACubePlots.plot_cube_statistics(
            infile=infile, outfile_root=outfile_root, stage="postprocess")
    assert os.path.getmtime(outfile_root + ".ecsv") == mtime

    os.utime(outfile_root + ".ecsv", (mtime - 100, mtime - 100))
    assert utilsQACubePlots.plot_cube_statistics(
        infile=infile, outfile_root=outfile_root, stage="postprocess",
        overwrite=True) == png_file
    assert os.path.getmtime(outfile_root + ".ecsv") > mtime - 100


@pytest.mark.parametrize("shape", [(3, 3), (1, 2, 3, 3)])
def test_open_qa_cube_rejects_non_3d(tmp_path, shape):
    """A 2D or 4D input raises, so the handler records the check as failed."""

    from astropy.io import fits
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "notcube.fits")
    fits.PrimaryHDU(np.zeros(shape, dtype=np.float32)).writeto(infile)

    with pytest.raises(ValueError):
        with utilsQACubePlots.open_qa_cube(infile=infile):
            pass


def test_get_channel_map_indices():
    """Channel selection reproduces the original, including the missing last channels (#11)."""

    from phangsPipeline import utilsQACubePlots

    # 236 channels: step 14, last panel is channel 210
    indices = utilsQACubePlots.get_channel_map_indices(nchan=236, n_channels=16)
    assert indices == list(range(0, 211, 14))
    # 31 channels: step 1, only channels 0-15
    assert utilsQACubePlots.get_channel_map_indices(nchan=31) == list(range(16))
    # Fewer channels than panels: all of them
    assert utilsQACubePlots.get_channel_map_indices(nchan=3) == [0, 1, 2]
    # No panels requested: error, not a division by zero
    with pytest.raises(ValueError):
        utilsQACubePlots.get_channel_map_indices(nchan=3, n_channels=0)


def test_get_channel_map_velocity():
    """Panel velocities reproduce the original arithmetic for each stage (#11)."""

    from astropy.io import fits
    from phangsPipeline import utilsQACubePlots

    # Spectral axis of the NGC 1097 cubes. Expected values for channel
    # 14 as shown by Daizhong's plots (imaging 35.6 km/s, postprocess
    # 1533.6 km/s); the postprocess value is the one in the validated
    # NGC 1097 table.
    header = fits.Header({"CRVAL3": 1569155.544935, "CDELT3": -2540.612880026})

    for crpix3 in [1.0, 10.0]:
        # CRPIX3 is ignored, as in the original (#11). The fix changes this.
        header["CRPIX3"] = crpix3
        vel = utilsQACubePlots.get_channel_map_velocity(header=header, ichan=14, stage="imaging")
        assert vel == pytest.approx(35.568580320364, rel=1e-12)
        vel = utilsQACubePlots.get_channel_map_velocity(header=header, ichan=14, stage="postprocess")
        assert vel == pytest.approx(1533.5869646146357, rel=1e-12)


def test_plot_channel_maps(tmp_path):
    """One table row per panel; an all-NaN channel still gives a plot."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    data = write_test_cube(infile)
    outfile_root = str(tmp_path / "qa" / "channel_maps")

    png_file = utilsQACubePlots.plot_channel_maps(
        infile=infile, outfile_root=outfile_root, stage="postprocess")

    assert png_file == outfile_root + ".png"
    assert os.path.isfile(png_file)
    table = Table.read(outfile_root + ".ecsv")
    assert sorted(table.colnames) == ["channel", "velocity_kms", "vmax", "vmin"]
    np.testing.assert_array_equal(table["channel"], [0, 1, 2])
    assert table["vmin"][1] == float(np.nanpercentile(data[1], 5))
    assert table["vmax"][1] == float(np.nanpercentile(data[1], 95))
    assert np.isnan(table["vmin"][2])
    assert table.meta["stage"] == "postprocess"
    assert table.meta["n_channels"] == 16


def test_plot_beam_info_imaging(tmp_path):
    """Beam values and the imaging-only beam area match the original arithmetic."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    bmaj, bmin, bpa = 0.4 / 3600.0, 0.3 / 3600.0, 30.0
    write_test_cube(infile, beam=(bmaj, bmin, bpa))
    outfile_root = str(tmp_path / "qa" / "beam_info")

    # Compare with the values as stored in the header (FITS cards are text)
    from astropy.io import fits
    header = fits.getheader(infile)
    bmaj, bmin, bpa = header["BMAJ"], header["BMIN"], header["BPA"]
    cdelt1, cdelt2 = header["CDELT1"], header["CDELT2"]

    png_file = utilsQACubePlots.plot_beam_info(
        infile=infile, outfile_root=outfile_root, stage="imaging")

    assert png_file == outfile_root + ".png"
    assert os.path.isfile(png_file)
    table = Table.read(outfile_root + ".ecsv")
    assert len(table) == 1
    assert table["bmaj_arcsec"][0] == bmaj * 3600.0
    assert table["bmin_arcsec"][0] == bmin * 3600.0
    assert table["bpa_deg"][0] == bpa
    beam_area = np.pi * (bmaj * 3600.0) * (bmin * 3600.0) / (4 * np.log(2))
    assert table["beam_area_pix"][0] == beam_area / (abs(cdelt1 * 3600) * abs(cdelt2 * 3600))
    assert table.meta["stage"] == "imaging"


def test_plot_beam_info_postprocess_and_no_beam(tmp_path):
    """Postprocess saves no beam area; a header without a beam raises QACheckSkipped."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQA, utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    write_test_cube(infile, beam=(0.32 / 3600.0, 0.32 / 3600.0, 0.0))
    outfile_root = str(tmp_path / "qa" / "beam_info")
    utilsQACubePlots.plot_beam_info(
        infile=infile, outfile_root=outfile_root, stage="postprocess")
    table = Table.read(outfile_root + ".ecsv")
    assert sorted(table.colnames) == ["bmaj_arcsec", "bmin_arcsec", "bpa_deg"]

    nobeam = str(tmp_path / "nobeam.fits")
    write_test_cube(nobeam)
    with pytest.raises(utilsQA.QACheckSkipped):
        utilsQACubePlots.plot_beam_info(
            infile=nobeam, outfile_root=str(tmp_path / "qa2" / "beam_info"),
            stage="postprocess")
    assert not os.path.exists(tmp_path / "qa2" / "beam_info.png")


def test_compute_beam_area_pix_without_cdelt():
    """Without CDELT the area is inf, as in the original (kept, #7)."""

    from phangsPipeline import utilsQACubePlots

    with np.errstate(divide="ignore"):
        area = utilsQACubePlots.compute_beam_area_pix(
            bmaj_arcsec=0.32, bmin_arcsec=0.32, cdelt1_deg=0.0, cdelt2_deg=0.0)
    assert np.isinf(area)


def test_plot_beam_info_closes_figure_on_error(tmp_path, monkeypatch):
    """If saving fails, the error is raised and the figure is closed."""

    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from phangsPipeline import utilsQA, utilsQACubePlots

    def _failing_save(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(utilsQA, "save_qa_plot", _failing_save)

    infile = str(tmp_path / "cube.fits")
    write_test_cube(infile, beam=(0.32 / 3600.0, 0.32 / 3600.0, 0.0))

    plt.close("all")
    with pytest.raises(OSError):
        utilsQACubePlots.plot_beam_info(
            infile=infile, outfile_root=str(tmp_path / "qa" / "beam_info"), stage="postprocess")
    assert plt.get_fignums() == []


def test_plot_channel_maps_closes_figure_on_error(tmp_path):
    """A cube without RA/Dec axes fails in the plot, and the figure is closed."""

    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from astropy.io import fits
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "nowcs.fits")
    fits.PrimaryHDU(np.ones((3, 4, 4), dtype=np.float32)).writeto(infile)

    plt.close("all")
    with pytest.raises(Exception):
        utilsQACubePlots.plot_channel_maps(
            infile=infile, outfile_root=str(tmp_path / "channel_maps"), stage="imaging")
    assert plt.get_fignums() == []
