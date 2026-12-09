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

    # With overwrite=False, existing output is kept and the check is skipped
    from phangsPipeline import utilsQA
    mtime = os.path.getmtime(outfile_root + ".ecsv")
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQACubePlots.plot_cube_statistics(
            infile=infile, outfile_root=outfile_root, stage="postprocess",
            overwrite=False)
    assert os.path.getmtime(outfile_root + ".ecsv") == mtime

    # By default (overwrite=True) it is remade
    os.utime(outfile_root + ".ecsv", (mtime - 100, mtime - 100))
    assert utilsQACubePlots.plot_cube_statistics(
        infile=infile, outfile_root=outfile_root, stage="postprocess") == png_file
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


def _write_summary_cube(filename, beam=(1.0e-4, 0.5e-4, 30.0), restfreq=230.538e9, data_obs=True):
    """Write a small cube with the header keywords shown in the summary."""

    from astropy.io import fits

    hdu = fits.PrimaryHDU(np.zeros((2, 3, 4), dtype=np.float32))
    hdu.header["BUNIT"] = "K"
    hdu.header["OBJECT"] = "NGC1097 "
    hdu.header["TELESCOP"] = "ALMA"
    if data_obs:
        hdu.header["DATE-OBS"] = "2019-01-01T00:00:00"
    if beam is not None:
        hdu.header["BMAJ"], hdu.header["BMIN"], hdu.header["BPA"] = beam
    if restfreq is not None:
        hdu.header["RESTFRQ"] = restfreq
    hdu.writeto(filename, overwrite=True)


def test_get_summary_text_imaging(tmp_path):
    """Header values and their formats in the imaging summary."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21.fits")
    _write_summary_cube(infile)

    info = utilsQACubePlots.get_summary_info(infile=infile, stage="imaging")
    associated = utilsQACubePlots.find_summary_associated_files(infile=infile, stage="imaging")
    summary_text, associated_text, shown = utilsQACubePlots.get_summary_text(
        infile=infile, info=info, associated=associated, stage="imaging")

    assert summary_text == (
        "Imaging Cube Summary\n\n"
        "File: gal_C1_co21.fits\n\n"
        "Object: NGC1097\n"
        "Telescope: ALMA\n"
        "Date: 2019-01-01T00:00:00\n\n"
        "Cube Size: 4 x 3 x 2\n"
        "Beam: 0.360\" x 0.180\" @ 30.0°\n"
        "Unit: K\n"
        "Rest Freq: 230.538 GHz\n")
    assert associated_text == "Associated Files:\n\nimaging: ✓ gal_C1_co21.fits\n"
    assert shown["bmin_arcsec"] == pytest.approx(0.18)


def test_get_summary_text_postprocess_minor_axis(tmp_path):
    """Postprocess shows a minor axis of 0, as in the original (issue #15)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21_pbcorr_trimmed_k.fits")
    _write_summary_cube(infile)

    info = utilsQACubePlots.get_summary_info(infile=infile, stage="postprocess")
    assert info["beam_min_arcsec"] == pytest.approx(0.18)

    summary_text, _, shown = utilsQACubePlots.get_summary_text(
        infile=infile, info=info,
        associated={"postprocess": infile, "pb": None}, stage="postprocess")

    assert summary_text.startswith("Postprocess Cube Summary\n\n")
    assert "Beam: 0.360\" x 0.000\" @ 30.0°\n" in summary_text
    assert shown["bmin_arcsec"] == 0


def test_get_summary_text_no_beam_no_restfreq(tmp_path):
    """Without beam, RESTFRQ and DATE-OBS: beam 0, no rest frequency line, empty date."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    _write_summary_cube(infile, beam=None, restfreq=None, data_obs=False)

    info = utilsQACubePlots.get_summary_info(infile=infile, stage="imaging")
    summary_text, _, _ = utilsQACubePlots.get_summary_text(
        infile=infile, info=info, associated={"imaging": infile}, stage="imaging")

    assert "Beam: 0.000\" x 0.000\" @ 0.0°\n" in summary_text
    assert "Date: \n\n" in summary_text
    assert "Rest Freq" not in summary_text


def test_get_summary_info_unreadable(tmp_path):
    """An unreadable file gives the defaults of the original (N/A and 0)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "empty.fits")
    open(infile, "w").close()

    info = utilsQACubePlots.get_summary_info(infile=infile, stage="imaging")
    assert info == {}

    summary_text, _, shown = utilsQACubePlots.get_summary_text(
        infile=infile, info=info, associated={"imaging": infile}, stage="imaging")
    assert "Object: N/A\n" in summary_text
    assert "Cube Size: 0 x 0 x 0\n" in summary_text
    assert shown["bunit"] == "N/A"


def test_find_summary_associated_files_imaging(tmp_path):
    """Imaging: name patterns of the original, including the '_image' fallback."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21.fits")
    for suffix in ["", "_residual", "_pb"]:
        open(str(tmp_path / ("gal_C1_co21" + suffix + ".fits")), "w").close()

    associated = utilsQACubePlots.find_summary_associated_files(infile=infile, stage="imaging")
    assert list(associated) == ["imaging", "residual", "mask", "pb", "model", "psf", "weight"]
    assert associated["residual"] == str(tmp_path / "gal_C1_co21_residual.fits")
    assert associated["pb"] == str(tmp_path / "gal_C1_co21_pb.fits")
    assert associated["mask"] is None

    # Files of a *_image cube are also looked for without '_image'
    infile2 = str(tmp_path / "gal_C1_co21_image.fits")
    associated = utilsQACubePlots.find_summary_associated_files(infile=infile2, stage="imaging")
    assert associated["residual"] == str(tmp_path / "gal_C1_co21_residual.fits")


def test_find_summary_associated_files_postprocess(tmp_path):
    """Postprocess: the pipeline's _trimmed_pb file is not found, as in the original (issue #15)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21_pbcorr_trimmed_k.fits")
    open(str(tmp_path / "gal_C1_co21_trimmed_pb.fits"), "w").close()

    associated = utilsQACubePlots.find_summary_associated_files(infile=infile, stage="postprocess")
    assert associated == {"postprocess": infile, "pb": None}

    # The original's first pattern, <cube>_pb.fits, is found
    open(str(tmp_path / "gal_C1_co21_pbcorr_trimmed_k_pb.fits"), "w").close()
    associated = utilsQACubePlots.find_summary_associated_files(infile=infile, stage="postprocess")
    assert associated["pb"] == str(tmp_path / "gal_C1_co21_pbcorr_trimmed_k_pb.fits")


def test_find_summary_associated_files_postprocess_both_pb(tmp_path):
    """Postprocess: if both pb patterns exist, the second one is listed, as in the original."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21_pbcorr_trimmed.fits")
    first = str(tmp_path / "gal_C1_co21_pbcorr_trimmed_pb.fits")
    # The second pattern removes "_pbcorr" and "_trimm" (leaving "co21ed")
    second = str(tmp_path / "gal_C1_co21ed_pb.fits")
    open(first, "w").close()
    open(second, "w").close()

    associated = utilsQACubePlots.find_summary_associated_files(infile=infile, stage="postprocess")
    assert associated["pb"] == second


@pytest.mark.parametrize("stage", ["imaging", "postprocess"])
def test_plot_summary(tmp_path, stage):
    """The summary PNG and ECSV are written with the values shown."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21.fits")
    _write_summary_cube(infile)
    open(str(tmp_path / "gal_C1_co21_residual.fits"), "w").close()
    outfile_root = str(tmp_path / "qa" / "summary")

    png_file = utilsQACubePlots.plot_summary(infile=infile, outfile_root=outfile_root, stage=stage)

    assert png_file == outfile_root + ".png"
    assert os.path.isfile(png_file)
    table = Table.read(outfile_root + ".ecsv")
    assert len(table) == 1
    assert table["object"][0] == "NGC1097"
    assert (table["nx"][0], table["ny"][0], table["nchan"][0]) == (4, 3, 2)
    assert table["bmaj_arcsec"][0] == pytest.approx(0.36)
    assert table["restfreq_ghz"][0] == pytest.approx(230.538)
    assert table.meta["stage"] == stage
    assert table.meta["infile"] == infile

    if stage == "imaging":
        assert table["bmin_arcsec"][0] == pytest.approx(0.18)
        assert table["assoc_residual"][0] == "gal_C1_co21_residual.fits"
        assert "assoc_mask" in table.colnames
    else:
        assert table["bmin_arcsec"][0] == 0
        assert table["assoc_postprocess"][0] == "gal_C1_co21.fits"
        assert sorted(c for c in table.colnames if c.startswith("assoc_")) == [
            "assoc_pb", "assoc_postprocess"]


def test_plot_summary_existing_output_skipped(tmp_path):
    """With overwrite=False, existing outputs are kept and QACheckSkipped is raised (#17, F2)."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21.fits")
    _write_summary_cube(infile)
    outfile_root = str(tmp_path / "summary")

    png_file = utilsQACubePlots.plot_summary(infile=infile, outfile_root=outfile_root, stage="imaging")
    os.utime(png_file, (0, 0))
    os.utime(outfile_root + ".ecsv", (0, 0))

    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQACubePlots.plot_summary(infile=infile, outfile_root=outfile_root, stage="imaging",
                                      overwrite=False)
    assert os.path.getmtime(png_file) == 0
    assert os.path.getmtime(outfile_root + ".ecsv") == 0

    # By default (overwrite=True) they are remade
    assert utilsQACubePlots.plot_summary(
        infile=infile, outfile_root=outfile_root, stage="imaging") == png_file
    assert os.path.getmtime(png_file) > 0


def test_plot_summary_closes_figure_on_error(tmp_path, monkeypatch):
    """If saving fails, the exception is raised and the figure is closed."""

    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    _write_summary_cube(infile)

    def _fail(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(utilsQA, "save_qa_plot", _fail)

    plt.close("all")
    with pytest.raises(OSError):
        utilsQACubePlots.plot_summary(infile=infile, outfile_root=str(tmp_path / "summary"), stage="imaging")
    assert plt.get_fignums() == []
