"""Tests of the per-cube QA plots in utilsQACubePlots."""

import os

import numpy as np
import pytest
from astropy.table import Table

from .qa_test_utils import write_test_cube, write_test_multibeam_cube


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
    """Channels evenly spaced over the whole cube, first and last included (#11)."""

    from phangsPipeline import utilsQACubePlots

    # 236 channels (NGC 1097): the original stopped at channel 210
    indices = utilsQACubePlots.get_channel_map_indices(nchan=236, n_channels=16)
    assert len(indices) == 16
    assert indices[0] == 0 and indices[-1] == 235
    assert indices == sorted(set(indices))
    assert max(np.diff(indices)) - min(np.diff(indices)) <= 1
    # 31 channels: the original showed only channels 0-15
    indices = utilsQACubePlots.get_channel_map_indices(nchan=31)
    assert indices == list(range(0, 31, 2))
    # Fewer channels than panels: all of them
    assert utilsQACubePlots.get_channel_map_indices(nchan=3) == [0, 1, 2]
    assert utilsQACubePlots.get_channel_map_indices(nchan=16) == list(range(16))
    assert utilsQACubePlots.get_channel_map_indices(nchan=1) == [0]
    # One panel: the first channel
    assert utilsQACubePlots.get_channel_map_indices(nchan=10, n_channels=1) == [0]
    # No panels requested: error, not a division by zero
    with pytest.raises(ValueError):
        utilsQACubePlots.get_channel_map_indices(nchan=3, n_channels=0)


def _spectral_header(**cards):
    """3D header with celestial axes and the given spectral cards."""

    from astropy.io import fits

    header = fits.Header()
    header["NAXIS"] = 3
    header["NAXIS1"], header["NAXIS2"], header["NAXIS3"] = 4, 3, 236
    for key, val in [("CTYPE1", "RA---SIN"), ("CTYPE2", "DEC--SIN"), ("CRVAL1", 41.58),
                     ("CRVAL2", -30.27), ("CDELT1", -1e-5), ("CDELT2", 1e-5),
                     ("CRPIX1", 2.0), ("CRPIX2", 2.0), ("CUNIT1", "deg"), ("CUNIT2", "deg")]:
        header[key] = val
    for key, val in cards.items():
        header[key] = val
    return header


# Spectral axis of the NGC 1097 cubes (VRAD in m/s, CRPIX3 = 1)
_NGC1097_VRAD = dict(CTYPE3="VRAD", CRVAL3=1569155.544935, CDELT3=-2540.612880026,
                     CRPIX3=1.0, CUNIT3="m/s", RESTFRQ=230.538e9)


def test_get_channel_map_velocities_ngc1097():
    """NGC 1097 axis: the channel velocities, the same as the original
    postprocess titles (CRPIX3 = 1); the original imaging titles showed 0.0, 35.6, ... (#11)."""

    from phangsPipeline import utilsQACubePlots

    header = _spectral_header(**_NGC1097_VRAD)
    vel = utilsQACubePlots.get_channel_map_velocities(header=header, channel_indices=[0, 14, 235])

    np.testing.assert_allclose(vel, [(1569155.544935 + i * -2540.612880026) / 1e3 for i in [0, 14, 235]],
                               rtol=1e-12)
    # The value the original postprocess plot showed for channel 14
    assert vel[1] == pytest.approx(1533.5869646146357, rel=1e-12)


def test_get_channel_map_velocities_crpix3():
    """CRPIX3 is taken into account (#11: the original ignored it)."""

    from phangsPipeline import utilsQACubePlots

    cards = dict(_NGC1097_VRAD)
    cards["CRPIX3"] = 10.0
    header = _spectral_header(**cards)
    vel = utilsQACubePlots.get_channel_map_velocities(header=header, channel_indices=[9, 14])

    # Channel 9 (0-based) is the reference pixel
    assert vel[0] == pytest.approx(1569.155544935, rel=1e-12)
    assert vel[1] == pytest.approx((1569155.544935 + 5 * -2540.612880026) / 1e3, rel=1e-12)


def test_get_channel_map_velocities_frequency_axis():
    """A frequency axis gives the radio velocity with RESTFRQ (#11: the original labelled Hz/1e3 as km/s)."""

    from phangsPipeline import utilsQACubePlots

    restfreq = 230.538e9
    c_ms = 299792458.0
    v0, dv = 1569155.544935, -2540.612880026
    header = _spectral_header(CTYPE3="FREQ", CRVAL3=restfreq * (1 - v0 / c_ms),
                              CDELT3=-restfreq * dv / c_ms, CRPIX3=1.0, CUNIT3="Hz",
                              RESTFRQ=restfreq)
    vel = utilsQACubePlots.get_channel_map_velocities(header=header, channel_indices=[0, 14])
    np.testing.assert_allclose(vel, [v0 / 1e3, (v0 + 14 * dv) / 1e3], rtol=1e-9)

    # Without a rest frequency there is no velocity
    del header["RESTFRQ"]
    vel = utilsQACubePlots.get_channel_map_velocities(header=header, channel_indices=[0, 14])
    assert np.all(np.isnan(vel))


def test_get_channel_map_velocities_no_spectral_axis():
    """A header without a spectral axis gives NaN, not an error."""

    from astropy.io import fits
    from phangsPipeline import utilsQACubePlots

    header = fits.Header({"NAXIS": 3, "NAXIS1": 4, "NAXIS2": 3, "NAXIS3": 2})
    vel = utilsQACubePlots.get_channel_map_velocities(header=header, channel_indices=[0, 1])
    assert np.all(np.isnan(vel))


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
    assert "issue #11" in table.meta["velocity"]
    # Test cube: VRAD, CRVAL3 = 1e6 m/s, CDELT3 = -2500 m/s, CRPIX3 = 1
    np.testing.assert_allclose(table["velocity_kms"], [1000.0, 997.5, 995.0])


def test_plot_channel_maps_same_velocity_both_stages(tmp_path):
    """Both stages show the same channel velocities (#11)."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    write_test_cube(infile)

    tables = []
    for stage in ["imaging", "postprocess"]:
        outfile_root = str(tmp_path / stage / "channel_maps")
        utilsQACubePlots.plot_channel_maps(infile=infile, outfile_root=outfile_root, stage=stage)
        tables.append(Table.read(outfile_root + ".ecsv"))

    np.testing.assert_array_equal(tables[0]["velocity_kms"], tables[1]["velocity_kms"])


def test_plot_beam_info_imaging(tmp_path):
    """Beam values and the imaging-only beam area (pixel size from the WCS, #7)."""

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
    assert table["beam_area_pix"][0] == pytest.approx(
        beam_area / (abs(cdelt1 * 3600) * abs(cdelt2 * 3600)), rel=1e-12)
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


# Per-channel beams (issue #8): the second channel has the largest area
# (0.5 x 0.35), larger than the first (0.6 x 0.25) although its major
# axis is smaller; the third channel has no valid beam
MULTIBEAM = [(0.6, 0.25, 10.0), (0.5, 0.35, -20.0), (np.nan, np.nan, 0.0)]


def test_get_beam_info_per_channel_beams(tmp_path):
    """A cube with a BEAMS table gets its largest-area valid beam (#8)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "multibeam.fits")
    write_test_multibeam_cube(infile, MULTIBEAM)

    beam_info = utilsQACubePlots.get_beam_info(infile=infile)
    assert beam_info["beam_source"] == "BEAMS table"
    assert beam_info["n_beams"] == 2
    assert beam_info["bmaj_arcsec"] == pytest.approx(0.5, rel=1e-6)
    assert beam_info["bmin_arcsec"] == pytest.approx(0.35, rel=1e-6)
    assert beam_info["bpa_deg"] == pytest.approx(-20.0, rel=1e-6)
    assert beam_info["pix1_arcsec"] == pytest.approx(0.1)

    # A header beam is used as before, with one beam
    single = str(tmp_path / "single.fits")
    write_test_cube(single, beam=(0.4 / 3600.0, 0.3 / 3600.0, 30.0))
    beam_info = utilsQACubePlots.get_beam_info(infile=single)
    assert beam_info["beam_source"] == "header"
    assert beam_info["n_beams"] == 1

    # No beam at all: 0, as in the original
    nobeam = str(tmp_path / "nobeam.fits")
    write_test_cube(nobeam)
    beam_info = utilsQACubePlots.get_beam_info(infile=nobeam)
    assert beam_info["beam_source"] == "none"
    assert beam_info["n_beams"] == 0
    assert beam_info["bmaj_arcsec"] == 0.0


def test_get_beam_info_bpa_unit_label_ignored(tmp_path):
    """BPA is read in degrees even if the column says 'rad', as CASA writes it (#8, #79)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "casa_rad.fits")
    write_test_multibeam_cube(infile, [(0.3101917, 0.22689213, 83.87169)] * 3, bpa_unit="rad")

    beam_info = utilsQACubePlots.get_beam_info(infile=infile)
    assert beam_info["bpa_deg"] == pytest.approx(83.87169, rel=1e-6)
    assert beam_info["n_beams"] == 3


def test_get_beam_info_no_valid_channel_beam(tmp_path):
    """A BEAMS table without any valid beam gives no beam (#8)."""

    from phangsPipeline import utilsQA, utilsQACubePlots

    infile = str(tmp_path / "badbeams.fits")
    write_test_multibeam_cube(infile, [(np.nan, np.nan, 0.0), (0.0, 0.0, 0.0), (0.5, np.nan, 0.0)])

    beam_info = utilsQACubePlots.get_beam_info(infile=infile)
    assert beam_info["beam_source"] == "none"
    assert beam_info["bmaj_arcsec"] == 0.0
    with pytest.raises(utilsQA.QACheckSkipped):
        utilsQACubePlots.plot_beam_info(
            infile=infile, outfile_root=str(tmp_path / "qa" / "beam_info"), stage="imaging")


def test_plot_beam_info_per_channel_beams(tmp_path, monkeypatch):
    """The imaging beam_info plot is made for a cube with per-channel beams (#8)."""

    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "multibeam.fits")
    write_test_multibeam_cube(infile, MULTIBEAM)
    outfile_root = str(tmp_path / "qa" / "beam_info")

    texts = {}
    savefig = plt.Figure.savefig

    def record(fig, *args, **kwargs):
        ax = fig.axes[0]
        texts["title"] = ax.get_title()
        texts["box"] = ax.texts[0].get_text()
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", record)

    png_file = utilsQACubePlots.plot_beam_info(
        infile=infile, outfile_root=outfile_root, stage="imaging")

    assert os.path.isfile(png_file)
    table = Table.read(outfile_root + ".ecsv")
    assert table["bmaj_arcsec"][0] == pytest.approx(0.5, rel=1e-6)
    assert table["bmin_arcsec"][0] == pytest.approx(0.35, rel=1e-6)
    assert table["bpa_deg"][0] == pytest.approx(-20.0, rel=1e-6)
    beam_area = np.pi * 0.5 * 0.35 / (4 * np.log(2))
    assert table["beam_area_pix"][0] == pytest.approx(beam_area / 0.01, rel=1e-5)
    assert table.meta["beam_source"] == "BEAMS table"
    assert table.meta["n_beams"] == 2
    assert "largest of 2 channel beams" in texts["title"]
    assert "Largest of 2 channel beams" in texts["box"]


def test_plot_beam_info_header_beam_has_no_note(tmp_path, monkeypatch):
    """A single header beam is labelled as before, with beam_source 'header' (#8)."""

    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    write_test_cube(infile, beam=(0.32 / 3600.0, 0.32 / 3600.0, 0.0))
    outfile_root = str(tmp_path / "qa" / "beam_info")

    titles = []
    savefig = plt.Figure.savefig

    def record(fig, *args, **kwargs):
        titles.append(fig.axes[0].get_title())
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", record)
    utilsQACubePlots.plot_beam_info(infile=infile, outfile_root=outfile_root, stage="postprocess")

    assert "channel beams" not in titles[0]
    table = Table.read(outfile_root + ".ecsv")
    assert table.meta["beam_source"] == "header"
    assert table.meta["n_beams"] == 1


def test_summary_per_channel_beams(tmp_path):
    """The cube summary shows the largest channel beam and says so (#8)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "multibeam.fits")
    write_test_multibeam_cube(infile, MULTIBEAM)

    info = utilsQACubePlots.get_summary_info(infile=infile, stage="imaging")
    assert info["beam_maj_arcsec"] == pytest.approx(0.5, rel=1e-6)
    assert info["beam_source"] == "BEAMS table"

    summary_text, _, shown = utilsQACubePlots.get_summary_text(
        infile=infile, stage="imaging", info=info, associated={})
    assert 'Beam: 0.500" x 0.350" @ -20.0° (largest of 2 channel beams)\n' in summary_text
    assert shown["bmaj_arcsec"] == pytest.approx(0.5, rel=1e-6)


def test_get_pixel_scales_arcsec(tmp_path):
    """Pixel size from the celestial WCS: CDELT, CD matrix, no WCS (#7)."""

    from astropy.io import fits
    from phangsPipeline import utilsQACubePlots

    header = fits.Header({"NAXIS": 2, "NAXIS1": 4, "NAXIS2": 4,
                          "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN",
                          "CRVAL1": 41.58, "CRVAL2": -30.27, "CRPIX1": 2.0, "CRPIX2": 2.0,
                          "CDELT1": -0.1 / 3600.0, "CDELT2": 0.2 / 3600.0})
    assert utilsQACubePlots.get_pixel_scales_arcsec(header=header) == pytest.approx((0.1, 0.2))

    # A CD matrix instead of CDELT (the original gave 0 and an area of inf)
    for key in ["CDELT1", "CDELT2"]:
        del header[key]
    header["CD1_1"], header["CD1_2"], header["CD2_1"], header["CD2_2"] = -0.1 / 3600.0, 0.0, 0.0, 0.2 / 3600.0
    assert utilsQACubePlots.get_pixel_scales_arcsec(header=header) == pytest.approx((0.1, 0.2))

    # No celestial WCS
    header = fits.Header({"NAXIS": 2, "NAXIS1": 4, "NAXIS2": 4})
    assert np.all(np.isnan(utilsQACubePlots.get_pixel_scales_arcsec(header=header)))


def test_compute_beam_area_pix_without_pixel_size():
    """Without a pixel size the area is NaN, not inf (#7)."""

    from phangsPipeline import utilsQACubePlots

    for pix in [0.0, np.nan]:
        area = utilsQACubePlots.compute_beam_area_pix(
            bmaj_arcsec=0.32, bmin_arcsec=0.32, pix1_arcsec=pix, pix2_arcsec=pix)
        assert np.isnan(area)

    area = utilsQACubePlots.compute_beam_area_pix(
        bmaj_arcsec=0.32, bmin_arcsec=0.32, pix1_arcsec=-0.1, pix2_arcsec=0.1)
    assert area == pytest.approx(np.pi * 0.32 * 0.32 / (4 * np.log(2)) / 0.01, rel=1e-12)


def _beam_info_figure(tmp_path, monkeypatch, beam, stage="imaging", header_edit=None):
    """Run plot_beam_info and return (ax, ellipse, text) of the figure as saved."""

    from astropy.io import fits
    from phangsPipeline import utilsQA, utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    write_test_cube(infile, beam=beam)
    if header_edit is not None:
        with fits.open(infile, mode="update") as hdul:
            header_edit(hdul[0].header)

    captured = {}

    def _capture(fig=None, **kwargs):
        # Draw while the figure is open, as savefig would, so that the
        # equal aspect is applied (a closed figure's canvas does not draw)
        fig.canvas.draw()
        captured["fig"] = fig
        return True

    monkeypatch.setattr(utilsQA, "save_qa_plot", _capture)
    utilsQACubePlots.plot_beam_info(
        infile=infile, outfile_root=str(tmp_path / "beam_info"), stage=stage)

    ax = captured["fig"].axes[0]
    return ax, ax.patches[0], ax.texts[0].get_text()


@pytest.mark.parametrize("bmaj_arcsec", [0.32, 3.8])
def test_plot_beam_info_axes_fit_the_beam(tmp_path, monkeypatch, bmaj_arcsec):
    """The ellipse is centred at 0 and the axes span +-0.75 BMAJ, east to the left (#7)."""

    pytest.importorskip("matplotlib")

    beam = (bmaj_arcsec / 3600.0, 0.5 * bmaj_arcsec / 3600.0, 30.0)
    ax, ellipse, _ = _beam_info_figure(tmp_path, monkeypatch, beam)

    assert ellipse.center == (0.0, 0.0)
    assert ax.get_xlim() == pytest.approx((0.75 * bmaj_arcsec, -0.75 * bmaj_arcsec))
    assert ax.get_ylim() == pytest.approx((-0.75 * bmaj_arcsec, 0.75 * bmaj_arcsec))
    # The whole ellipse is inside the axes
    corners = ellipse.get_patch_transform().transform(
        [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 73)])
    assert np.all(np.abs(corners) < 0.75 * bmaj_arcsec)
    assert "east to the left" in ax.get_xlabel()


@pytest.mark.parametrize("bpa", [0.0, 30.0, 90.0, -60.0])
def test_plot_beam_info_position_angle(tmp_path, monkeypatch, bpa):
    """The major axis points from north towards east by BPA (#9), as drawn by
    radio_beam.Beam.ellipse_to_plot on an image with east to the left."""

    pytest.importorskip("matplotlib")
    radio_beam = pytest.importorskip("radio_beam")
    import astropy.units as u
    import matplotlib.pyplot as plt

    beam = (0.4 / 3600.0, 0.2 / 3600.0, bpa)
    ax, ellipse, _ = _beam_info_figure(tmp_path, monkeypatch, beam)

    # End of the major axis (unit-circle point (1, 0), since width = BMAJ):
    # in sky offsets (east, north) it must be (sin BPA, cos BPA) * BMAJ / 2
    end = ellipse.get_patch_transform().transform([(1.0, 0.0)])[0]
    expected = 0.2 * np.array([np.sin(np.radians(bpa)), np.cos(np.radians(bpa))])
    assert np.allclose(end, expected) or np.allclose(end, -expected)

    # On screen, the same direction as radio_beam's ellipse on axes with
    # x increasing to the west (pixel axes of an image with east to the left)
    ref_beam = radio_beam.Beam(major=0.4 * u.arcsec, minor=0.2 * u.arcsec, pa=bpa * u.deg)
    fig_ref, ax_ref = plt.subplots(figsize=(6, 6))
    ax_ref.set_xlim(-0.3, 0.3)
    ax_ref.set_ylim(-0.3, 0.3)
    ax_ref.set_aspect("equal")
    ref = ref_beam.ellipse_to_plot(0.0, 0.0, (1 * u.arcsec).to(u.deg))
    ax_ref.add_patch(ref)
    fig_ref.canvas.draw()

    def _screen_direction(axes, patch):
        p0, p1 = axes.transData.transform(
            patch.get_patch_transform().transform([(0.0, 0.0), (1.0, 0.0)]))
        d = p1 - p0
        return d / np.hypot(*d)

    d_port = _screen_direction(ax, ellipse)
    d_ref = _screen_direction(ax_ref, ref)
    plt.close(fig_ref)
    # Same line on screen (an ellipse axis has no sign)
    assert abs(abs(np.dot(d_port, d_ref)) - 1.0) < 1e-9


def test_plot_beam_info_text_box(tmp_path, monkeypatch):
    """The imaging text box has real line breaks (#7); without a celestial WCS
    the beam area is left out and saved as NaN."""

    pytest.importorskip("matplotlib")

    beam = (0.4 / 3600.0, 0.3 / 3600.0, 30.0)
    _, _, text = _beam_info_figure(tmp_path, monkeypatch, beam)
    assert "\\n" not in text
    assert text.split("\n") == ['Beam major: 0.400"', 'Beam minor: 0.300"', 'Beam PA: 30.0\u00b0',
                                 'Beam area: 13.6 pix']

    def _drop_celestial(header):
        for key in ["CTYPE1", "CTYPE2"]:
            header[key] = "LINEAR"

    _, _, text = _beam_info_figure(tmp_path, monkeypatch, beam, header_edit=_drop_celestial)
    assert "Beam area" not in text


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
    associated = utilsQACubePlots.get_summary_associated_files(infile=infile, stage="imaging")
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


@pytest.mark.parametrize("stage", ["imaging", "postprocess"])
def test_get_summary_text_minor_axis(tmp_path, stage):
    """Both stages show the minor axis (issue #15: postprocess showed 0)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21_pbcorr_trimmed_k.fits")
    _write_summary_cube(infile)

    info = utilsQACubePlots.get_summary_info(infile=infile, stage=stage)
    summary_text, _, shown = utilsQACubePlots.get_summary_text(
        infile=infile, info=info, associated={stage: infile}, stage=stage)

    assert "Beam: 0.360\" x 0.180\" @ 30.0°\n" in summary_text
    assert shown["bmin_arcsec"] == pytest.approx(0.18)


def test_get_summary_text_missing_files(tmp_path):
    """Every expected file is listed, missing ones with a cross (issue #15)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21.fits")
    _write_summary_cube(infile)
    residual = str(tmp_path / "gal_C1_co21_residual.fits")
    open(residual, "w").close()

    associated = utilsQACubePlots.get_summary_associated_files(
        infile=infile, stage="imaging",
        associated_files={"residual": residual,
                          "mask": str(tmp_path / "gal_C1_co21_mask.fits"),
                          "pb": None})
    _, associated_text, _ = utilsQACubePlots.get_summary_text(
        infile=infile, info={}, associated=associated, stage="imaging")

    assert associated_text == (
        "Associated Files:\n\n"
        "imaging: ✓ gal_C1_co21.fits\n"
        "residual: ✓ gal_C1_co21_residual.fits\n"
        "mask: ✗ gal_C1_co21_mask.fits\n"
        "pb: N/A\n")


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


def test_get_summary_associated_files(tmp_path):
    """The cube first, then the expected files in the given order (issue #15)."""

    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21_pbcorr_trimmed_k.fits")
    pb = str(tmp_path / "gal_C1_co21_trimmed_pb.fits")

    associated = utilsQACubePlots.get_summary_associated_files(
        infile=infile, stage="postprocess", associated_files={"pb": pb})
    assert list(associated.items()) == [("postprocess", infile), ("pb", pb)]

    # Without expected files only the cube is listed
    associated = utilsQACubePlots.get_summary_associated_files(infile=infile, stage="postprocess")
    assert associated == {"postprocess": infile}


@pytest.mark.parametrize("stage", ["imaging", "postprocess"])
def test_plot_summary(tmp_path, stage):
    """The summary PNG and ECSV are written with the values shown."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "gal_C1_co21.fits")
    _write_summary_cube(infile)
    residual = str(tmp_path / "gal_C1_co21_residual.fits")
    open(residual, "w").close()
    pb = str(tmp_path / "gal_C1_co21_pb.fits")
    outfile_root = str(tmp_path / "qa" / "summary")

    png_file = utilsQACubePlots.plot_summary(
        infile=infile, outfile_root=outfile_root, stage=stage,
        associated_files={"residual": residual, "pb": pb})

    assert png_file == outfile_root + ".png"
    assert os.path.isfile(png_file)
    table = Table.read(outfile_root + ".ecsv")
    assert len(table) == 1
    assert table["object"][0] == "NGC1097"
    assert (table["nx"][0], table["ny"][0], table["nchan"][0]) == (4, 3, 2)
    assert table["bmaj_arcsec"][0] == pytest.approx(0.36)
    assert table["bmin_arcsec"][0] == pytest.approx(0.18)
    assert table["restfreq_ghz"][0] == pytest.approx(230.538)
    assert table.meta["stage"] == stage
    assert table.meta["infile"] == infile

    assert table["assoc_" + stage][0] == "gal_C1_co21.fits"
    assert table["assoc_" + stage + "_found"][0]
    assert table["assoc_residual"][0] == "gal_C1_co21_residual.fits"
    assert table["assoc_residual_found"][0]
    assert table["assoc_pb"][0] == "gal_C1_co21_pb.fits"
    assert not table["assoc_pb_found"][0]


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


@pytest.mark.parametrize("kind", ["float32", "scaled_int16", "uint8"])
def test_open_qa_cube_reads_channels(tmp_path, kind):
    """open_qa_cube reads each channel on its own through hdu.section
    (issue #52): same values as a full read, scaling applied, shape and
    ndim from the header, and the full data array never loaded."""

    from astropy.io import fits
    from phangsPipeline import utilsQACubePlots

    infile = str(tmp_path / "cube.fits")
    raw = np.arange(3 * 4 * 5).reshape(3, 4, 5)
    if kind == "float32":
        hdu = fits.PrimaryHDU(raw.astype(np.float32))
        hdu.data[1, 2, 2] = np.nan
    elif kind == "scaled_int16":
        hdu = fits.PrimaryHDU(raw.astype(np.int16))
        hdu.header["BSCALE"] = 0.5
        hdu.header["BZERO"] = 10.0
    else:
        hdu = fits.PrimaryHDU((raw % 2).astype(np.uint8))
    hdu.writeto(infile)
    expected = fits.getdata(infile)

    with utilsQACubePlots.open_qa_cube(infile=infile) as (header, data):
        assert data.shape == (3, 4, 5)
        assert data.ndim == 3 and len(data) == 3
        for ichan in range(3):
            plane = np.asarray(data[ichan])
            assert isinstance(plane, np.ndarray) and not isinstance(plane, np.memmap)
            np.testing.assert_array_equal(plane, expected[ichan])
        np.testing.assert_array_equal(np.asarray(data[0:2, 1]), expected[0:2, 1])
        # Only sections were read, never the whole array. _data_loaded
        # is a private astropy attribute (True once hdu.data has been
        # read); it is the only way to see that hdu.data was never
        # touched. If astropy renames it, this line fails with an
        # AttributeError: replace it with the new name, don't drop it.
        assert not data._hdu._data_loaded
        # The reader is not an array: converting it raises
        with pytest.raises(TypeError, match="not an array"):
            np.asarray(data)
        with pytest.raises(TypeError, match="not an array"):
            np.nanmedian(data)
        assert not data._hdu._data_loaded
    if kind == "scaled_int16":
        np.testing.assert_allclose(expected[1, 0, :3], [20.0, 20.5, 21.0])
