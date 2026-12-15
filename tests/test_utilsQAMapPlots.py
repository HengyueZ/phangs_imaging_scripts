"""Tests of the per-map QA plots in utilsQAMapPlots."""

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from .qa_test_utils import write_test_map


@pytest.mark.parametrize("name, expected", [
    ("gal_C1_co21_broad_mom0.fits", "moment_0"),
    ("gal_C1_co21_1as_strict_mom1.fits", "moment_1"),
    ("gal_C1_co21_strict_mom2.fits", "moment_2"),
    ("gal_C1_co21_broad_tpeak.fits", "peak_intensity"),
    ("gal_C1_co21_strict_ew.fits", "equivalent_width"),
    ("gal_C1_co21_150pc_noise.fits", "noise"),
    ("gal_C1_co21_coverage.fits", "coverage"),
    ("gal_C1_co21_strict_mask.fits", "mask_strict"),
    ("/some/dir/gal_C1_co21.fits", "unknown"),
    # Bugs of the original, fixed in issue #23
    ("gal_C1_co21_broad_tpeak12p5.fits", "peak_intensity_12p5"),
    ("gal_C1_co21_broad_etpeak12p5.fits", "error_peak_intensity_12p5"),
    ("gal_C1_co21_1as_strictmask.fits", "mask_strict"),
    ("gal_C1_co21_broadmask.fits", "mask_broad"),
    ("gal_C1_co21_flatstrictmask.fits", "mask_strict"),
    ("gal_C1_co21_flatbroadmask.fits", "mask_broad"),
    ("gal_C1_co21_broad_emom0.fits", "error_moment_0"),
    # Added in issue #41
    ("gal_C1_co21_strict_vpeak.fits", "velocity_peak"),
    ("gal_C1_co21_strict_evpeak.fits", "error_velocity_peak"),
    ("gal_C1_co21_1as_strict_vquad.fits", "velocity_quadratic"),
    ("gal_C1_co21_strict_evquad.fits", "error_velocity_quadratic"),
])
def test_determine_product_type(name, expected):
    """Product types from the file name, as in the original, with the bugs
    of issue #23 fixed."""

    from phangsPipeline import utilsQAMapPlots

    assert utilsQAMapPlots.determine_product_type(infile=name) == expected


def test_read_qa_map_averages_3d(tmp_path):
    """A 3D input (the noise cube) is averaged over its first axis."""

    from phangsPipeline import utilsQAMapPlots

    cube = np.arange(2 * 4 * 5, dtype=np.float64).reshape(2, 4, 5)
    cube[0, 1, 1] = np.nan
    cube[:, 2, 2] = np.nan
    infile = str(tmp_path / "gal_C1_co21_noise.fits")
    write_test_map(infile, data=cube)

    data, header, input_ndim = utilsQAMapPlots.read_qa_map(infile=infile)

    assert input_ndim == 3
    assert data.shape == (4, 5)
    assert data[1, 1] == cube[1, 1, 1]
    assert np.isnan(data[2, 2])
    assert data[0, 0] == np.mean(cube[:, 0, 0])


def test_plot_derived_image(tmp_path):
    """Text box values and colour range match numpy; existing output is skipped
    with overwrite=False."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQA, utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_1as_broad_mom0.fits")
    data = write_test_map(infile)
    outfile_root = str(tmp_path / "qa" / "image")

    png_file = utilsQAMapPlots.plot_derived_image(
        infile=infile, outfile_root=outfile_root, res_tag="1as")

    assert png_file == outfile_root + ".png"
    assert os.path.isfile(png_file)
    table = Table.read(outfile_root + ".ecsv")
    assert len(table) == 1
    row = table[0]
    assert row["product_type"] == "moment_0"
    assert row["bunit"] == "K km/s"
    assert (row["nx"], row["ny"]) == (5, 4)
    assert row["vmin"] == float(np.nanpercentile(data, 5))
    assert row["vmax"] == float(np.nanpercentile(data, 95))
    assert row["min"] == float(np.nanmin(data))
    assert row["max"] == float(np.nanmax(data))
    assert row["mean"] == float(np.nanmean(data))
    assert table.meta["stage"] == "derived"
    assert table.meta["res_tag"] == "1as"
    assert table.meta["infile"] == infile
    assert table.meta["input_ndim"] == 2

    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQAMapPlots.plot_derived_image(
            infile=infile, outfile_root=outfile_root, overwrite=False)


def test_plot_derived_image_mask_range(tmp_path):
    """Products whose type contains 'mask' use the colour range 0 to 1."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_broad_mask.fits")
    write_test_map(infile)
    outfile_root = str(tmp_path / "qa" / "image")

    utilsQAMapPlots.plot_derived_image(infile=infile, outfile_root=outfile_root)

    table = Table.read(outfile_root + ".ecsv")
    assert table["product_type"][0] == "mask_broad"
    assert (table["vmin"][0], table["vmax"][0]) == (0.0, 1.0)


def test_plot_derived_image_noise_cube_and_all_nan(tmp_path):
    """A 3D input is plotted as its channel average; an all-NaN map still gives
    a plot, with NaN values, as in the original."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    cube = np.stack([np.ones((4, 5)), 3 * np.ones((4, 5))])
    infile = str(tmp_path / "gal_C1_co21_noise.fits")
    write_test_map(infile, data=cube)
    outfile_root = str(tmp_path / "qa_noise" / "image")
    assert utilsQAMapPlots.plot_derived_image(infile=infile, outfile_root=outfile_root) is not None
    table = Table.read(outfile_root + ".ecsv")
    assert table["product_type"][0] == "noise"
    assert table["mean"][0] == 2.0
    assert table.meta["input_ndim"] == 3

    infile = str(tmp_path / "gal_C1_co21_broad_tpeak.fits")
    write_test_map(infile, data=np.full((4, 5), np.nan))
    outfile_root = str(tmp_path / "qa_nan" / "image")
    assert utilsQAMapPlots.plot_derived_image(infile=infile, outfile_root=outfile_root) is not None
    table = Table.read(outfile_root + ".ecsv")
    assert np.isnan(table["mean"][0]) and np.isnan(table["vmin"][0])


def test_plot_derived_image_without_wcs(tmp_path):
    """A map without a celestial WCS is drawn with pixel axes (the
    original failed, fixed in issue #23); the figure is closed."""

    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from phangsPipeline import utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_strict_mom1.fits")
    write_test_map(infile, wcs=False)
    outfile_root = str(tmp_path / "qa" / "image")

    n_figs = len(plt.get_fignums())
    assert utilsQAMapPlots.plot_derived_image(
        infile=infile, outfile_root=outfile_root) == outfile_root + ".png"
    assert len(plt.get_fignums()) == n_figs
    assert Table.read(outfile_root + ".ecsv")["product_type"][0] == "moment_1"


def test_plot_derived_image_pipeline_mask(tmp_path):
    """A pipeline mask gets the 0-1 colour range of masks (issue #23)."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_strictmask.fits")
    write_test_map(infile)
    outfile_root = str(tmp_path / "qa" / "image")

    assert utilsQAMapPlots.plot_derived_image(infile=infile, outfile_root=outfile_root) is not None
    row = Table.read(outfile_root + ".ecsv")[0]
    assert row["product_type"] == "mask_strict"
    assert (row["vmin"], row["vmax"]) == (0, 1)


def test_plot_derived_image_bad_args(tmp_path):
    """Unknown stage or missing input file give None (failed), not an error."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    outfile_root = str(tmp_path / "qa" / "image")
    assert utilsQAMapPlots.plot_derived_image(
        infile=str(tmp_path / "missing.fits"), outfile_root=outfile_root) is None

    infile = str(tmp_path / "gal_C1_co21_broad_mom0.fits")
    write_test_map(infile)
    assert utilsQAMapPlots.plot_derived_image(
        infile=infile, outfile_root=outfile_root, stage="imaging") is None


def test_plot_derived_histogram(tmp_path):
    """Bars and text box values match numpy; counts sum to the finite pixels."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQA, utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_1as_broad_mom0.fits")
    rng = np.random.default_rng(0)
    data = rng.normal(10.0, 3.0, (40, 50)).astype(np.float32)
    data[:5] = np.nan
    write_test_map(infile, data=data)
    outfile_root = str(tmp_path / "qa" / "histogram")

    png_file = utilsQAMapPlots.plot_derived_histogram(
        infile=infile, outfile_root=outfile_root, res_tag="1as")

    assert png_file == outfile_root + ".png"
    table = Table.read(outfile_root + ".ecsv")
    valid = data[np.isfinite(data)]
    # min(100, int(sqrt(N))) bins
    assert len(table) == min(100, int(np.sqrt(valid.size)))
    assert table["count"].sum() == valid.size
    counts, edges = np.histogram(valid, bins=len(table))
    np.testing.assert_array_equal(table["count"], counts)
    np.testing.assert_allclose(table["bin_lo"], edges[:-1], rtol=1e-6)
    assert table.meta["n_pixels"] == valid.size
    assert table.meta["mean"] == float(np.nanmean(valid))
    assert table.meta["median"] == float(np.nanmedian(valid))
    assert table.meta["std"] == float(np.nanstd(valid))
    assert table.meta["product_type"] == "moment_0"
    assert table.meta["bunit"] == "K km/s"
    assert table.meta["res_tag"] == "1as"

    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQAMapPlots.plot_derived_histogram(
            infile=infile, outfile_root=outfile_root, overwrite=False)


def test_plot_derived_histogram_mask_bins(tmp_path):
    """Products whose type contains 'mask' use the bins [0, 1, 2]."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_strict_mask.fits")
    data = np.zeros((4, 5), dtype=np.float32)
    data[1:3, 1:4] = 1.0
    write_test_map(infile, data=data)
    outfile_root = str(tmp_path / "qa" / "histogram")

    utilsQAMapPlots.plot_derived_histogram(infile=infile, outfile_root=outfile_root)

    table = Table.read(outfile_root + ".ecsv")
    np.testing.assert_array_equal(table["bin_lo"], [0, 1])
    np.testing.assert_array_equal(table["bin_hi"], [1, 2])
    np.testing.assert_array_equal(table["count"], [14, 6])


def test_plot_derived_histogram_all_nan_skipped(tmp_path):
    """A map with no finite pixels is skipped (the original makes no plot)."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQA, utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_broad_tpeak.fits")
    write_test_map(infile, data=np.full((4, 5), np.nan))
    outfile_root = str(tmp_path / "qa" / "histogram")

    with pytest.raises(utilsQA.QACheckSkipped, match="No finite pixels"):
        utilsQAMapPlots.plot_derived_histogram(infile=infile, outfile_root=outfile_root)
    assert not os.path.exists(outfile_root + ".png")


def _write_beam_map(filename, data=None, beam=(1.0, 0.8, 33.0)):
    """Test map with TELESCOP and a beam (bmaj, bmin in arcsec, bpa in deg)."""

    from astropy.io import fits

    data = write_test_map(filename, data=data)
    with fits.open(filename, mode="update") as hdul:
        hdul[0].header["TELESCOP"] = "ALMA"
        if beam is not None:
            hdul[0].header["BMAJ"] = beam[0] / 3600.0
            hdul[0].header["BMIN"] = beam[1] / 3600.0
            hdul[0].header["BPA"] = beam[2]
    return data


def test_get_derived_summary_text_defaults():
    """An unreadable file shows the defaults of the original; the minor axis
    is read from the right key (fixed in issue #23)."""

    from phangsPipeline import utilsQAMapPlots

    summary_text, stats_text, shown = utilsQAMapPlots.get_derived_summary_text(
        infile="/dir/gal_C1_co21_broad_mom0.fits", info={}, stats={})

    assert "File: gal_C1_co21_broad_mom0.fits" in summary_text
    assert "Product Type: unknown" in summary_text
    assert "Object: N/A" in summary_text
    assert 'Beam: 0.000" x 0.000" @ 0.0°' in summary_text
    assert "N valid pixels: 0" in stats_text
    assert "Mean: 0.0000e+00" in stats_text

    _, _, shown = utilsQAMapPlots.get_derived_summary_text(
        infile="x.fits", info={"beam_maj_arcsec": 1.0, "beam_min_arcsec": 0.8}, stats={})
    assert shown["bmaj_arcsec"] == 1.0
    assert shown["bmin_arcsec"] == 0.8


def test_plot_derived_summary(tmp_path):
    """Header values and statistics of the finite pixels are saved as shown."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQA, utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_1as_strict_mom1.fits")
    data = _write_beam_map(infile)
    outfile_root = str(tmp_path / "qa" / "derived_summary")

    png_file = utilsQAMapPlots.plot_derived_summary(
        infile=infile, outfile_root=outfile_root, res_tag="1as")

    assert png_file == outfile_root + ".png"
    row = Table.read(outfile_root + ".ecsv")[0]
    valid = data[np.isfinite(data)]
    assert row["file"] == "gal_C1_co21_1as_strict_mom1.fits"
    assert row["product_type"] == "moment_1"
    assert row["object"] == "TESTGAL"
    assert row["telescope"] == "ALMA"
    assert (row["nx"], row["ny"]) == (5, 4)
    assert row["bmaj_arcsec"] == pytest.approx(1.0)
    assert row["bmin_arcsec"] == pytest.approx(0.8)  # fixed in issue #23
    assert row["bpa_deg"] == 33.0
    assert row["bunit"] == "K km/s"
    assert row["n_valid"] == valid.size
    assert row["mean"] == float(np.nanmean(valid))
    assert row["median"] == float(np.nanmedian(valid))
    assert row["std"] == float(np.nanstd(valid))
    assert (row["min"], row["max"]) == (float(valid.min()), float(valid.max()))

    table = Table.read(outfile_root + ".ecsv")
    assert table.meta["stage"] == "derived"
    assert table.meta["res_tag"] == "1as"

    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQAMapPlots.plot_derived_summary(
            infile=infile, outfile_root=outfile_root, overwrite=False)


def test_plot_derived_summary_no_beam_all_nan_unreadable(tmp_path):
    """No beam gives 0; an all-NaN map gives NaN statistics; an unreadable file
    still gives a summary with the defaults, as in the original."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_broad_mom0.fits")
    _write_beam_map(infile, beam=None)
    root = str(tmp_path / "qa_nobeam" / "derived_summary")
    assert utilsQAMapPlots.plot_derived_summary(infile=infile, outfile_root=root) is not None
    row = Table.read(root + ".ecsv")[0]
    assert (row["bmaj_arcsec"], row["bmin_arcsec"], row["bpa_deg"]) == (0.0, 0.0, 0.0)

    infile = str(tmp_path / "gal_C1_co21_strict_ew.fits")
    _write_beam_map(infile, data=np.full((4, 5), np.nan))
    root = str(tmp_path / "qa_nan" / "derived_summary")
    assert utilsQAMapPlots.plot_derived_summary(infile=infile, outfile_root=root) is not None
    row = Table.read(root + ".ecsv")[0]
    assert row["n_valid"] == 0
    assert np.isnan(row["mean"])

    infile = str(tmp_path / "gal_C1_co21_broad_tpeak.fits")
    open(infile, "w").close()
    root = str(tmp_path / "qa_broken" / "derived_summary")
    assert utilsQAMapPlots.plot_derived_summary(infile=infile, outfile_root=root) is not None
    row = Table.read(root + ".ecsv")[0]
    assert row["product_type"] == "unknown"
    assert row["object"] == "N/A"
    assert (row["nx"], row["n_valid"], row["mean"]) == (0, 0, 0.0)


##############################################################
# Signal masks (issue #41)
##############################################################

def _write_mask_and_cube(tmp_path, name="gal_C1_co21_strictmask.fits"):
    """A 3D 0/1 uint8 mask, as the pipeline writes it, and a cube on
    the same grid whose field of view leaves out the first row and the
    last column (NaN in every channel) and whose last channel is all
    NaN. Mask depth: 3 at (2, 2), 1 at (3, 1), 0 elsewhere, plus a
    masked pixel outside the field of view (0, 0)."""

    mask = np.zeros((4, 5, 6), dtype=np.uint8)
    mask[0:3, 2, 2] = 1
    mask[1, 3, 1] = 1
    mask[:, 0, 0] = 1
    cube = np.ones((4, 5, 6), dtype=np.float32)
    cube[:, 0, :] = np.nan
    cube[:, :, -1] = np.nan
    cube[-1] = np.nan
    mask_file = str(tmp_path / name)
    cube_file = str(tmp_path / "gal_C1_co21.fits")
    fits.PrimaryHDU(mask).writeto(mask_file)
    fits.PrimaryHDU(cube).writeto(cube_file)
    return mask_file, cube_file


def test_get_fov_footprint(tmp_path):
    from phangsPipeline import utilsQAMapPlots

    _, cube_file = _write_mask_and_cube(tmp_path)
    footprint = utilsQAMapPlots.get_fov_footprint(cube_file=cube_file)

    expected = np.ones((5, 6), dtype=bool)
    expected[0, :] = False
    expected[:, -1] = False
    np.testing.assert_array_equal(footprint, expected)


def test_read_mask_map_depth_and_fov(tmp_path):
    """A 3D mask gives the number of masked channels per pixel (a sum, not
    the channel mean of other cubes), NaN outside the field of view."""

    from phangsPipeline import utilsQAMapPlots

    mask_file, cube_file = _write_mask_and_cube(tmp_path)

    depth, _, input_ndim = utilsQAMapPlots.read_mask_map(infile=mask_file)
    assert input_ndim == 3
    np.testing.assert_array_equal(depth, np.sum(fits.getdata(mask_file) > 0, axis=0))
    assert depth[0, 0] == 4

    depth, _, _ = utilsQAMapPlots.read_mask_map(infile=mask_file, fov_file=cube_file)
    assert np.all(np.isnan(depth[0, :])) and np.all(np.isnan(depth[:, -1]))
    assert (depth[2, 2], depth[3, 1], depth[1, 1]) == (3, 1, 0)

    # read_qa_map reads masks this way; other cubes are still averaged
    data, _, _ = utilsQAMapPlots.read_qa_map(infile=mask_file, fov_file=cube_file)
    np.testing.assert_array_equal(data, depth)

    assert utilsQAMapPlots.get_mask_fraction(data=depth) == (20, 2, 0.1)


def test_read_mask_map_2d_and_wrong_fov(tmp_path):
    """A 2D mask (not written by the pipeline, whose masks are all cubes)
    is read as it is; a field of view of another shape is not used."""

    from phangsPipeline import utilsQAMapPlots

    mask_file = str(tmp_path / "gal_C1_co21_broadmask.fits")
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[1, 2] = 1
    fits.PrimaryHDU(mask).writeto(mask_file)
    _, cube_file = _write_mask_and_cube(tmp_path)

    data, _, input_ndim = utilsQAMapPlots.read_mask_map(infile=mask_file, fov_file=cube_file)
    assert input_ndim == 2
    np.testing.assert_array_equal(data, mask)
    assert utilsQAMapPlots.get_mask_fraction(data=data) == (20, 1, 0.05)


def _write_flat_mask_and_cube(tmp_path, name="gal_C1_co21_flatstrictmask.fits"):
    """A 3D flat mask as recipe_phangs_flat_mask writes it: a uint8 cube
    of the cube's shape, with a window of fixed width (3 channels) around
    a velocity that moves with position (channel 2 + x), ORed with the
    strict mask. The last column has no velocity field, so no window;
    one pixel has 2 more strict-mask channels outside its window. Depth:
    3 in 15 pixels, 5 in 1, 0 in the 4 of the last column; the cube
    covers all 20 pixels."""

    nz, ny, nx = 10, 4, 5
    mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    for x in range(nx - 1):
        centre = 2 + x
        mask[centre - 1:centre + 2, :, x] = 1
    mask[8:10, 1, 0] = 1
    mask_file = str(tmp_path / name)
    cube_file = str(tmp_path / "gal_C1_co21.fits")
    fits.PrimaryHDU(mask).writeto(mask_file)
    fits.PrimaryHDU(np.ones((nz, ny, nx), dtype=np.float32)).writeto(cube_file)
    return mask_file, cube_file


@pytest.mark.parametrize("name", ["gal_C1_co21_flatstrictmask.fits",
                                  "gal_C1_co21_flatbroadmask.fits"])
def test_read_flat_mask_depth(tmp_path, name):
    """A flat mask is a cube in the pipeline, so it gives its mask depth:
    the width of the velocity window (plus any strict-mask channels
    outside it)."""

    from phangsPipeline import utilsQAMapPlots

    mask_file, cube_file = _write_flat_mask_and_cube(tmp_path, name=name)
    depth, _, input_ndim = utilsQAMapPlots.read_mask_map(infile=mask_file, fov_file=cube_file)

    assert input_ndim == 3
    expected = np.full((4, 5), 3.0)
    expected[:, -1] = 0
    expected[1, 0] = 5
    np.testing.assert_array_equal(depth, expected)
    assert utilsQAMapPlots.get_mask_fraction(data=depth) == (20, 16, 0.8)


def test_plot_derived_mask_depth(tmp_path):
    """Image, histogram and summary of a 3D mask: colour range 0 to the
    largest depth, one bar per depth without the 0 bin, and the masked
    fraction of the field of view in the tables (issue #41)."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    mask_file, cube_file = _write_mask_and_cube(tmp_path)
    root = str(tmp_path / "qa")

    utilsQAMapPlots.plot_derived_image(infile=mask_file, outfile_root=root + "/image",
                                       fov_file=cube_file)
    table = Table.read(root + "/image.ecsv")
    assert (table["vmin"][0], table["vmax"][0]) == (0, 3)
    assert (table.meta["n_fov"], table.meta["n_masked"]) == (20, 2)
    assert table.meta["masked_fraction"] == 0.1
    assert table.meta["fov_file"] == cube_file
    assert "mask depth" in table.meta["map_definition"]

    utilsQAMapPlots.plot_derived_histogram(infile=mask_file, outfile_root=root + "/histogram",
                                           fov_file=cube_file)
    table = Table.read(root + "/histogram.ecsv")
    np.testing.assert_array_equal(table["bin_lo"], [0.5, 1.5, 2.5])
    np.testing.assert_array_equal(table["bin_hi"], [1.5, 2.5, 3.5])
    np.testing.assert_array_equal(table["count"], [1, 0, 1])
    # The statistics are those of the whole field of view, zeros included
    assert table.meta["n_pixels"] == 20
    assert table.meta["n_masked"] == 2

    utilsQAMapPlots.plot_derived_summary(infile=mask_file, outfile_root=root + "/summary",
                                         fov_file=cube_file)
    table = Table.read(root + "/summary.ecsv")
    assert table["n_valid"][0] == 20
    assert table["max"][0] == 3
    assert table.meta["masked_fraction"] == 0.1


def test_plot_derived_mask_depth_empty(tmp_path):
    """A 3D mask without signal: depth 0 everywhere, an empty histogram
    and a masked fraction of 0."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    mask_file = str(tmp_path / "gal_C1_co21_broadmask.fits")
    fits.PrimaryHDU(np.zeros((3, 4, 5), dtype=np.uint8)).writeto(mask_file)
    root = str(tmp_path / "qa")

    utilsQAMapPlots.plot_derived_histogram(infile=mask_file, outfile_root=root + "/histogram")
    table = Table.read(root + "/histogram.ecsv")
    np.testing.assert_array_equal(table["count"], [0])
    assert (table.meta["n_fov"], table.meta["n_masked"], table.meta["masked_fraction"]) == (20, 0, 0)
    assert table.meta["fov_file"] is None

    utilsQAMapPlots.plot_derived_image(infile=mask_file, outfile_root=root + "/image")
    table = Table.read(root + "/image.ecsv")
    assert (table["vmin"][0], table["vmax"][0]) == (0, 1)


def test_plot_derived_flat_mask_depth(tmp_path):
    """Image, histogram and summary of a 3D flat mask: colour range 0 to
    the largest depth, one bar per depth with the window width the most
    common, and the masked fraction."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    mask_file, cube_file = _write_flat_mask_and_cube(tmp_path)
    root = str(tmp_path / "qa")

    utilsQAMapPlots.plot_derived_image(infile=mask_file, outfile_root=root + "/image",
                                       fov_file=cube_file)
    table = Table.read(root + "/image.ecsv")
    assert (table["vmin"][0], table["vmax"][0]) == (0, 5)
    assert "mask depth" in table.meta["map_definition"]

    utilsQAMapPlots.plot_derived_histogram(infile=mask_file, outfile_root=root + "/histogram",
                                           fov_file=cube_file)
    table = Table.read(root + "/histogram.ecsv")
    np.testing.assert_array_equal(table["bin_lo"], [0.5, 1.5, 2.5, 3.5, 4.5])
    np.testing.assert_array_equal(table["count"], [0, 0, 15, 0, 1])
    assert table.meta["masked_fraction"] == 0.8

    utilsQAMapPlots.plot_derived_summary(infile=mask_file, outfile_root=root + "/summary",
                                         fov_file=cube_file)
    table = Table.read(root + "/summary.ecsv")
    assert (table["n_valid"][0], table["max"][0]) == (20, 5)
    assert (table.meta["n_fov"], table.meta["n_masked"]) == (20, 16)


def test_plot_derived_2d_mask_fraction(tmp_path):
    """A 2D mask (not written by the pipeline) keeps the 0-1 range and
    the bins [0, 1, 2], and gets the masked fraction."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_broadmask.fits")
    data = np.zeros((4, 5), dtype=np.float32)
    data[1:3, 1:4] = 1.0
    write_test_map(infile, data=data)
    root = str(tmp_path / "qa")

    utilsQAMapPlots.plot_derived_histogram(infile=infile, outfile_root=root + "/histogram")
    table = Table.read(root + "/histogram.ecsv")
    np.testing.assert_array_equal(table["bin_lo"], [0, 1])
    np.testing.assert_array_equal(table["count"], [14, 6])
    assert table.meta["masked_fraction"] == 0.3
    assert "map_definition" not in table.meta

