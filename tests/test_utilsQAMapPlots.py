"""Tests of the per-map QA plots in utilsQAMapPlots."""

import os

import numpy as np
import pytest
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
    # Bugs kept from the original (issue #23)
    ("gal_C1_co21_broad_tpeak12p5.fits", "peak_intensity"),
    ("gal_C1_co21_broad_etpeak12p5.fits", "error_peak_intensity"),
    ("gal_C1_co21_strictmask.fits", "unknown"),
    ("gal_C1_co21_broad_emom0.fits", "error_moment_0"),
])
def test_determine_product_type(name, expected):
    """Product types from the file name, as in the original, including its bugs."""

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


def test_plot_derived_image_without_wcs_raises(tmp_path):
    """As in the original, a map without a celestial WCS fails (issue #23);
    the figure is closed."""

    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from phangsPipeline import utilsQAMapPlots

    infile = str(tmp_path / "gal_C1_co21_strict_mom1.fits")
    write_test_map(infile, wcs=False)

    n_figs = len(plt.get_fignums())
    with pytest.raises(ValueError):
        utilsQAMapPlots.plot_derived_image(infile=infile, outfile_root=str(tmp_path / "qa" / "image"))
    assert len(plt.get_fignums()) == n_figs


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
