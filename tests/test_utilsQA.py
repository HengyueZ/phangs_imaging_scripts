"""Tests of utilsQA: saving QA plots with their data, and the existence check."""

import os

import numpy as np
import pytest
from astropy.table import Table


def test_save_qa_plot(tmp_path):
    """save_qa_plot writes the PNG and the plotted data (ECSV table) together."""

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from phangsPipeline import utilsQA

    channels = np.arange(5)
    rms = np.array([1.0, 2.0, np.nan, 4.0, 5.0])

    fig, ax = plt.subplots()
    ax.plot(channels, rms)

    outfile_root = str(tmp_path / "qa" / "cube_statistics")
    assert utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root,
                                table={"channels": channels, "rms": rms})

    assert os.path.isfile(outfile_root + ".png")
    saved = Table.read(outfile_root + ".ecsv")
    assert np.array_equal(saved["channels"], channels)
    assert np.array_equal(saved["rms"], rms, equal_nan=True)

    # save_qa_plot always writes (the existence check is done before
    # plotting, by check_existing_qa_output), and closes the figure
    assert plt.get_fignums() == []
    fig, ax = plt.subplots()
    assert utilsQA.save_qa_plot(fig=fig, outfile_root=outfile_root,
                                table={"channels": channels})
    assert Table.read(outfile_root + ".ecsv").colnames == ["channels"]
    assert plt.get_fignums() == []


def test_save_qa_plot_closes_figure_on_every_path(tmp_path, monkeypatch):
    """The figure is closed when the table is missing and when saving raises."""

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from phangsPipeline import utilsQA

    plt.close("all")
    fig, ax = plt.subplots()
    assert not utilsQA.save_qa_plot(fig=fig, outfile_root=str(tmp_path / "x"), table=None)
    assert plt.get_fignums() == []

    fig, ax = plt.subplots()
    assert not utilsQA.save_qa_plot(fig=fig, outfile_root=None, table={"a": [1]})
    assert plt.get_fignums() == []

    fig, ax = plt.subplots()

    def _fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(fig, "savefig", _fail)
    with pytest.raises(OSError):
        utilsQA.save_qa_plot(fig=fig, outfile_root=str(tmp_path / "x"), table={"a": [1]})
    assert plt.get_fignums() == []


def test_check_existing_qa_output(tmp_path):
    """Both files present and overwrite=False: skipped; otherwise the file names."""

    from phangsPipeline import utilsQA

    root = str(tmp_path / "plot")
    assert utilsQA.check_existing_qa_output(outfile_root=None) == (None, None)
    assert utilsQA.check_existing_qa_output(
        outfile_root=root, overwrite=False) == (root + ".png", root + ".ecsv")

    # Only one of the two files: remade
    open(root + ".png", "w").close()
    assert utilsQA.check_existing_qa_output(
        outfile_root=root, overwrite=False) == (root + ".png", root + ".ecsv")

    open(root + ".ecsv", "w").close()
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        utilsQA.check_existing_qa_output(outfile_root=root, overwrite=False)

    # Default (overwrite=True): existing output is ignored
    assert utilsQA.check_existing_qa_output(outfile_root=root)[0] == root + ".png"
