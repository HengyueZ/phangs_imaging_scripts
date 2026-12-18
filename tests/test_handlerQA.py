import importlib.util
import logging
import os
import sys

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from .qa_test_utils import write_test_cube, write_test_map

# Load the key writer directly, since importing the phangsPipelineTests package
# pulls in the full (slow, side-effectful) legacy test suite
_spec = importlib.util.spec_from_file_location(
    "minimal_key_writer",
    os.path.join(os.path.dirname(__file__), "..", "phangsPipelineTests", "minimal_key_writer.py"),
)
_mkw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mkw)
MinimalKeyWriter = _mkw.MinimalKeyWriter

_TARGET = "testgal"
_CONFIG = "C1"
_PRODUCT = "co21"


def _write_keys(tmp_path, qa_root=None):
    """Write a minimal key set, optionally with a qa_root, and return the master key."""

    writer = MinimalKeyWriter(
        key_dir=tmp_path / "keys",
        data_dir=tmp_path / "data",
        ms_root=tmp_path / "uvdata",
    )
    master_key = writer.write_all(
        target=_TARGET,
        config=_CONFIG,
        product=_PRODUCT,
        ms_filename="missing.ms",
        restfreq_GHz=230.538,
        ra="12h00m00.0s",
        dec="-30d00m00.0s",
    )

    if qa_root is not None:
        with open(master_key, "a") as f:
            f.write(f"qa_root             {qa_root}/\n")

    return master_key


@pytest.fixture
def key_handler(tmp_path):
    """KeyHandler with qa_root set."""

    from phangsPipeline import handlerKeys as kh

    master_key = _write_keys(tmp_path, qa_root=tmp_path / "data" / "qa")

    cwd = os.getcwd()
    yield kh.KeyHandler(master_key=master_key)
    os.chdir(cwd)


@pytest.fixture
def key_handler_no_qa(tmp_path):
    """KeyHandler for a key set without qa_root, as for existing users."""

    from phangsPipeline import handlerKeys as kh

    master_key = _write_keys(tmp_path, qa_root=None)

    cwd = os.getcwd()
    yield kh.KeyHandler(master_key=master_key)
    os.chdir(cwd)


def _qa_handler(key_handler, dry_run=False):
    """QAHandler selecting the single target, config and product."""

    from phangsPipeline.handlerQA import QAHandler

    qa_handler = QAHandler(key_handler=key_handler, dry_run=dry_run)
    qa_handler.set_targets(only=[_TARGET])
    qa_handler.set_interf_configs(only=[_CONFIG])
    qa_handler.set_line_products(only=[_PRODUCT])
    qa_handler.set_no_cont_products(True)

    return qa_handler


def test_key_handler_reads_qa_root(key_handler, tmp_path):
    """qa_root is read from the master key and gives a per-target directory."""

    assert key_handler.has_qa_root()

    qa_dir = key_handler.get_qa_dir_for_target(target=_TARGET)

    assert os.path.abspath(qa_dir) == str(tmp_path / "data" / "qa" / _TARGET)


def test_key_handler_without_qa_root(key_handler_no_qa):
    """A key set without qa_root still loads, and has no qa directory."""

    assert key_handler_no_qa._qa_root == ""
    assert not key_handler_no_qa.has_qa_root()
    assert key_handler_no_qa.get_qa_dir_for_target(target=_TARGET) is None


def test_make_missing_directories_qa(key_handler, tmp_path):
    """make_missing_directories(qa=True) creates the per-target qa directory."""

    key_handler.make_missing_directories(qa=True)

    assert os.path.isdir(tmp_path / "data" / "qa" / _TARGET)


def test_fname_dict_tclean(key_handler):
    """tclean imaging file names follow export_imaging_to_fits."""

    fname_dict = _qa_handler(key_handler)._fname_dict(
        target=_TARGET, config=_CONFIG, product=_PRODUCT, imaging_method="tclean")

    assert fname_dict["imaging_cube"] == "testgal_C1_co21.fits"
    assert fname_dict["imaging_residual"] == "testgal_C1_co21_residual.fits"
    assert fname_dict["imaging_pb"] == "testgal_C1_co21_pb.fits"
    assert fname_dict["imaging_mask"] == "testgal_C1_co21_mask.fits"
    assert fname_dict["postprocess_cube"] == "testgal_C1_co21_pbcorr_trimmed_k.fits"
    assert fname_dict["postprocess_pb"] == "testgal_C1_co21_trimmed_pb.fits"
    assert fname_dict["derived_cube"] == "testgal_C1_co21.fits"
    assert fname_dict["derived_noise"] == "testgal_C1_co21_noise.fits"
    assert fname_dict["derived_strictmask"] == "testgal_C1_co21_strictmask.fits"
    assert fname_dict["derived_broadmask"] == "testgal_C1_co21_broadmask.fits"


def test_fname_dict_sdintimaging(key_handler):
    """sdintimaging imaging file names use the _joint_cube names (issue #3)."""

    fname_dict = _qa_handler(key_handler)._fname_dict(
        target=_TARGET, config=_CONFIG, product=_PRODUCT, imaging_method="sdintimaging")

    assert fname_dict["imaging_cube"] == "testgal_C1_co21_joint_cube.fits"
    assert fname_dict["imaging_residual"] == "testgal_C1_co21_joint_cube_residual.fits"
    assert fname_dict["imaging_pb"] == "testgal_C1_co21_joint_cube_pb.fits"
    assert fname_dict["imaging_mask"] == "testgal_C1_co21_joint_cube_mask.fits"

    # Postprocessed and derived names do not depend on the imaging method
    assert fname_dict["postprocess_cube"] == "testgal_C1_co21_pbcorr_trimmed_k.fits"
    assert fname_dict["derived_cube"] == "testgal_C1_co21.fits"


def test_fname_dict_res_tag(key_handler):
    """Derived names at a resolution follow handlerDerived; other stages are unchanged."""

    fname_dict = _qa_handler(key_handler)._fname_dict(
        target=_TARGET, config=_CONFIG, product=_PRODUCT, res_tag="0p5as")

    assert fname_dict["qa_stem"] == "testgal_C1_co21_0p5as"
    assert fname_dict["derived_cube"] == "testgal_C1_co21_0p5as.fits"
    assert fname_dict["derived_noise"] == "testgal_C1_co21_0p5as_noise.fits"
    assert fname_dict["derived_strictmask"] == "testgal_C1_co21_0p5as_strictmask.fits"
    # The broad mask is the same for all resolutions
    assert fname_dict["derived_broadmask"] == "testgal_C1_co21_broadmask.fits"
    assert fname_dict["postprocess_cube"] == "testgal_C1_co21_pbcorr_trimmed_k.fits"


def test_loop_qa_missing_inputs(key_handler):
    """With no products on disk, every stage is recorded as skipped and nothing raises."""

    results = _qa_handler(key_handler).loop_qa(do_all=True)

    assert [r["stage"] for r in results] == ["ms", "imaging", "postprocess", "derived"]
    for r in results:
        assert r["status"] == "skipped"
        assert r["reason"].startswith("missing input")
    assert results[0]["ms_name"] == "testgal_test_proj_C1_1"


def test_loop_qa_twice_resets_results(key_handler):
    """A second loop_qa call on the same handler reports only its own checks."""

    qa_handler = _qa_handler(key_handler)

    first = qa_handler.loop_qa(do_imaging=True)
    second = qa_handler.loop_qa(do_imaging=True)

    assert len(first) == 1
    assert len(second) == 1
    assert qa_handler.get_results() == second


def test_loop_qa_found_input(key_handler):
    """With the main cube present, the checks run and write to the qa directory."""

    pytest.importorskip("matplotlib")

    imaging_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
    os.makedirs(imaging_dir, exist_ok=True)
    write_test_cube(os.path.join(imaging_dir, "testgal_C1_co21.fits"))

    results = _qa_handler(key_handler).loop_qa(do_imaging=True)

    # The test cube has no beam keywords, so beam_info is skipped, not
    # failed. The residual, mask and pb files are missing (issue #15).
    assert [(r["check"], r["status"]) for r in results] == [
        ("associated_files", "failed"),
        ("cube_statistics", "done"), ("beam_info", "skipped"), ("channel_maps", "done"),
        ("datahisto", "done"), ("datahisto_zoom", "done"), ("residshisto", "skipped"),
        ("noisehisto", "skipped"), ("avnoisehisto", "skipped"),
        ("c1_stats_per_channel", "done"), ("c1_stats_per_channel_zoom", "done"), ("c1_stats_per_channel_mask", "skipped"),
        ("c1_stats_per_channel_zoom_mask", "skipped"), ("r1_stats_per_channel", "skipped"), ("r1_stats_per_channel_mask", "skipped"),
        ("n1_stats_per_channel", "skipped"), ("n1_stats_per_channel_mask", "skipped"), ("rms_per_channel", "skipped"),
        ("c1mom0", "done"), ("c1mom0_sat", "done"), ("cube_show_channel_maps", "done"),
        ("imaging_cube_and_mask", "done"),
        ("Plot_diagnostic_info_total_flux_per_channel", "done"), ("Plot_diagnostic_info_total_residual_per_channel", "skipped"),
        ("Plot_diagnostic_info_rms_noise_per_channel", "skipped"), ("Plot_diagnostic_info_masked_areal_fraction", "skipped"),
        ("Plot_diagnostic_info_max_pbcorr", "skipped"),
        ("channel_images", "done"), ("spectra", "done"), ("quality_metrics", "done"),
        ("summary", "done")]
    assert results[0]["reason"] == (
        "missing residual (testgal_C1_co21_residual.fits), mask (testgal_C1_co21_mask.fits), "
        "pb (testgal_C1_co21_pb.fits)")
    assert results[2]["reason"].startswith("No valid beam information")

    outdir = os.path.join(key_handler.get_qa_dir_for_target(target=_TARGET),
                          "imaging", "testgal_C1_co21")
    assert os.path.isfile(os.path.join(outdir, "cube_statistics.png"))
    table = Table.read(os.path.join(outdir, "cube_statistics.ecsv"))
    assert sorted(table.colnames) == ["channels", "max", "mean", "median", "min", "std"]
    assert table.meta["stage"] == "imaging"

    assert os.path.isfile(os.path.join(outdir, "channel_maps.png"))
    table = Table.read(os.path.join(outdir, "channel_maps.ecsv"))
    assert sorted(table.colnames) == ["channel", "velocity_kms", "vmax", "vmin"]
    assert table.meta["stage"] == "imaging"

    assert os.path.isfile(os.path.join(outdir, "summary.png"))
    table = Table.read(os.path.join(outdir, "summary.ecsv"))
    assert table["file"][0] == "testgal_C1_co21.fits"
    assert table["assoc_imaging"][0] == "testgal_C1_co21.fits"
    assert table["assoc_residual"][0] == "testgal_C1_co21_residual.fits"
    assert not table["assoc_residual_found"][0]
    assert table.meta["stage"] == "imaging"


def test_loop_qa_existing_output_skipped(key_handler):
    """A second run with overwrite=False records the checks as skipped, not done;
    by default (overwrite=True) they are remade."""

    pytest.importorskip("matplotlib")

    imaging_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
    os.makedirs(imaging_dir, exist_ok=True)
    write_test_cube(os.path.join(imaging_dir, "testgal_C1_co21.fits"))

    qa_handler = _qa_handler(key_handler)
    qa_handler.loop_qa(do_imaging=True)

    results = qa_handler.loop_qa(do_imaging=True, overwrite=False)
    assert [(r["check"], r["status"]) for r in results] == [
        ("associated_files", "failed"),
        ("cube_statistics", "skipped"), ("beam_info", "skipped"), ("channel_maps", "skipped"),
        ("datahisto", "skipped"), ("datahisto_zoom", "skipped"), ("residshisto", "skipped"),
        ("noisehisto", "skipped"), ("avnoisehisto", "skipped"),
        ("c1_stats_per_channel", "skipped"), ("c1_stats_per_channel_zoom", "skipped"), ("c1_stats_per_channel_mask", "skipped"),
        ("c1_stats_per_channel_zoom_mask", "skipped"), ("r1_stats_per_channel", "skipped"), ("r1_stats_per_channel_mask", "skipped"),
        ("n1_stats_per_channel", "skipped"), ("n1_stats_per_channel_mask", "skipped"), ("rms_per_channel", "skipped"),
        ("c1mom0", "skipped"), ("c1mom0_sat", "skipped"), ("cube_show_channel_maps", "skipped"),
        ("imaging_cube_and_mask", "skipped"),
        ("Plot_diagnostic_info_total_flux_per_channel", "skipped"), ("Plot_diagnostic_info_total_residual_per_channel", "skipped"),
        ("Plot_diagnostic_info_rms_noise_per_channel", "skipped"), ("Plot_diagnostic_info_masked_areal_fraction", "skipped"),
        ("Plot_diagnostic_info_max_pbcorr", "skipped"),
        ("channel_images", "skipped"), ("spectra", "skipped"), ("quality_metrics", "skipped"),
        ("summary", "skipped")]
    for i in [1, 3, 4, 5, 9, 10, 18, 19, 20, 21, 22, 27, 28, 29, 30]:
        assert results[i]["reason"].startswith("output exists")

    # The default remakes them
    results = qa_handler.loop_qa(do_imaging=True)
    assert [r["status"] for r in results] == [
        "failed", "done", "skipped", "done", "done", "done", "skipped", "skipped", "skipped",
        "done", "done", "skipped", "skipped", "skipped", "skipped", "skipped", "skipped", "skipped",
        "done", "done", "done", "done", "done", "skipped", "skipped", "skipped", "skipped",
        "done", "done", "done", "done"]


def test_loop_qa_failed_save_recorded_as_failed(key_handler, monkeypatch):
    """If save_qa_plot writes nothing, the check is failed, not done."""

    pytest.importorskip("matplotlib")
    from phangsPipeline import utilsQA

    imaging_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
    os.makedirs(imaging_dir, exist_ok=True)
    write_test_cube(os.path.join(imaging_dir, "testgal_C1_co21.fits"))

    monkeypatch.setattr(utilsQA, "save_qa_plot", lambda **kwargs: False)

    results = _qa_handler(key_handler).loop_qa(do_imaging=True)
    assert [(r["check"], r["status"]) for r in results] == [
        ("associated_files", "failed"),
        ("cube_statistics", "failed"), ("beam_info", "skipped"), ("channel_maps", "failed"),
        ("datahisto", "failed"), ("datahisto_zoom", "failed"), ("residshisto", "skipped"),
        ("noisehisto", "skipped"), ("avnoisehisto", "skipped"),
        ("c1_stats_per_channel", "failed"), ("c1_stats_per_channel_zoom", "failed"), ("c1_stats_per_channel_mask", "skipped"),
        ("c1_stats_per_channel_zoom_mask", "skipped"), ("r1_stats_per_channel", "skipped"), ("r1_stats_per_channel_mask", "skipped"),
        ("n1_stats_per_channel", "skipped"), ("n1_stats_per_channel_mask", "skipped"), ("rms_per_channel", "skipped"),
        ("c1mom0", "failed"), ("c1mom0_sat", "failed"), ("cube_show_channel_maps", "done"),
        ("imaging_cube_and_mask", "done"),
        ("Plot_diagnostic_info_total_flux_per_channel", "failed"), ("Plot_diagnostic_info_total_residual_per_channel", "skipped"),
        ("Plot_diagnostic_info_rms_noise_per_channel", "skipped"), ("Plot_diagnostic_info_masked_areal_fraction", "skipped"),
        ("Plot_diagnostic_info_max_pbcorr", "skipped"),
        ("channel_images", "done"), ("spectra", "failed"), ("quality_metrics", "done"),
        ("summary", "failed")]


def test_loop_qa_unreadable_input(key_handler):
    """An input file that cannot be read is recorded as failed, not raised."""

    postprocess_dir = key_handler.get_postprocess_dir_for_target(target=_TARGET)
    os.makedirs(postprocess_dir, exist_ok=True)
    open(os.path.join(postprocess_dir, "testgal_C1_co21_pbcorr_trimmed_k.fits"), "w").close()

    results = _qa_handler(key_handler).loop_qa(do_postprocess=True)

    # As in the original, the summary of an unreadable file is still made,
    # with the defaults (N/A and 0)
    assert [(r["check"], r["status"]) for r in results] == [
        ("associated_files", "failed"),
        ("cube_statistics", "failed"), ("beam_info", "failed"), ("channel_maps", "failed"),
        ("datahisto", "failed"), ("datahisto_zoom", "failed"),
        ("noisehisto", "skipped"), ("avnoisehisto", "skipped"),
        ("c1_stats_per_channel", "failed"), ("c1_stats_per_channel_zoom", "failed"), ("c1_stats_per_channel_mask", "skipped"),
        ("c1_stats_per_channel_zoom_mask", "skipped"), ("n1_stats_per_channel", "skipped"), ("n1_stats_per_channel_mask", "skipped"),
        ("rms_per_channel", "skipped"), ("c1mom0", "failed"), ("c1mom0_sat", "failed"),
        ("cube_show_channel_maps", "failed"), ("postprocess_cubes", "failed"),
        ("Plot_diagnostic_info_total_flux_per_channel", "failed"), ("Plot_diagnostic_info_rms_noise_per_channel", "failed"),
        ("Plot_diagnostic_info_masked_areal_fraction", "failed"), ("Plot_diagnostic_info_max_pbcorr", "failed"),
        ("channel_images", "failed"), ("spectra", "failed"), ("quality_metrics", "failed"),
        ("summary", "done")]


def test_loop_qa_derived_resolutions(key_handler, monkeypatch):
    """Derived QA runs at the native and each angular and physical resolution, in order."""

    pytest.importorskip("matplotlib")

    monkeypatch.setattr(key_handler, "get_ang_res_dict",
                        lambda config=None, product=None: {"1as": 1.0, "0p5as": 0.5})
    monkeypatch.setattr(key_handler, "get_phys_res_dict",
                        lambda config=None, product=None: {"150pc": 150.0})

    derived_dir = key_handler.get_derived_dir_for_target(target=_TARGET)
    os.makedirs(derived_dir, exist_ok=True)
    bmaj = 0.5 / 3600.0
    for name in ["testgal_C1_co21.fits", "testgal_C1_co21_0p5as.fits",
                 "testgal_C1_co21_150pc.fits"]:
        write_test_cube(os.path.join(derived_dir, name), beam=(bmaj, bmaj, 0.0))

    results = _qa_handler(key_handler).loop_qa(do_derived=True)

    # 1as is missing on disk (e.g. finer than the native beam) and is skipped.
    # The key set has no moments, so the derived maps are the noise cube and
    # the masks (issue #41), all missing at each resolution whose cube exists;
    # the broad and flat masks only at the native resolution.
    no_maps = [(m, "all", "skipped") for m in ["noise", "strictmask"]]
    native_masks = [(m, "all", "skipped") for m in ["broadmask", "flatstrictmask", "flatbroadmask"]]
    assert [(r["res_tag"], r["derived_map"], r["check"], r["status"]) for r in results] == (
        [(None, None, "beam_info", "done")]
        + [(None,) + x for x in no_maps + native_masks]
        + [("0p5as", None, "beam_info", "done")]
        + [("0p5as",) + x for x in no_maps]
        + [("1as", None, "all", "skipped")]
        + [("150pc", None, "beam_info", "done")]
        + [("150pc",) + x for x in no_maps])

    qa_dir = key_handler.get_qa_dir_for_target(target=_TARGET)
    for stem, res_tag in [("testgal_C1_co21", None), ("testgal_C1_co21_0p5as", "0p5as"),
                          ("testgal_C1_co21_150pc", "150pc")]:
        table = Table.read(os.path.join(qa_dir, "derived", stem, "beam_info.ecsv"))
        assert table.meta["stage"] == "derived"
        assert table.meta["res_tag"] == res_tag
        assert "beam_area_pix" not in table.colnames


def _set_test_moments(key_handler, monkeypatch):
    """Give the minimal key set two moments, as in the PHANGS moment key."""

    moments = {"broadmom0": {"ext": "_broad_mom0"}, "strictmom1": {"ext": "_strict_mom1"}}
    monkeypatch.setattr(key_handler, "get_moment_list",
                        lambda config=None, product=None: list(moments))
    monkeypatch.setattr(key_handler, "get_params_for_moment",
                        lambda moment=None: moments.get(moment))


def test_get_derived_map_list(key_handler, monkeypatch):
    """Map names and files come from the moment key, then the noise cube,
    then the strict mask; the broad and flat masks only at the native
    resolution (issue #41)."""

    _set_test_moments(key_handler, monkeypatch)
    qa = _qa_handler(key_handler)

    map_list = qa._get_derived_map_list(
        target=_TARGET, config=_CONFIG, product=_PRODUCT, res_tag="1as")

    assert map_list == [
        ("broad_mom0", "testgal_C1_co21_1as_broad_mom0.fits"),
        ("strict_mom1", "testgal_C1_co21_1as_strict_mom1.fits"),
        ("noise", "testgal_C1_co21_1as_noise.fits"),
        ("strictmask", "testgal_C1_co21_1as_strictmask.fits"),
    ]

    map_list = qa._get_derived_map_list(
        target=_TARGET, config=_CONFIG, product=_PRODUCT, res_tag=None)

    assert map_list[2:] == [
        ("noise", "testgal_C1_co21_noise.fits"),
        ("strictmask", "testgal_C1_co21_strictmask.fits"),
        ("broadmask", "testgal_C1_co21_broadmask.fits"),
        ("flatstrictmask", "testgal_C1_co21_flatstrictmask.fits"),
        ("flatbroadmask", "testgal_C1_co21_flatbroadmask.fits"),
    ]


def test_derived_moment_without_ext_failed(key_handler, monkeypatch):
    """A moment without a file extension in the moment key is reported
    as failed, not dropped."""

    moments = {"broadmom0": {"ext": "_broad_mom0"}, "badmom": {}}
    monkeypatch.setattr(key_handler, "get_moment_list",
                        lambda config=None, product=None: list(moments))
    monkeypatch.setattr(key_handler, "get_params_for_moment",
                        lambda moment=None: moments.get(moment))

    qa = _qa_handler(key_handler)
    map_list = qa._get_derived_map_list(
        target=_TARGET, config=_CONFIG, product=_PRODUCT, res_tag="1as")
    assert map_list[1] == ("badmom", None)

    derived_dir = key_handler.get_derived_dir_for_target(target=_TARGET)
    os.makedirs(derived_dir, exist_ok=True)
    qa._task_qa_derived_maps(target=_TARGET, config=_CONFIG, product=_PRODUCT,
                             res_tag="1as", indir=derived_dir)

    assert [(r["derived_map"], r["check"], r["status"]) for r in qa.get_results()] == [
        ("broad_mom0", "all", "skipped"),
        ("badmom", "all", "failed"),
        ("noise", "all", "skipped"),
        ("strictmask", "all", "skipped"),
    ]


def test_derived_mask_without_fov_cube_skipped(key_handler, monkeypatch):
    """A mask whose derived cube (its field of view) is missing is skipped
    with a clear reason, and gets no output directory."""

    _set_test_moments(key_handler, monkeypatch)
    derived_dir = key_handler.get_derived_dir_for_target(target=_TARGET)
    os.makedirs(derived_dir, exist_ok=True)
    fits.PrimaryHDU(np.ones((3, 4, 5), dtype=np.uint8)).writeto(
        os.path.join(derived_dir, "testgal_C1_co21_strictmask.fits"))

    qa = _qa_handler(key_handler)
    qa._task_qa_derived_maps(target=_TARGET, config=_CONFIG, product=_PRODUCT,
                             res_tag=None, indir=derived_dir)

    result = [r for r in qa._qa_results if r["derived_map"] == "strictmask"]
    assert [(r["check"], r["status"]) for r in result] == [("all", "skipped")]
    assert result[0]["reason"].startswith("missing field-of-view cube ")
    assert result[0]["reason"].endswith("testgal_C1_co21.fits")
    qa_dir = os.path.join(key_handler.get_qa_dir_for_target(target=_TARGET), "derived")
    assert not os.path.isdir(os.path.join(qa_dir, "testgal_C1_co21_strictmask"))


def test_loop_qa_derived_maps(key_handler, monkeypatch):
    """Each derived map at each resolution gets its own output directory;
    missing maps are skipped."""

    pytest.importorskip("matplotlib")

    _set_test_moments(key_handler, monkeypatch)
    monkeypatch.setattr(key_handler, "get_ang_res_dict",
                        lambda config=None, product=None: {"1as": 1.0})
    monkeypatch.setattr(key_handler, "get_phys_res_dict",
                        lambda config=None, product=None: {})

    derived_dir = key_handler.get_derived_dir_for_target(target=_TARGET)
    os.makedirs(derived_dir, exist_ok=True)
    bmaj = 0.5 / 3600.0
    for name in ["testgal_C1_co21.fits", "testgal_C1_co21_1as.fits"]:
        write_test_cube(os.path.join(derived_dir, name), beam=(bmaj, bmaj, 0.0))
    # Native: both moments and the noise cube; 1as: only broad_mom0
    for name in ["testgal_C1_co21_broad_mom0.fits", "testgal_C1_co21_strict_mom1.fits",
                 "testgal_C1_co21_1as_broad_mom0.fits"]:
        write_test_map(os.path.join(derived_dir, name))
    write_test_cube(os.path.join(derived_dir, "testgal_C1_co21_noise.fits"))
    # Native strict and broad masks (3D, 0/1 integers as written by the
    # pipeline); no flat masks, no 1as strict mask
    mask = np.zeros((3, 4, 5), dtype=np.uint8)
    mask[:, 1, 1] = 1
    mask[0, 2, 3] = 1
    for name in ["testgal_C1_co21_strictmask.fits", "testgal_C1_co21_broadmask.fits"]:
        fits.PrimaryHDU(mask).writeto(os.path.join(derived_dir, name))

    results = _qa_handler(key_handler).loop_qa(do_derived=True)

    assert [(r["res_tag"], r["derived_map"], r["check"], r["status"]) for r in results] == [
        (None, None, "beam_info", "done"),
        (None, "broad_mom0", "image", "done"),
        (None, "broad_mom0", "histogram", "done"),
        (None, "broad_mom0", "derived_summary", "done"),
        (None, "broad_mom0", "quality_metrics", "done"),
        (None, "strict_mom1", "image", "done"),
        (None, "strict_mom1", "histogram", "done"),
        (None, "strict_mom1", "derived_summary", "done"),
        (None, "strict_mom1", "quality_metrics", "done"),
        (None, "noise", "image", "done"),
        (None, "noise", "histogram", "done"),
        (None, "noise", "derived_summary", "done"),
        (None, "noise", "quality_metrics", "done"),
        (None, "strictmask", "image", "done"),
        (None, "strictmask", "histogram", "done"),
        (None, "strictmask", "derived_summary", "done"),
        (None, "strictmask", "quality_metrics", "done"),
        (None, "broadmask", "image", "done"),
        (None, "broadmask", "histogram", "done"),
        (None, "broadmask", "derived_summary", "done"),
        (None, "broadmask", "quality_metrics", "done"),
        (None, "flatstrictmask", "all", "skipped"),
        (None, "flatbroadmask", "all", "skipped"),
        ("1as", None, "beam_info", "done"),
        ("1as", "broad_mom0", "image", "done"),
        ("1as", "broad_mom0", "histogram", "done"),
        ("1as", "broad_mom0", "derived_summary", "done"),
        ("1as", "broad_mom0", "quality_metrics", "done"),
        ("1as", "strict_mom1", "all", "skipped"),
        ("1as", "noise", "all", "skipped"),
        ("1as", "strictmask", "all", "skipped"),
    ]

    # The mask checks get the native derived cube as field of view (issue #41)
    qa_dir = key_handler.get_qa_dir_for_target(target=_TARGET)
    for check in ["image", "histogram", "derived_summary"]:
        table = Table.read(os.path.join(qa_dir, "derived", "testgal_C1_co21_strictmask",
                                        check + ".ecsv"))
        assert table.meta["fov_file"] == os.path.join(
            os.path.abspath(derived_dir), "testgal_C1_co21.fits")
        assert (table.meta["n_fov"], table.meta["n_masked"]) == (20, 2)

    qa_dir = key_handler.get_qa_dir_for_target(target=_TARGET)
    for stem, product_type, res_tag in [
            ("testgal_C1_co21_broad_mom0", "moment_0", None),
            ("testgal_C1_co21_strict_mom1", "moment_1", None),
            ("testgal_C1_co21_noise", "noise", None),
            ("testgal_C1_co21_1as_broad_mom0", "moment_0", "1as")]:
        outdir = os.path.join(qa_dir, "derived", stem)
        assert os.path.isfile(os.path.join(outdir, "image.png"))
        table = Table.read(os.path.join(outdir, "image.ecsv"))
        assert table["product_type"][0] == product_type
        assert table.meta["res_tag"] == res_tag
        assert os.path.isfile(os.path.join(outdir, "histogram.png"))
        table = Table.read(os.path.join(outdir, "histogram.ecsv"))
        assert table.meta["product_type"] == product_type
        assert table.meta["res_tag"] == res_tag
        table = Table.read(os.path.join(outdir, "derived_summary.ecsv"))
        assert table["product_type"][0] == product_type
        assert table.meta["res_tag"] == res_tag
    # The noise cube is averaged over its channels
    table = Table.read(os.path.join(qa_dir, "derived", "testgal_C1_co21_noise", "image.ecsv"))
    assert table.meta["input_ndim"] == 3


def test_loop_qa_without_qa_root(key_handler_no_qa):
    """Without qa_root, loop_qa reports an error and returns, rather than raising."""

    assert _qa_handler(key_handler_no_qa).loop_qa(do_all=True) is None


def test_run_qa_check_failure_does_not_raise(key_handler):
    """A failing check is recorded as failed, and the next check still runs."""

    def _failing_check():
        raise ValueError("broken")

    def _working_check():
        return "plot.png"

    qa_handler = _qa_handler(key_handler)
    qa_handler._run_qa_check(stage="imaging", target=_TARGET, config=_CONFIG,
                             product=_PRODUCT, check="failing", function=_failing_check)
    qa_handler._run_qa_check(stage="imaging", target=_TARGET, config=_CONFIG,
                             product=_PRODUCT, check="working", function=_working_check)

    results = qa_handler.get_results()
    assert [r["status"] for r in results] == ["failed", "done"]


def test_run_qa_check_skipped(key_handler, caplog):
    """A check raising QACheckSkipped is recorded as skipped with its message,
    and the log names the cube and resolution."""

    from phangsPipeline import utilsQA

    def _skipped_check():
        raise utilsQA.QACheckSkipped("does not apply")

    qa_handler = _qa_handler(key_handler)
    with caplog.at_level(logging.WARNING):
        assert qa_handler._run_qa_check(stage="derived", target=_TARGET, config=_CONFIG,
                                        product=_PRODUCT, res_tag="1as", check="skipped",
                                        function=_skipped_check) is None
    assert "derived %s %s %s 1as" % (_TARGET, _CONFIG, _PRODUCT) in caplog.text

    results = qa_handler.get_results()
    assert [(r["status"], r["reason"]) for r in results] == [("skipped", "does not apply")]


def test_associated_files_imaging_found(key_handler):
    """With the residual, mask and pb present, associated_files is done even
    without model, psf and weight; the summary lists all six (issue #15)."""

    pytest.importorskip("matplotlib")

    imaging_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
    os.makedirs(imaging_dir, exist_ok=True)
    write_test_cube(os.path.join(imaging_dir, "testgal_C1_co21.fits"))
    for tag in ["residual", "mask", "pb"]:
        open(os.path.join(imaging_dir, "testgal_C1_co21_" + tag + ".fits"), "w").close()

    results = _qa_handler(key_handler).loop_qa(do_imaging=True)
    assert (results[0]["check"], results[0]["status"]) == ("associated_files", "done")

    outdir = os.path.join(key_handler.get_qa_dir_for_target(target=_TARGET),
                          "imaging", "testgal_C1_co21")
    table = Table.read(os.path.join(outdir, "summary.ecsv"))
    assert [c for c in table.colnames if c.startswith("assoc_") and not c.endswith("_found")] == [
        "assoc_imaging", "assoc_residual", "assoc_mask", "assoc_pb",
        "assoc_model", "assoc_psf", "assoc_weight"]
    assert all(table["assoc_" + key + "_found"][0] for key in ["imaging", "residual", "mask", "pb"])
    assert not any(table["assoc_" + key + "_found"][0] for key in ["model", "psf", "weight"])
    assert table["assoc_psf"][0] == "testgal_C1_co21_psf.fits"


def test_associated_files_sdintimaging_weight_na(key_handler):
    """sdintimaging writes no weight image: the weight is listed as N/A,
    not as missing, and associated_files is done (review of PR #43)."""

    pytest.importorskip("matplotlib")

    imaging_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
    os.makedirs(imaging_dir, exist_ok=True)
    write_test_cube(os.path.join(imaging_dir, "testgal_C1_co21_joint_cube.fits"))
    for tag in ["residual", "mask", "pb"]:
        open(os.path.join(imaging_dir, "testgal_C1_co21_joint_cube_" + tag + ".fits"), "w").close()

    results = _qa_handler(key_handler).loop_qa(do_imaging=True, imaging_method="sdintimaging")
    assert (results[0]["check"], results[0]["status"]) == ("associated_files", "done")

    outdir = os.path.join(key_handler.get_qa_dir_for_target(target=_TARGET),
                          "imaging", "testgal_C1_co21")
    table = Table.read(os.path.join(outdir, "summary.ecsv"))
    assert table["assoc_pb"][0] == "testgal_C1_co21_joint_cube_pb.fits"
    assert table["assoc_psf"][0] == "testgal_C1_co21_joint_cube_psf.fits"
    # The empty name is read back from the ECSV as masked
    assert np.ma.is_masked(table["assoc_weight"][0]) or table["assoc_weight"][0] == ""
    assert not table["assoc_weight_found"][0]


def test_associated_files_postprocess_pb(key_handler):
    """Postprocess: the pipeline's _trimmed_pb file is found (issue #15)."""

    pytest.importorskip("matplotlib")

    postprocess_dir = key_handler.get_postprocess_dir_for_target(target=_TARGET)
    os.makedirs(postprocess_dir, exist_ok=True)
    write_test_cube(os.path.join(postprocess_dir, "testgal_C1_co21_pbcorr_trimmed_k.fits"))
    open(os.path.join(postprocess_dir, "testgal_C1_co21_trimmed_pb.fits"), "w").close()

    results = _qa_handler(key_handler).loop_qa(do_postprocess=True)
    assert (results[0]["check"], results[0]["status"]) == ("associated_files", "done")

    outdir = os.path.join(key_handler.get_qa_dir_for_target(target=_TARGET),
                          "postprocess", "testgal_C1_co21")
    table = Table.read(os.path.join(outdir, "summary.ecsv"))
    assert table["assoc_pb"][0] == "testgal_C1_co21_trimmed_pb.fits"
    assert table["assoc_pb_found"][0]


def test_associated_files_dry_run(key_handler):
    """In a dry run associated_files is skipped, like the checks."""

    imaging_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
    os.makedirs(imaging_dir, exist_ok=True)
    write_test_cube(os.path.join(imaging_dir, "testgal_C1_co21.fits"))

    results = _qa_handler(key_handler, dry_run=True).loop_qa(do_imaging=True)
    assert [r["status"] for r in results] == ["skipped"] * 31
    assert results[0]["check"] == "associated_files"


##############################################################
# extra_ext of the derived products (issue #16)
##############################################################

@pytest.mark.parametrize("res_tag", [None, "1as"])
@pytest.mark.parametrize("extra_ext", ["", "_prior", "prior_co21"])
def test_fname_dict_extra_ext_matches_handler_derived(key_handler, res_tag, extra_ext):
    """With extra_ext, the derived names are the ones handlerDerived writes:
    the cube and moment root with the suffix (its tasks pass extra_ext_out),
    the noise cube and the strict and flat masks without it (extra_ext_in).
    The broad mask is the one task_generate_moments reads (extra_ext_out),
    because that is the mask the suffixed moments are made with."""

    from phangsPipeline.handlerDerived import DerivedHandler

    dh = DerivedHandler(key_handler=key_handler)
    written_out = dh._fname_dict(target=_TARGET, config=_CONFIG, product=_PRODUCT,
                                 res_tag=res_tag, extra_ext_out=extra_ext)
    written_in = dh._fname_dict(target=_TARGET, config=_CONFIG, product=_PRODUCT,
                                res_tag=res_tag, extra_ext_in=extra_ext)

    fname_dict = _qa_handler(key_handler)._fname_dict(
        target=_TARGET, config=_CONFIG, product=_PRODUCT, res_tag=res_tag,
        extra_ext=extra_ext)

    assert fname_dict["derived_cube"] == written_out["cube"]
    assert fname_dict["derived_momentroot"] == written_out["momentroot"]
    assert fname_dict["derived_cube_noext"] == written_in["cube"]
    for tag in ["noise", "strictmask", "flatstrictmask", "flatbroadmask"]:
        assert fname_dict["derived_" + tag] == written_in[tag]
    # As task_generate_moments: the broad mask from the extra_ext_out names
    assert fname_dict["derived_broadmask"] == written_out["broadmask"]
    # The imaging and postprocess names don't change
    assert fname_dict["postprocess_cube"] == "testgal_C1_co21_pbcorr_trimmed_k.fits"


def test_loop_qa_derived_extra_ext(key_handler, monkeypatch):
    """loop_qa(extra_ext=...) finds the suffixed cube and moment maps and the
    unsuffixed noise cube and masks, writes to output directories with the
    suffix, and records extra_ext in the results (issue #16)."""

    pytest.importorskip("matplotlib")

    _set_test_moments(key_handler, monkeypatch)
    monkeypatch.setattr(key_handler, "get_ang_res_dict",
                        lambda config=None, product=None: {})
    monkeypatch.setattr(key_handler, "get_phys_res_dict",
                        lambda config=None, product=None: {})

    derived_dir = key_handler.get_derived_dir_for_target(target=_TARGET)
    os.makedirs(derived_dir, exist_ok=True)
    bmaj = 0.5 / 3600.0
    # As handlerDerived writes them with extra_ext='_prior'
    for name in ["testgal_C1_co21.fits", "testgal_C1_co21_prior.fits"]:
        write_test_cube(os.path.join(derived_dir, name), beam=(bmaj, bmaj, 0.0))
    write_test_map(os.path.join(derived_dir, "testgal_C1_co21_prior_broad_mom0.fits"))
    write_test_cube(os.path.join(derived_dir, "testgal_C1_co21_noise.fits"))
    mask = np.zeros((3, 4, 5), dtype=np.uint8)
    mask[:, 1, 1] = 1
    fits.PrimaryHDU(mask).writeto(os.path.join(derived_dir, "testgal_C1_co21_strictmask.fits"))
    # The prior mask, under the name the suffixed moments read; the
    # unsuffixed broad mask is not checked in this context
    fits.PrimaryHDU(mask).writeto(
        os.path.join(derived_dir, "testgal_C1_co21_prior_broadmask.fits"))
    fits.PrimaryHDU(mask).writeto(os.path.join(derived_dir, "testgal_C1_co21_broadmask.fits"))

    results = _qa_handler(key_handler).loop_qa(do_derived=True, extra_ext="_prior")

    assert all(r["extra_ext"] == "_prior" for r in results)
    assert [(r["derived_map"], r["check"], r["status"]) for r in results] == [
        (None, "beam_info", "done"),
        ("broad_mom0", "image", "done"),
        ("broad_mom0", "histogram", "done"),
        ("broad_mom0", "derived_summary", "done"),
        ("broad_mom0", "quality_metrics", "done"),
        ("strict_mom1", "all", "skipped"),
        ("noise", "image", "done"),
        ("noise", "histogram", "done"),
        ("noise", "derived_summary", "done"),
        ("noise", "quality_metrics", "done"),
        ("strictmask", "image", "done"),
        ("strictmask", "histogram", "done"),
        ("strictmask", "derived_summary", "done"),
        ("strictmask", "quality_metrics", "done"),
        ("broadmask", "image", "done"),
        ("broadmask", "histogram", "done"),
        ("broadmask", "derived_summary", "done"),
        ("broadmask", "quality_metrics", "done"),
        ("flatstrictmask", "all", "skipped"),
        ("flatbroadmask", "all", "skipped"),
    ]

    qa_dir = os.path.join(key_handler.get_qa_dir_for_target(target=_TARGET), "derived")
    assert sorted(os.listdir(qa_dir)) == [
        "testgal_C1_co21_prior", "testgal_C1_co21_prior_broad_mom0",
        "testgal_C1_co21_prior_broadmask", "testgal_C1_co21_prior_noise",
        "testgal_C1_co21_prior_strictmask"]
    table = Table.read(os.path.join(qa_dir, "testgal_C1_co21_prior_broadmask", "image.ecsv"))
    assert table.meta["infile"].endswith("testgal_C1_co21_prior_broadmask.fits")
    table = Table.read(os.path.join(qa_dir, "testgal_C1_co21_prior", "beam_info.ecsv"))
    assert table.meta["infile"].endswith("testgal_C1_co21_prior.fits")
    # The mask's field of view comes from the cube it was made from
    table = Table.read(os.path.join(qa_dir, "testgal_C1_co21_prior_strictmask", "image.ecsv"))
    assert table.meta["fov_file"].endswith("testgal_C1_co21.fits")


def test_derived_mask_extra_ext_without_unsuffixed_cube(key_handler, monkeypatch):
    """With extra_ext, the masks' field of view is the unsuffixed cube; if
    only the suffixed cube exists, the masks are skipped with that reason
    and the result keeps extra_ext (issue #16)."""

    _set_test_moments(key_handler, monkeypatch)
    derived_dir = key_handler.get_derived_dir_for_target(target=_TARGET)
    os.makedirs(derived_dir, exist_ok=True)
    write_test_cube(os.path.join(derived_dir, "testgal_C1_co21_prior.fits"))
    fits.PrimaryHDU(np.ones((3, 4, 5), dtype=np.uint8)).writeto(
        os.path.join(derived_dir, "testgal_C1_co21_strictmask.fits"))

    qa = _qa_handler(key_handler)
    qa._task_qa_derived_maps(target=_TARGET, config=_CONFIG, product=_PRODUCT,
                             res_tag=None, indir=derived_dir, extra_ext="_prior")

    result = [r for r in qa._qa_results if r["derived_map"] == "strictmask"]
    assert [(r["check"], r["status"], r["extra_ext"]) for r in result] == [
        ("all", "skipped", "_prior")]
    assert result[0]["reason"].endswith("testgal_C1_co21.fits")


def test_cube_show_inputs_from_keys(key_handler):
    """The cube_show checks share one CubeShowData per cube, with the
    files of the original's discover_associated_products: the derived
    noise cube; for imaging the clean mask, else the derived strict
    mask; for postprocess the strict mask, else the broad mask."""

    from phangsPipeline.handlerQA import CUBE_SHOW_CHECKS

    imaging_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
    derived_dir = key_handler.get_derived_dir_for_target(target=_TARGET)
    for d in (imaging_dir, derived_dir):
        os.makedirs(d, exist_ok=True)
    stem = "testgal_C1_co21"
    for f in [imaging_dir + "/" + stem + "_residual.fits",
              derived_dir + "/" + stem + "_noise.fits",
              derived_dir + "/" + stem + "_strictmask.fits",
              derived_dir + "/" + stem + "_broadmask.fits"]:
        write_test_cube(f)

    qa_handler = _qa_handler(key_handler)
    fname_dict = qa_handler._fname_dict(target=_TARGET, config=_CONFIG, product=_PRODUCT)

    def _inputs(stage, associated):
        kw = qa_handler._cube_show_check_kwargs(
            stage=stage, target=_TARGET, config=_CONFIG, product=_PRODUCT,
            infile="cube.fits", fname_dict=fname_dict, associated_files=associated)
        assert sorted(kw) == sorted(CUBE_SHOW_CHECKS)
        shared = {id(v["cube_show"]) for v in kw.values()}
        assert len(shared) == 1
        return kw["datahisto"]["cube_show"]

    imaging_assoc = {t: os.path.join(imaging_dir, stem + "_" + t + ".fits")
                     for t in ["residual", "mask", "pb"]}
    cs = _inputs("imaging", imaging_assoc)
    assert os.path.basename(cs.noise_file) == stem + "_noise.fits"
    assert os.path.basename(cs.mask_file) == stem + "_strictmask.fits"
    assert os.path.basename(cs.residual_file) == stem + "_residual.fits"
    assert cs.pb_file == ""

    write_test_cube(imaging_assoc["mask"])
    cs = _inputs("imaging", imaging_assoc)
    assert cs.mask_file == imaging_assoc["mask"]

    cs = _inputs("postprocess", {"pb": "missing_pb.fits"})
    assert os.path.basename(cs.mask_file) == stem + "_strictmask.fits"
    assert cs.residual_file == "" and cs.pb_file == ""
    os.remove(derived_dir + "/" + stem + "_strictmask.fits")
    cs = _inputs("postprocess", {"pb": "missing_pb.fits"})
    assert os.path.basename(cs.mask_file) == stem + "_broadmask.fits"


def test_input_error_fails_only_the_checks_that_need_the_inputs(key_handler, monkeypatch):
    """An error while choosing the cube_show inputs, or those of spectra
    and quality_metrics (#60, #61), is recorded on each of these checks;
    the other checks of the stage still run (review of #67)."""

    pytest.importorskip("matplotlib")

    from phangsPipeline.handlerQA import CUBE_SHOW_CHECKS, QA_CHECKS

    imaging_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
    os.makedirs(imaging_dir, exist_ok=True)
    write_test_cube(os.path.join(imaging_dir, "testgal_C1_co21.fits"))

    def broken(*args, **kwargs):
        raise OSError("derived directory unreadable")
    monkeypatch.setattr(key_handler, "get_derived_dir_for_target", broken)

    results = _qa_handler(key_handler).loop_qa(do_imaging=True)

    status = {r["check"]: r for r in results}
    for check in [c for c, _ in QA_CHECKS["imaging"] if c in CUBE_SHOW_CHECKS] + ["spectra", "quality_metrics"]:
        assert status[check]["status"] == "failed"
        assert "derived directory unreadable" in status[check]["reason"]
    assert status["cube_statistics"]["status"] == "done"
    assert status["channel_images"]["status"] == "done"
    assert status["summary"]["status"] == "done"


@pytest.mark.parametrize("stage", ["imaging", "postprocess"])
def test_input_error_keeps_existing_output(key_handler, monkeypatch, stage):
    """With overwrite=False, a check whose inputs can't be chosen but
    whose output exists is skipped ("output exists"), as the check
    itself would be, not failed (review of #69); a check without
    output still fails with the reason. Covers the checks that write a
    set of PNGs in a sub-directory (PNG_SET_CHECKS: channel maps and
    panels, from #68) at both stages."""

    pytest.importorskip("matplotlib")

    from phangsPipeline.handlerQA import CUBE_SHOW_CHECKS, PNG_SET_CHECKS, QA_CHECKS

    if stage == "imaging":
        cube_dir = key_handler.get_imaging_dir_for_target(target=_TARGET)
        cube_name = "testgal_C1_co21.fits"
        loop_kwargs = {"do_imaging": True}
        # spectra and quality_metrics need the derived directory only here
        report_checks = ["spectra", "quality_metrics"]
    else:
        cube_dir = key_handler.get_postprocess_dir_for_target(target=_TARGET)
        cube_name = "testgal_C1_co21_pbcorr_trimmed_k.fits"
        loop_kwargs = {"do_postprocess": True}
        report_checks = []
    os.makedirs(cube_dir, exist_ok=True)
    write_test_cube(os.path.join(cube_dir, cube_name))

    qa_handler = _qa_handler(key_handler)
    first = {r["check"]: r["status"] for r in qa_handler.loop_qa(**loop_kwargs)}

    def broken(*args, **kwargs):
        raise OSError("derived directory unreadable")
    monkeypatch.setattr(key_handler, "get_derived_dir_for_target", broken)

    results = qa_handler.loop_qa(overwrite=False, **loop_kwargs)
    status = {r["check"]: r for r in results}
    checks = [c for c, _ in QA_CHECKS[stage] if c in CUBE_SHOW_CHECKS] + report_checks
    done_before = [c for c in checks if first[c] == "done"]
    png_sets = [c for c in checks if c in PNG_SET_CHECKS]
    assert len(png_sets) == 2 and set(png_sets) <= set(done_before)
    assert set(report_checks) <= set(done_before)
    for check in checks:
        if check in done_before:
            assert status[check]["status"] == "skipped", check
            assert "output exists" in status[check]["reason"], check
        else:
            assert status[check]["status"] == "failed", check
            assert "derived directory unreadable" in status[check]["reason"], check


def test_cube_report_inputs_from_keys(key_handler):
    """spectra and quality_metrics get the files of the original's
    search from the keys (issues #60, #61): imaging, the residual, clean
    mask and pb next to the cube and the derived noise cube; postprocess,
    the pb and the imaging cube of the same config, and for the spectra
    the derived strict mask, else the broad mask (#63; the original never
    finds a mask). Missing files are ''."""

    qa = _qa_handler(key_handler)
    fname_dict = qa._fname_dict(target=_TARGET, config=_CONFIG, product=_PRODUCT)
    imaging_dir = os.path.abspath(key_handler.get_imaging_dir_for_target(target=_TARGET))
    derived_dir = os.path.abspath(key_handler.get_derived_dir_for_target(target=_TARGET))
    os.makedirs(imaging_dir, exist_ok=True)
    os.makedirs(derived_dir, exist_ok=True)
    assoc = {tag: os.path.join(imaging_dir, fname_dict["imaging_" + tag])
             for tag in ["residual", "mask", "pb"]}
    for f in [assoc["residual"], assoc["mask"],
              os.path.join(derived_dir, fname_dict["derived_noise"]),
              os.path.join(imaging_dir, fname_dict["imaging_cube"])]:
        write_test_cube(f)

    kw = qa._cube_report_check_kwargs(stage="imaging", target=_TARGET, fname_dict=fname_dict,
                                      associated_files=assoc)
    assert kw["spectra"] == {"mask_file": assoc["mask"], "residual_file": assoc["residual"]}
    assert kw["quality_metrics"] == {
        "residual_file": assoc["residual"], "mask_file": assoc["mask"], "pb_file": "",
        "noise_file": os.path.join(derived_dir, fname_dict["derived_noise"])}

    kw = qa._cube_report_check_kwargs(stage="postprocess", target=_TARGET, fname_dict=fname_dict,
                                      associated_files={"pb": "/nonexistent_pb.fits"})
    assert kw["spectra"] == {"mask_file": ""}
    assert kw["quality_metrics"] == {
        "pb_file": "", "imaging_file": os.path.join(imaging_dir, fname_dict["imaging_cube"])}

    broad = os.path.join(derived_dir, fname_dict["derived_broadmask"])
    strict = os.path.join(derived_dir, fname_dict["derived_strictmask"])
    for f, expected in [(broad, broad), (strict, strict)]:
        write_test_cube(f)
        kw = qa._cube_report_check_kwargs(stage="postprocess", target=_TARGET,
                                          fname_dict=fname_dict, associated_files={})
        assert kw["spectra"] == {"mask_file": expected}


def _write_test_ms(key_handler, tmp_path, monkeypatch):
    """The ms_key's MS (missing.ms in ms_root) as a fake MS read without CASA; returns its path."""

    from phangsPipeline import utilsQAMS
    from . import qa_ms_fakes

    path = qa_ms_fakes.write_fake_ms_dir(key_handler._ms_roots[0] + "missing.ms")
    monkeypatch.setattr(utilsQAMS, "table_factory",
                        qa_ms_fakes.casatools_factory(qa_ms_fakes.make_fake_ms(), path))
    return path


def test_loop_qa_ms(key_handler, tmp_path, monkeypatch):
    """The ms stage runs the MS checks on each input MS of the ms_key (#53-#57)."""

    pytest.importorskip("matplotlib")

    _write_test_ms(key_handler, tmp_path, monkeypatch)

    results = _qa_handler(key_handler).loop_qa(do_ms=True)

    assert [(r["check"], r["status"]) for r in results] == [
        ("ms_info", "done"), ("uv_coverage", "done"), ("field_coverage", "done"),
        ("spw_coverage", "done"), ("baseline_distribution", "done")]
    for r in results:
        assert r["stage"] == "ms"
        assert r["target"] == _TARGET
        assert r["config"] == "C1"
        assert r["ms_name"] == "testgal_test_proj_C1_1"

    outdir = os.path.join(key_handler.get_qa_dir_for_target(target=_TARGET),
                          "ms", "testgal_test_proj_C1_1")
    assert results[0]["outfile"] == os.path.join(outdir, "ms_info.ecsv")
    for check in ["uv_coverage", "field_coverage", "spw_coverage", "baseline_distribution"]:
        assert os.path.isfile(os.path.join(outdir, check + ".png"))
        assert os.path.isfile(os.path.join(outdir, check + ".ecsv"))
    assert Table.read(os.path.join(outdir, "ms_info.ecsv")).meta["info"]["num_rows"] == 50

    # overwrite=False keeps them all
    results = _qa_handler(key_handler).loop_qa(do_ms=True, overwrite=False)
    assert [r["status"] for r in results] == ["skipped"] * 5
    assert all(r["reason"].startswith("output exists") for r in results)


def test_loop_qa_ms_without_casa(key_handler, tmp_path, monkeypatch):
    """Without CASA the MS checks are recorded as skipped, with the reason."""

    from phangsPipeline import utilsQAMS

    fakes_path = _write_test_ms(key_handler, tmp_path, monkeypatch)
    assert os.path.isdir(fakes_path)
    monkeypatch.setattr(utilsQAMS, "table_factory", None)
    # Only casatools is needed, not the rest of CASA
    monkeypatch.setitem(sys.modules, "casatools", None)

    results = _qa_handler(key_handler).loop_qa(do_ms=True)

    assert [(r["stage"], r["check"], r["status"]) for r in results] == [("ms", "all", "skipped")]
    assert results[0]["reason"].startswith("casatools not available")


def test_loop_qa_ms_casatools_import_error(key_handler, tmp_path, monkeypatch):
    """A casatools that fails to import with another error skips the MS QA and the rest still runs (review of #70)."""

    import builtins

    from phangsPipeline import utilsQAMS

    _write_test_ms(key_handler, tmp_path, monkeypatch)
    monkeypatch.setattr(utilsQAMS, "table_factory", None)
    monkeypatch.delitem(sys.modules, "casatools", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "casatools":
            raise RuntimeError("measures data not found")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    results = _qa_handler(key_handler).loop_qa(do_ms=True, do_imaging=True)

    assert results[0]["stage"] == "ms"
    assert results[0]["status"] == "skipped"
    assert results[0]["reason"].startswith("casatools not available")
    assert any(r["stage"] == "imaging" for r in results)


def test_loop_qa_ms_no_interf_configs(key_handler, tmp_path, monkeypatch):
    """With no interferometric config selected the MS stage reads no MS (review of #70)."""

    _write_test_ms(key_handler, tmp_path, monkeypatch)
    qa_handler = _qa_handler(key_handler)
    monkeypatch.setattr(qa_handler, "get_interf_configs", lambda: [])
    called = []
    monkeypatch.setattr(qa_handler, "task_qa_ms", lambda **kwargs: called.append(kwargs))

    results = qa_handler.loop_qa(do_ms=True)

    assert called == []
    assert [r for r in results if r["stage"] == "ms"] == []


def test_loop_qa_ms_dry_run_without_casa(key_handler, tmp_path, monkeypatch):
    """A dry run without CASA records "dry run", not "casatools not available" (review of #70)."""

    from phangsPipeline import utilsQAMS

    _write_test_ms(key_handler, tmp_path, monkeypatch)
    monkeypatch.setattr(utilsQAMS, "table_factory", None)
    monkeypatch.setitem(sys.modules, "casatools", None)

    results = _qa_handler(key_handler, dry_run=True).loop_qa(do_ms=True)

    assert [r["status"] for r in results] == ["skipped"] * 5
    assert all(r["reason"] == "dry run" for r in results)


def test_loop_qa_do_ms_is_last():
    """do_ms comes after do_derived, so older positional calls keep their meaning (review of #70)."""

    import inspect

    from phangsPipeline.handlerQA import QAHandler

    params = list(inspect.signature(QAHandler.loop_qa).parameters)
    assert params[1:6] == ["do_all", "do_imaging", "do_postprocess", "do_derived", "do_ms"]


def test_loop_qa_ms_dry_run(key_handler, tmp_path, monkeypatch):
    """A dry run records each MS check as skipped and reads nothing."""

    _write_test_ms(key_handler, tmp_path, monkeypatch)

    results = _qa_handler(key_handler, dry_run=True).loop_qa(do_ms=True)

    assert [r["status"] for r in results] == ["skipped"] * 5
    assert all(r["reason"] == "dry run" for r in results)
