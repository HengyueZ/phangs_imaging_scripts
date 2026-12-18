"""Tests for utilsQACubeReport (channel_images #59, spectra #60,
quality_metrics #61). The expected values use the original's numpy
expressions on the whole cube, read at once."""

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from .test_utilsQACubeShow import _cube_set, _header, _write


def _same(a, b):
    """Equal dicts, keys in order, NaN equal to NaN."""
    assert list(a) == list(b)
    for k in a:
        assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), k
    return True


def _pb(tmp_path, nchan=8, ny=20, nx=24, name="gal_C1_co21_pb.fits"):
    yy, xx = np.mgrid[:ny, :nx]
    pb = np.exp(-(np.hypot(yy - ny / 2., xx - nx / 2.) / 10.) ** 2).astype(np.float32)
    pb[0, 0] = 0.0
    return _write(tmp_path / name, np.repeat(pb[None], nchan, 0), _header(nchan, ny, nx))


def test_streaming_statistics_identical_to_original(tmp_path):
    """Exact mode: every value identical to compute_statistics on the
    whole cube read at once (big-endian, as FITS); sampled: exact
    counts, min and max, close median."""
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path, nchan=6, ny=60, nx=70)
    data = fits.getdata(files["cube_file"])
    assert data.dtype.byteorder == ">"
    ref = qacr.compute_statistics(data)
    exact = qacr._file_statistics(files["cube_file"], None)
    assert _same(exact.result(), ref)
    sampled = qacr._file_statistics(files["cube_file"], 2000)
    s = sampled.result()
    assert not sampled.sampler.exact
    for k in ("n_valid", "n_total", "n_nan", "min", "max"):
        assert s[k] == ref[k]
    assert s["mean"] == pytest.approx(ref["mean"], abs=1e-6)
    assert s["std"] == pytest.approx(ref["std"], rel=1e-6)
    assert abs(s["median"] - ref["median"]) < 0.1 * ref["std"]

    empty = qacr.StreamingStatistics(max_samples=None)
    empty.add(np.full((3, 3), np.nan, dtype=np.float32))
    assert list(empty.result()) == qacr.EMPTY_STAT_KEYS
    assert empty.result()["n_valid"] == 0


def test_spectra(tmp_path):
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path)
    root = str(tmp_path / "spectra")
    png = qacr.plot_spectra(infile=files["cube_file"], outfile_root=root, stage="imaging",
                            mask_file=files["mask_file"], residual_file=files["residual_file"])
    assert png == root + ".png" and os.path.isfile(png)
    t = Table.read(root + ".ecsv")
    data = fits.getdata(files["cube_file"])
    mask = fits.getdata(files["mask_file"]) > 0
    resid = fits.getdata(files["residual_file"])
    for k in range(data.shape[0]):
        fin = np.isfinite(data[k])
        assert t["total"][k] == (float(np.nansum(data[k][fin])) if fin.any() else 0.0)
        assert t["masked"][k] == (float(np.nansum(data[k][mask[k]])) if mask[k].any() else 0.0)
        assert t["unmasked"][k] == float(np.nansum(data[k][~mask[k]]))
        assert t["residual"][k] == float(np.nansum(resid[k][np.isfinite(resid[k])]))
    # The empty last channel gives 0, not NaN (bug kept, #63)
    assert t["total"][-1] == 0.0
    # VRAD in m/s: (CRVAL3 - value) / 1e3, sign flipped (bug kept, #63)
    np.testing.assert_allclose(t["velocity_kms"], 2.0 * np.arange(8))
    assert t.meta["has_mask"] and t.meta["has_residual"] and t.meta["bunit"] == "K"

    # Postprocess: no masked spectra (the original never finds the mask)
    # and no residual
    t = Table.read(qacr.plot_spectra(
        infile=files["cube_file"], outfile_root=str(tmp_path / "pp"), stage="postprocess",
        mask_file=files["mask_file"], residual_file=files["residual_file"]).replace(".png", ".ecsv"))
    assert t.colnames == ["channel", "velocity_kms", "total"]

    # A mask of another shape is not used
    other = _write(tmp_path / "small_mask.fits", np.ones((8, 5, 5), np.uint8), _header(8, 5, 5))
    sp = qacr.compute_spectra(infile=files["cube_file"], mask_file=other)
    assert not sp["has_mask"] and "masked" not in sp


def test_spectra_velocity_on_frequency_axis():
    from phangsPipeline import utilsQACubeReport as qacr

    hdr = fits.Header({"NAXIS3": 3, "CRVAL3": 230.0e9, "CDELT3": 1.0e6, "CRPIX3": 2.0,
                       "CUNIT3": "Hz"})
    vel = qacr.get_original_spectra_velocities(hdr)
    np.testing.assert_allclose(vel, [1e6 / 230e9 * 299792.458, 0.0, -1e6 / 230e9 * 299792.458])
    # The channel images use (CRVAL3 - value) / 1e3 on any axis (#62)
    assert qacr.get_original_channel_image_velocity(hdr, 0) == pytest.approx(1000.0)


def test_channel_images(tmp_path):
    from phangsPipeline import utilsQA
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path, nchan=3)
    root = str(tmp_path / "channel_images")
    out = qacr.plot_channel_images(infile=files["cube_file"], outfile_root=root,
                                   stage="postprocess", max_samples=None)
    assert out == root + ".ecsv"
    t = Table.read(out)
    assert list(t["png_file"]) == ["channel_%04d.png" % k for k in range(3)]
    for name in t["png_file"]:
        assert os.path.isfile(os.path.join(root, name))
    data = fits.getdata(files["cube_file"])
    valid = data[np.isfinite(data)]
    assert t.meta["vmin"] == float(np.percentile(valid, 2))
    assert t.meta["vmax"] == float(np.percentile(valid, 98))
    np.testing.assert_allclose(t["velocity_kms"], [0.0, 2.0, 4.0])

    # overwrite=False: kept if the directory holds enough PNGs, whatever
    # they are (bug kept, #62)
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        qacr.plot_channel_images(infile=files["cube_file"], outfile_root=root,
                                 stage="postprocess", overwrite=False)
    # Any PNGs count: channel 1 missing, but another PNG makes nchan
    os.rename(os.path.join(root, "channel_0001.png"), os.path.join(root, "other.png"))
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        qacr.plot_channel_images(infile=files["cube_file"], outfile_root=root,
                                 stage="postprocess", overwrite=False)
    # Fewer than nchan PNGs: the set is remade, the missing image too,
    # with the same colour range in the table
    os.remove(os.path.join(root, "other.png"))
    before = Table.read(out)
    assert qacr.plot_channel_images(infile=files["cube_file"], outfile_root=root,
                                    stage="postprocess", overwrite=False, max_samples=None)
    assert os.path.isfile(os.path.join(root, "channel_0001.png"))
    after = Table.read(out)
    assert after.meta["vmin"] == before.meta["vmin"] and after.meta["vmax"] == before.meta["vmax"]
    assert list(after["png_file"]) == list(before["png_file"])


def _metrics(table_file):
    from phangsPipeline import utilsQACubeReport as qacr

    t = Table.read(table_file)
    return dict(zip(t["name"], qacr.statistics_from_table(t))), t.meta["metrics"], t


def test_imaging_quality_metrics(tmp_path):
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path)
    pb = _pb(tmp_path)
    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "quality_metrics"),
        stage="imaging", residual_file=files["residual_file"], mask_file=files["mask_file"],
        pb_file=pb, noise_file=files["noise_file"], max_samples=None)
    stats, metrics, t = _metrics(out)
    assert list(t["name"]) == ["residual", "mask", "pb", "noise", "imaging"]
    data = fits.getdata(files["cube_file"])
    mask = fits.getdata(files["mask_file"]) > 0
    pbd = fits.getdata(pb)
    for name, f in [("imaging", files["cube_file"]), ("residual", files["residual_file"]),
                    ("mask", files["mask_file"]), ("pb", pb), ("noise", files["noise_file"])]:
        assert _same(stats[name], qacr.compute_statistics(fits.getdata(f)))
    assert list(metrics) == ["flux_inside_mask", "flux_outside_mask", "masked_fraction",
                             "max_pb_correction", "rms_in_mask"]
    assert metrics["flux_inside_mask"] == pytest.approx(float(np.nansum(data[mask])), rel=1e-6)
    assert metrics["flux_outside_mask"] == pytest.approx(float(np.nansum(data[~mask])), rel=1e-5)
    # All pixels in the denominator, NaN padding included (bug kept, #64)
    assert metrics["masked_fraction"] == np.count_nonzero(mask) / mask.size
    assert metrics["max_pb_correction"] == float(1.0 / np.nanmin(pbd[pbd > 0]))
    assert metrics["rms_in_mask"] == pytest.approx(
        float(np.sqrt(np.nanmean(data[mask] ** 2))), rel=1e-6)
    # Never computed in the original (bug kept, #64)
    assert "rms_residual" not in metrics and "peak_snr" not in metrics

    # No associated files: only the cube
    out = qacr.write_quality_metrics(infile=files["cube_file"],
                                     outfile_root=str(tmp_path / "bare"), stage="imaging")
    stats, metrics, _ = _metrics(out)
    assert list(stats) == ["imaging"] and metrics == {}


def test_imaging_quality_metrics_other_shapes_and_empty_mask(tmp_path):
    """A mask or pb of another shape than the cube: their statistics
    only, without the metrics that need the cube's grid; a mask without
    a positive pixel: the sums and masked_fraction, but no rms_in_mask
    (as the original)."""
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path)
    small = _write(tmp_path / "small.fits", np.ones((8, 5, 5), np.float32), _header(8, 5, 5))
    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm_shape"), stage="imaging",
        mask_file=small, pb_file=small, max_samples=None)
    stats, metrics, t = _metrics(out)
    assert list(t["name"]) == ["mask", "pb", "imaging"]
    assert metrics == {}

    empty = _write(tmp_path / "empty_mask.fits", np.zeros((8, 20, 24), np.uint8),
                   _header(8, 20, 24))
    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm_empty"), stage="imaging",
        mask_file=empty, max_samples=None)
    stats, metrics, t = _metrics(out)
    data = fits.getdata(files["cube_file"])
    assert list(metrics) == ["flux_inside_mask", "flux_outside_mask", "masked_fraction"]
    assert metrics["flux_inside_mask"] == 0.0
    assert metrics["masked_fraction"] == 0.0
    assert metrics["flux_outside_mask"] == pytest.approx(float(np.nansum(data)), rel=1e-5)


def test_quality_metrics_bad_associated_file(tmp_path, caplog):
    """An associated file that can't be read as a cube drops only what
    needs it (logged, noted in the sampling metadata); the cube's own
    statistics and the other files' are still written (review of #69)."""
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path)
    pb = _pb(tmp_path)
    bad = tmp_path / "bad.fits"
    bad.write_text("not a FITS file")
    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm_bad"), stage="imaging",
        residual_file=str(bad), mask_file=files["mask_file"], pb_file=pb,
        noise_file=str(bad), max_samples=None)
    stats, metrics, t = _metrics(out)
    assert list(t["name"]) == ["mask", "pb", "imaging"]
    assert _same(stats["imaging"], qacr.compute_statistics(fits.getdata(files["cube_file"])))
    assert "max_pb_correction" in metrics and "rms_in_mask" in metrics
    assert "error" in t.meta["sampling"]["residual"] and "error" in t.meta["sampling"]["noise"]
    assert "residual file not used" in caplog.text

    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm_bad_pp"), stage="postprocess",
        pb_file=str(bad), imaging_file=str(bad), max_samples=None)
    stats, metrics, t = _metrics(out)
    assert list(t["name"]) == ["postprocess"] and metrics == {}
    assert "error" in t.meta["sampling"]["pb"] and "error" in t.meta["sampling"]["imaging"]


def test_postprocess_quality_metrics(tmp_path):
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path)
    pb = _pb(tmp_path)
    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm"), stage="postprocess",
        pb_file=pb, imaging_file=files["noise_file"], max_samples=None)
    stats, metrics, t = _metrics(out)
    assert list(t["name"]) == ["postprocess", "pb", "imaging"]
    data = fits.getdata(files["cube_file"])
    pbd = fits.getdata(pb)
    # Cube x pb, which undoes the correction (bug kept, #64)
    assert metrics["flux_pb_corrected"] == pytest.approx(float(np.nansum(data * pbd)), rel=1e-6)
    assert metrics["max_pb_correction"] == float(1.0 / np.nanmin(pbd[pbd > 0]))

    # A pb and an imaging cube of another shape: statistics of the pb
    # only, as the original
    small = _write(tmp_path / "small.fits", np.ones((8, 5, 5), np.float32), _header(8, 5, 5))
    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm2"), stage="postprocess",
        pb_file=small, imaging_file=small)
    stats, metrics, t = _metrics(out)
    assert list(t["name"]) == ["postprocess", "pb"] and metrics == {}


def test_derived_quality_metrics(tmp_path):
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path, nchan=5)
    # 3D float map with NaN: the mean map is np.nanmean(data, axis=0)
    data = fits.getdata(files["cube_file"])
    out = qacr.write_quality_metrics(infile=files["cube_file"],
                                     outfile_root=str(tmp_path / "d1"), stage="derived")
    stats, metrics, t = _metrics(out)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref2d = qacr.compute_statistics(np.nanmean(data, axis=0))
    assert _same(stats["2d"], ref2d)
    rows = qacr.statistics_from_table(t)
    assert list(t["channel"]) == [-1, 0, 1, 2, 3, 4]
    for k in range(5):
        assert _same(rows[k + 1], qacr.compute_statistics(data[k]))
    assert metrics == {}

    # Integer mask: mean in float64, coverage over all pixels (#64)
    mask = fits.getdata(files["mask_file"])
    mfile = _write(tmp_path / "gal_C1_co21_strictmask.fits", mask, _header(8, 20, 24))
    stats, metrics, _ = _metrics(qacr.write_quality_metrics(
        infile=mfile, outfile_root=str(tmp_path / "d2"), stage="derived"))
    assert _same(stats["2d"], qacr.compute_statistics(np.nanmean(mask, axis=0)))
    assert metrics["mask_coverage"] == float(np.sum(mask > 0) / mask.size)
    assert metrics["n_masked_pixels"] == int(np.sum(mask > 0))

    # 2D map
    mom0 = np.nansum(data, axis=0)
    hdr = _header(1, 20, 24)
    for k in list(hdr):
        if k.endswith("3"):
            del hdr[k]
    hdr["NAXIS"] = 2
    mfile = _write(tmp_path / "gal_C1_co21_broad_mom0.fits", mom0, hdr)
    stats, metrics, t = _metrics(qacr.write_quality_metrics(
        infile=mfile, outfile_root=str(tmp_path / "d3"), stage="derived"))
    assert list(t["name"]) == ["2d"]
    assert _same(stats["2d"], qacr.compute_statistics(fits.getdata(mfile)))


def test_derived_first_100_channels(tmp_path):
    from phangsPipeline import utilsQACubeReport as qacr

    f = _write(tmp_path / "gal_C1_co21_noise.fits", np.ones((103, 3, 4), np.float32),
               _header(103, 3, 4))
    t = Table.read(qacr.write_quality_metrics(infile=f, outfile_root=str(tmp_path / "n"),
                                              stage="derived"))
    assert len(t) == 1 + 100
