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
    def ref(plane, sel):
        # The original's np.nansum, NaN without a finite value (#63)
        v = plane[sel]
        return float(np.nansum(v)) if np.isfinite(v).any() else np.nan

    for k in range(data.shape[0]):
        for key, plane, sel in [("total", data[k], np.isfinite(data[k])),
                                ("masked", data[k], mask[k]), ("unmasked", data[k], ~mask[k]),
                                ("residual", resid[k], np.isfinite(resid[k]))]:
            np.testing.assert_array_equal(t[key][k], ref(plane, sel), err_msg=key)
    # An empty channel or selection gives NaN, not 0 (#63)
    assert np.isnan(t["total"][-1]) and np.isnan(t["masked"][-1])
    assert np.isnan(t["masked"][0]) and np.isfinite(t["unmasked"][0])
    # Velocity from the WCS: CRVAL3 + i * CDELT3 in km/s (#63)
    np.testing.assert_allclose(t["velocity_kms"], 1500.0 - 2.0 * np.arange(8))
    assert t.meta["has_mask"] and t.meta["has_residual"] and t.meta["bunit"] == "K"
    assert t["total"].description == "sum of the finite pixel values (K)"

    # Postprocess: masked spectra with the mask given (the derived mask,
    # #63), never the residual
    t = Table.read(qacr.plot_spectra(
        infile=files["cube_file"], outfile_root=str(tmp_path / "pp"), stage="postprocess",
        mask_file=files["mask_file"], residual_file=files["residual_file"]).replace(".png", ".ecsv"))
    assert t.colnames == ["channel", "velocity_kms", "total", "masked", "unmasked"]
    t = Table.read(qacr.plot_spectra(
        infile=files["cube_file"], outfile_root=str(tmp_path / "pp2"),
        stage="postprocess").replace(".png", ".ecsv"))
    assert t.colnames == ["channel", "velocity_kms", "total"]

    # A mask of another shape is not used
    other = _write(tmp_path / "small_mask.fits", np.ones((8, 5, 5), np.uint8), _header(8, 5, 5))
    sp = qacr.compute_spectra(infile=files["cube_file"], mask_file=other)
    assert not sp["has_mask"] and "masked" not in sp


def test_channel_velocities_on_frequency_axis():
    """Radio velocity with RESTFRQ on a frequency axis (#62, #63);
    NaN without a rest frequency."""
    from phangsPipeline import utilsQACubeReport as qacr

    c = 299792.458
    hdr = fits.Header({"NAXIS": 3, "NAXIS1": 2, "NAXIS2": 2, "NAXIS3": 3,
                       "CTYPE3": "FREQ", "CRVAL3": 230.0e9, "CDELT3": 1.0e6,
                       "CRPIX3": 2.0, "CUNIT3": "Hz", "RESTFRQ": 230.5e9})
    freq = 230.0e9 + 1.0e6 * (np.arange(3) - 1.0)
    np.testing.assert_allclose(qacr.get_channel_velocities(hdr), c * (1 - freq / 230.5e9),
                               rtol=1e-9)
    del hdr["RESTFRQ"]
    assert np.all(np.isnan(qacr.get_channel_velocities(hdr)))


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
    # Velocity from the WCS (#62), BUNIT in the metadata (colour bar)
    np.testing.assert_allclose(t["velocity_kms"], [1500.0, 1498.0, 1496.0])
    assert t.meta["bunit"] == "K"

    # overwrite=False: kept only if every expected image exists (#62)
    with pytest.raises(utilsQA.QACheckSkipped, match="output exists"):
        qacr.plot_channel_images(infile=files["cube_file"], outfile_root=root,
                                 stage="postprocess", overwrite=False)
    # Fewer than the expected images (others don't count): the set is
    # remade, the missing image too, with the same colour range
    before = Table.read(out)
    os.remove(os.path.join(root, "channel_0001.png"))
    open(os.path.join(root, "unrelated.png"), "w").close()
    open(os.path.join(root, "channel_0099.png"), "w").close()
    assert qacr.plot_channel_images(infile=files["cube_file"], outfile_root=root,
                                    stage="postprocess", overwrite=False, max_samples=None)
    assert os.path.isfile(os.path.join(root, "channel_0001.png"))
    after = Table.read(out)
    assert after.meta["vmin"] == before.meta["vmin"] and after.meta["vmax"] == before.meta["vmax"]
    assert list(after["png_file"]) == list(before["png_file"])
    # Images of channels the cube doesn't have are removed, others kept
    assert not os.path.isfile(os.path.join(root, "channel_0099.png"))
    assert os.path.isfile(os.path.join(root, "unrelated.png"))


def test_channel_image_colorbar_label(tmp_path, monkeypatch):
    """The colour bar is labelled with BUNIT, not "Flux (Jy/beam)" (#62)."""
    import matplotlib.figure
    from phangsPipeline import utilsQACubeReport as qacr

    labels = []
    orig = matplotlib.figure.Figure.colorbar

    def spy(self, *args, **kwargs):
        labels.append(kwargs.get("label"))
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "colorbar", spy)
    files = _cube_set(tmp_path, nchan=2)
    qacr.plot_channel_images(infile=files["cube_file"], outfile_root=str(tmp_path / "ci"),
                             stage="postprocess", max_samples=None)
    assert labels == ["K", "K"]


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
    resid = fits.getdata(files["residual_file"]).astype(np.float64)
    assert set(metrics) == {"sum_inside_mask", "sum_outside_mask", "masked_fraction",
                            "max_pb_correction", "rms_residual", "peak_snr", "rms_in_mask"}
    assert metrics["sum_inside_mask"] == pytest.approx(float(np.nansum(data[mask])), rel=1e-6)
    assert metrics["sum_outside_mask"] == pytest.approx(float(np.nansum(data[~mask])), rel=1e-5)
    # Over the field of view: the finite voxels of the cube (#64)
    fov = np.isfinite(data)
    assert metrics["masked_fraction"] == np.count_nonzero(mask & fov) / np.count_nonzero(fov)
    assert metrics["max_pb_correction"] == float(1.0 / np.nanmin(pbd[pbd > 0]))
    assert metrics["rms_in_mask"] == pytest.approx(
        float(np.sqrt(np.nanmean(data[mask] ** 2))), rel=1e-6)
    # Computed now (#64), with the original's formula
    rms = float(np.sqrt(np.nanmean(resid ** 2)))
    assert metrics["rms_residual"] == pytest.approx(rms, rel=1e-12)
    assert metrics["peak_snr"] == pytest.approx(float(np.nanmax(data)) / rms, rel=1e-12)
    assert t.meta["bunit"] == "K"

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
    assert sorted(metrics) == ["masked_fraction", "sum_inside_mask", "sum_outside_mask"]
    assert metrics["sum_inside_mask"] == 0.0
    assert metrics["masked_fraction"] == 0.0
    assert metrics["sum_outside_mask"] == pytest.approx(float(np.nansum(data)), rel=1e-5)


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
    # The shape checks note their errors under '<name>_shape' (review of #77)
    samp = t.meta["sampling"]
    assert "error" in samp["pb"] and "error" in samp["pb_shape"]
    assert "error" in samp["imaging_shape"] and "imaging" not in samp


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
    # Cube x pb, named for what it is (#64)
    assert "flux_pb_corrected" not in metrics
    assert metrics["sum_times_pb"] == pytest.approx(float(np.nansum(data * pbd)), rel=1e-6)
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

    # Integer mask: mean in float64; coverage over the field of view of
    # fov_file, pixels with at least one masked channel (#64)
    mask = fits.getdata(files["mask_file"])
    mfile = _write(tmp_path / "gal_C1_co21_strictmask.fits", mask, _header(8, 20, 24))
    (tmp_path / "fov").mkdir()
    big = _cube_set(tmp_path / "fov")  # its cube has NaN padding: the field of view
    stats, metrics, t = _metrics(qacr.write_quality_metrics(
        infile=mfile, outfile_root=str(tmp_path / "d2"), stage="derived",
        fov_file=big["cube_file"]))
    assert _same(stats["2d"], qacr.compute_statistics(np.nanmean(mask, axis=0)))
    fov = np.any(np.isfinite(fits.getdata(big["cube_file"])), axis=0)
    any_masked = np.any(mask > 0, axis=0)
    assert metrics["n_fov_pixels"] == int(fov.sum())
    assert metrics["n_masked_pixels"] == int((any_masked & fov).sum())
    assert metrics["mask_coverage"] == float((any_masked & fov).sum() / fov.sum())
    assert t.meta["fov_file"] == big["cube_file"]
    # Without fov_file: every pixel counts
    _, metrics, _ = _metrics(qacr.write_quality_metrics(
        infile=mfile, outfile_root=str(tmp_path / "d2b"), stage="derived"))
    assert metrics["mask_coverage"] == float(any_masked.sum() / any_masked.size)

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


def test_derived_all_channels(tmp_path):
    """Every channel, not the first 100 (#64)."""
    from phangsPipeline import utilsQACubeReport as qacr

    f = _write(tmp_path / "gal_C1_co21_noise.fits", np.ones((103, 3, 4), np.float32),
               _header(103, 3, 4))
    t = Table.read(qacr.write_quality_metrics(infile=f, outfile_root=str(tmp_path / "n"),
                                              stage="derived"))
    assert len(t) == 1 + 103 and list(t["channel"][1:]) == list(range(103))


def _truncated_pb(tmp_path, nchan=8, ny=20, nx=24, keep=2):
    """A pb whose header is valid but whose data stop after `keep`
    channels: the header (shape) can be read, the later channels can't."""
    f = _pb(tmp_path, nchan=nchan, ny=ny, nx=nx, name="truncated_pb.fits")
    hdr_bytes = len(fits.getheader(f).tostring())
    with open(f, "r+b") as fh:
        fh.truncate(hdr_bytes + keep * ny * nx * 4)
    return f


def test_postprocess_quality_metrics_unreadable_pb_data(tmp_path, caplog):
    """A pb with a valid header but unreadable data: the cube's own
    statistics are still written, the pb error is recorded, and only
    the metrics that need the pb are dropped (review of #77)."""
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path)
    pb = _truncated_pb(tmp_path)
    assert qacr._cube_shape(pb) == qacr._cube_shape(files["cube_file"])
    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm_trunc"),
        stage="postprocess", pb_file=pb, max_samples=None)
    stats, metrics, t = _metrics(out)
    assert list(t["name"]) == ["postprocess"]
    assert _same(stats["postprocess"], qacr.compute_statistics(fits.getdata(files["cube_file"])))
    assert metrics == {}
    assert "error" in t.meta["sampling"]["sum_times_pb"]
    assert "error" in t.meta["sampling"]["pb"]
    assert "pb file not used for sum_times_pb" in caplog.text


def test_postprocess_quality_metrics_pb_open_error(tmp_path, monkeypatch):
    """The pb can't be opened for the data pass: the same (review of #77)."""
    from phangsPipeline import utilsQACubePlots
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path)
    pb = _pb(tmp_path)
    orig = utilsQACubePlots.open_qa_cube

    def fake_open(infile=None, **kwargs):
        if infile == pb:
            raise OSError("cannot open pb")
        return orig(infile=infile, **kwargs)

    monkeypatch.setattr(utilsQACubePlots, "open_qa_cube", fake_open)
    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm_open"),
        stage="postprocess", pb_file=pb, max_samples=None)
    stats, metrics, t = _metrics(out)
    assert list(t["name"]) == ["postprocess"]
    assert "sum_times_pb" not in metrics and "max_pb_correction" not in metrics
    assert "cannot open pb" in t.meta["sampling"]["sum_times_pb"]["error"]


def test_quality_metrics_shape_errors_in_separate_keys(tmp_path, monkeypatch):
    """A failed shape check of the mask or pb is noted under
    '<name>_shape': the sampling of the set is kept, and the pb
    statistics of a postprocessed cube are still made (review of #77)."""
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path)
    pb = _pb(tmp_path)
    orig = qacr._cube_shape

    def fake_shape(infile):
        if infile in (files["mask_file"], pb):
            raise ValueError("bad header")
        return orig(infile)

    monkeypatch.setattr(qacr, "_cube_shape", fake_shape)

    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm_img"), stage="imaging",
        mask_file=files["mask_file"], pb_file=pb, max_samples=None)
    stats, metrics, t = _metrics(out)
    samp = t.meta["sampling"]
    assert list(t["name"]) == ["mask", "pb", "imaging"]
    assert samp["mask"]["exact"] and "error" not in samp["mask"]
    assert samp["pb"]["exact"] and "error" not in samp["pb"]
    assert "error" in samp["mask_shape"] and "error" in samp["pb_shape"]
    assert metrics == {}

    out = qacr.write_quality_metrics(
        infile=files["cube_file"], outfile_root=str(tmp_path / "qm_pp"), stage="postprocess",
        pb_file=pb, max_samples=None)
    stats, metrics, t = _metrics(out)
    samp = t.meta["sampling"]
    assert list(t["name"]) == ["postprocess", "pb"]
    assert _same(stats["pb"], qacr.compute_statistics(fits.getdata(pb)))
    assert samp["pb"]["exact"] and "error" in samp["pb_shape"]
    assert metrics == {}


def test_channel_images_incomplete_set_redrawn_in_full(tmp_path, monkeypatch):
    """overwrite=False with an incomplete set: every image is drawn
    again, so all share the colour range of the table (review of #77)."""
    import matplotlib.figure
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path, nchan=3)
    root = str(tmp_path / "channel_images")
    qacr.plot_channel_images(infile=files["cube_file"], outfile_root=root,
                             stage="postprocess", max_samples=None)
    # A new cube with another colour range, and one image missing
    data = fits.getdata(files["cube_file"])
    fits.writeto(files["cube_file"], data * 10, fits.getheader(files["cube_file"]),
                 overwrite=True)
    os.remove(os.path.join(root, "channel_0001.png"))

    saved = []
    orig = matplotlib.figure.Figure.savefig

    def spy(self, fname, *args, **kwargs):
        saved.append(os.path.basename(str(fname)))
        return orig(self, fname, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy)
    out = qacr.plot_channel_images(infile=files["cube_file"], outfile_root=root,
                                   stage="postprocess", overwrite=False, max_samples=None)
    assert sorted(saved) == ["channel_%04d.png" % k for k in range(3)]
    t = Table.read(out)
    valid = (data * 10)[np.isfinite(data)]
    assert t.meta["vmin"] == float(np.percentile(valid, 2))


def test_channel_images_no_outfile_root(tmp_path):
    """outfile_root=None: an error, not a TypeError (review of #77)."""
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path, nchan=2)
    assert qacr.plot_channel_images(infile=files["cube_file"], outfile_root=None,
                                    stage="postprocess") is None


def test_derived_quality_metrics_product_type_in_meta(tmp_path):
    """The product type is in the table metadata, not in 'sampling'
    (review of #77)."""
    from phangsPipeline import utilsQACubeReport as qacr

    files = _cube_set(tmp_path, nchan=3)
    out = qacr.write_quality_metrics(infile=files["cube_file"],
                                     outfile_root=str(tmp_path / "d"), stage="derived")
    t = Table.read(out)
    assert "product_type" in t.meta
    assert "product_type" not in t.meta["sampling"]
