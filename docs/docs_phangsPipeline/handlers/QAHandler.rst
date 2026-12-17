#########
QAHandler
#########

This module makes quality assessment (QA) plots of the imaging,
postprocessed and derived products, for each target, configuration and
product (and, for the derived products, each resolution). It only reads
existing products and writes the plots, each with an ECSV table of the
plotted data, below ``qa_root``. The plots are ported from Daizhong Liu's
PHANGS-ALMA QA pipeline.

The derived maps (the moment maps listed in the moment key, the noise
cube and the signal masks) are also checked one by one at each resolution,
each in its own output directory named after the map, e.g.
``derived/ngc1097_12m+7m+tp_co21_1as_broad_mom0/image.png``. The strict
mask is checked at each resolution, the broad and flat masks once, at the
native resolution. A 3D mask is shown as the number of masked channels at
each pixel, with the fraction of the field of view (taken from the derived
cube at the same resolution) that has at least one masked channel.

If the derived products were made with a filename suffix
(``extra_ext`` in ``DerivedHandler.loop_derive_products``), pass the same
suffix to ``loop_qa(extra_ext=...)``. The QA then reads the names that the
derived handler writes with it: the convolved cubes and the moment maps
carry the suffix, the noise cubes and the strict and flat masks don't. The
broad mask is read with the suffix (e.g. ``ngc1097_12m+7m+tp_co21_prior_broadmask.fits``),
because that is the mask the moment maps of the suffixed run are made with,
for example a prior mask put in place before the run. The suffix is also
added to the QA output directories of the derived stage (after the
resolution, e.g. ``derived/ngc1097_12m+7m+tp_co21_1as_prior_broad_mom0/``),
so that the QA of different derivation contexts doesn't overwrite itself.
The imaging and postprocess stages don't use it.

The imaging and postprocessed cubes also get the "cube_show" plots of
Annie Hughes' IDL ``phangs_cube_show.pro`` (via Daizhong Liu's port): the
histograms of the data, residual (imaging only), noise and
channel-averaged noise cubes; the density spectra (2D histograms of pixel
value against channel, with the per-channel statistics on top); the rms
and noise per channel; the moment-0 map of the whole cube; and one map per
channel of the data, residual, noise and their ratios (in a sub-directory
``cube_show_channel_maps``, cut to the field of view, with one table for
the set). The density spectra inside the mask are made only if there is a
mask; the moment-0 map is blank where no channel has data. Each channel also
gets a panel figure (imaging: image, residual, residual in the mask, mask
and primary beam; postprocessed: cube, noise, mask and primary beam), with
per-channel fluxes, residual rms, noise, masked fraction of the field of
view and maximum primary-beam correction in one table, which are then
plotted against channel number and velocity (``Plot_diagnostic_info_*``);
the residual and mask quantities only if there is a residual cube and a
mask. They use the derived noise cube (put on the
grid and in the unit of the cube) and a mask (the clean mask for the
imaging cube if it exists, else the derived strict mask, else the broad
mask). Their statistics are computed once per cube, reading one channel at
a time. For very large cubes, the whole-cube median, robust rms and the
percentiles that set the histogram ranges and the channel-map colour
ranges come from an evenly spread
sample of at most 2e7 values per set; all other values, the histogram
counts included, are exact. The sampling is written in the metadata of
each table.

The noise of the cube_show plots is the derived noise cube, which is made
from the primary-beam corrected cube. At the imaging stage the data cube is
not primary-beam corrected, so towards the edge of the field the noise is
larger than in the data by 1/pb, as in the original package. The noise
plots need the derived products: if the QA is run before the derived stage,
they are skipped and ``rms0`` is NaN.

Some bugs of the original package are fixed (issue #37), so these plots
differ from the original's: the inner quarter of the field includes its
last row and column, as in the IDL code; the number of histogram bins
counts only the finite values, not the NaN pixels; the green curve of the
residual histogram is the data cube outside the mask ("Signal-free Cube",
as in the IDL code) and the legend colours match the curves; the y axes are
labelled "Fraction of pixels". If the noise cube can't be converted to the
unit of the data cube, the noise plots are labelled with the noise unit and
a note is written in the table metadata. A noise cube or mask with the same
shape as the data cube but a different WCS is used as it is, as in the
original, with a note.

Each imaging and postprocessed cube also gets the products of the original
package's interactive report: one image per channel (``channel_images/``,
with one table listing them; velocity from the spectral WCS, colour bar in
BUNIT), the spectra of the cube (sum of the pixel values per channel in
BUNIT, NaN for a channel without finite values, in total, inside and
outside the mask and of the residual; the mask is the clean mask for the
imaging cubes and the derived strict mask, else the broad mask, for the
postprocessed cubes; the residual is for the imaging cubes only;
``spectra.png`` and ``spectra.ecsv``), and its quality metrics
(``quality_metrics.ecsv``, no plot). For an imaging cube these are the
statistics of the cube and of its residual, clean mask, primary beam and
noise cube; with a mask on the cube's grid the sums of the pixel values
inside and outside the mask (``sum_inside_mask``, ``sum_outside_mask``),
``masked_fraction`` (of the field of view) and, if any pixel is masked,
``rms_in_mask``; with a primary beam on the cube's grid the largest
primary-beam correction (``max_pb_correction``); with a residual
``rms_residual`` and ``peak_snr``. For a postprocessed cube they are the
statistics of the cube and of its primary beam, ``max_pb_correction`` and
``sum_times_pb`` (the sum of cube times primary beam), and the statistics
of the parent imaging cube of the same configuration, but only if it has
the cube's shape, as in the original: postprocessed cubes are trimmed, and
``+tp`` configurations have no imaging cube of that name, so this row is in
practice not made (the stages will be compared by the postprocess checks).
Each derived map gets its ``quality_metrics.ecsv`` too (the statistics of
every channel of a cube; for a mask also ``mask_coverage``, the fraction of
the field of view with at least one masked channel, ``n_masked_pixels`` and
``n_fov_pixels``; the product type is in the metadata). A set without
finite values has ``n_valid`` 0 and NaN statistics; its ``n_total``,
``n_nan`` and percentiles are left empty, as in the original. An
associated file that cannot be read drops only what needs it (logged, and
noted in the ``sampling`` metadata: under the file's name, under
``<name>_shape`` for a failed shape check, or under ``sum_times_pb`` if the
primary beam of a postprocessed cube cannot be read with the cube). The
original's errors in these products are fixed (issues #62 to #64; see the module
``utilsQACubeReport``).

The input measurement sets listed in the ms key are checked too
(``do_ms``, included in ``do_all``): for each one, its metadata and
statistics (``ms_info.ecsv``: spectral windows, fields, antennas, baselines,
observations, uv distances) and four plots, the uv coverage, the field
coverage, the spectral window coverage and the baseline distribution, in
``ms/{target}_{project}_{array_tag}_{obsnum}/``. These checks read the MS
with casatools (only casatools is needed, not the rest of CASA); without
it they are recorded as skipped. The main table is read in chunks of rows.
The uv coverage uses every cross-correlation row (the plot shows a seeded
sample of at most 1e5 points, in kλ), the baselines are the antenna pairs
in the data, and the field coverage shows the target pointings with circles
of the primary-beam radius (1.13 λ/D / 2), as offsets in arcsec.

Existing plots are remade by default (``overwrite=True``), because the QA
is usually re-run after the products have changed. With
``overwrite=False``, plots that already exist are kept and recorded as
skipped ("output exists"), even if the products have changed since, so
``overwrite`` must be ``True`` to replace older plots. This holds also when
the inputs of a check can no longer be chosen: its existing output is kept
and the check skipped; without output it is recorded as failed.

.. autofunction:: phangsPipeline.QAHandler.loop_qa
    :noindex:
