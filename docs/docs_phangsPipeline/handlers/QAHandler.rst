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
Annie Hughes' IDL ``phangs_cube_show.pro`` (via Daizhong Liu's port), so far
the histograms of the data, residual (imaging only), noise and
channel-averaged noise cubes. They use the derived noise cube (put on the
grid and in the unit of the cube) and a mask (the clean mask for the
imaging cube if it exists, else the derived strict mask, else the broad
mask). Their statistics are computed once per cube, reading one channel at
a time. For very large cubes, the whole-cube median, robust rms and the
percentiles that set the histogram ranges come from an evenly spread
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

Existing plots are remade by default (``overwrite=True``), because the QA
is usually re-run after the products have changed. With
``overwrite=False``, plots that already exist are kept and recorded as
skipped ("output exists"), even if the products have changed since, so
``overwrite`` must be ``True`` to replace older plots.

.. autofunction:: phangsPipeline.QAHandler.loop_qa
    :noindex:
