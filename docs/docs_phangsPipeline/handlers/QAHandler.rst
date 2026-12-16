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

Existing plots are remade by default (``overwrite=True``), because the QA
is usually re-run after the products have changed. With
``overwrite=False``, plots that already exist are kept and recorded as
skipped ("output exists"), even if the products have changed since, so
``overwrite`` must be ``True`` to replace older plots.

.. autofunction:: phangsPipeline.QAHandler.loop_qa
    :noindex:
