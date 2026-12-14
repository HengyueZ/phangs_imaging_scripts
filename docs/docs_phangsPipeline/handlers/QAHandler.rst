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

Existing plots are remade by default (``overwrite=True``), because the QA
is usually re-run after the products have changed. With
``overwrite=False``, plots that already exist are kept and recorded as
skipped ("output exists"), even if the products have changed since, so
``overwrite`` must be ``True`` to replace older plots.

.. autofunction:: phangsPipeline.QAHandler.loop_qa
    :noindex:
