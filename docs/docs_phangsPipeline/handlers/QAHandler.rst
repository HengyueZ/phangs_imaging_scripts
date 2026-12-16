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

The imaging and postprocessed cubes also get the "cube_show" plots of
Annie Hughes' IDL ``phangs_cube_show.pro`` (via Daizhong Liu's port): the
histograms of the data, residual (imaging only), noise and
channel-averaged noise cubes; the density spectra (2D histograms of pixel
value against channel, with the per-channel statistics on top); the rms
and noise per channel; the moment-0 map of the whole cube; and one map per
channel of the data, residual, noise and their ratios (in a sub-directory
``cube_show_channel_maps``, with one table for the set). They use the derived noise cube (put on the
grid and in the unit of the cube) and a mask (the clean mask for the
imaging cube if it exists, else the derived strict mask, else the broad
mask). Their statistics are computed once per cube, reading one channel at
a time. For very large cubes, the whole-cube median, robust rms and the
percentiles that set the histogram ranges and the channel-map colour
ranges come from an evenly spread
sample of at most 2e7 values per set; all other values, the histogram
counts included, are exact. The sampling is written in the metadata of
each table.

Existing plots are remade by default (``overwrite=True``), because the QA
is usually re-run after the products have changed. With
``overwrite=False``, plots that already exist are kept and recorded as
skipped ("output exists"), even if the products have changed since, so
``overwrite`` must be ``True`` to replace older plots.

.. autofunction:: phangsPipeline.QAHandler.loop_qa
    :noindex:
