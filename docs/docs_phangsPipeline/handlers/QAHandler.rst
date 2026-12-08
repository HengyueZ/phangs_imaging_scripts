#########
QAHandler
#########

This module makes quality assessment (QA) plots of the imaging,
postprocessed and derived products, for each target, configuration and
product (and, for the derived products, each resolution). It only reads
existing products and writes the plots, each with an ECSV table of the
plotted data, below ``qa_root``. The plots are ported from Daizhong Liu's
PHANGS-ALMA QA pipeline.

.. autofunction:: phangsPipeline.QAHandler.loop_qa
    :noindex:
