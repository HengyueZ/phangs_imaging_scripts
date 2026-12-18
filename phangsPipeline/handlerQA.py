"""QAHandler

This module runs the quality assessment (QA) of the pipeline
products. It makes diagnostic plots from the input measurement sets,
and from the imaging, postprocessed, and derived products of each
target, product and configuration, and writes them to a subdirectory
of qa_root (set in the master key).

The QA handler only reads existing products and does not change
them. It is run after the other pipeline stages, e.g. by setting
do_qa = True in the pipeline run script.

The QA plots are ported from the PHANGS-ALMA QA pipeline
(phangs_alma_qa_pipeline) written by Daizhong Liu, which includes
diagnostics derived from IDL code by Annie Hughes. Input file names
are built from the key files here, rather than found by matching
file name patterns as in the original package.

Output file names:
    {qa_root}/{dir}/{stage}/{target}_{config}_{product}/{plot}.png
    {qa_root}/{dir}/{stage}/{target}_{config}_{product}/{plot}.ecsv

where {dir} is the target's directory from the dir_key file (as for
the other stages, e.g. ngc3627 for the target ngc3627_1), stage is
one of 'imaging', 'postprocess' or 'derived', and the .ecsv file is an astropy Table of the data that were plotted. The
derived QA is run once per resolution, at the native resolution and
at each angular and physical resolution in the derived keys (as in
handlerDerived), and the directory name then ends in _{res_tag},
e.g. {target}_{config}_{product}_0p5as.

The derived maps (the moment maps in the moment key and the noise
cube) are checked one by one at each resolution, each in its own
directory named after the map:
    {qa_root}/{dir}/derived/{target}_{config}_{product}[_{res_tag}]_{map}/{plot}.png
e.g. ngc1097_12m+7m+tp_co21_1as_broad_mom0/image.png, where {map} is
the moment's file extension without the leading underscore (from the
moment key) or 'noise'.

The input measurement sets (MS) listed in the ms_key are checked one
by one (stage 'ms', issue #53), each in its own directory named after
its entry in the ms_key:
    {qa_root}/{dir}/ms/{target}_{project}_{array_tag}_{obsnum}/{plot}.png
The MS checks read the MS with casatools; without CASA they are
recorded as skipped.

Existing QA plots are remade by default (overwrite = True), because
the QA is usually re-run after the products have changed. With
overwrite = False, plots whose PNG and ECSV both exist are kept and
recorded as skipped ("output exists"); this is faster, but the kept
plots may describe older versions of the products. Use
overwrite = True to replace older plots.

This module is pure Python and does not require CASA, except for the
MS checks (casatools, imported only when an MS is read).

Example:
    $ ipython
    from phangsPipeline import handlerKeys as kh
    from phangsPipeline import handlerQA as qh
    this_kh = kh.KeyHandler(master_key = 'phangsalma_keys/master_key.txt')
    this_qh = qh.QAHandler(key_handler = this_kh)
    this_qh.set_targets(only = ['ngc1097'])
    this_qh.set_interf_configs(only = ['12m+7m'])
    this_qh.set_feather_configs(only = ['12m+7m+tp'])
    this_qh.set_line_products(only = ['co21'])
    this_qh.set_no_cont_products(no_cont = True)
    this_qh.loop_qa(do_all = True, imaging_method = 'tclean')

"""

import logging
import os

from . import handlerTemplate
from . import utilsFilenames
from . import utilsQA
from . import utilsQAChannelPanels
from . import utilsQACubePlots
from . import utilsQACubeReport
from . import utilsQACubeShow
from . import utilsQACubeShowPlots
from . import utilsQAMapPlots
from . import utilsQAMS

logger = logging.getLogger(__name__)

# QA checks run for each pipeline stage, in this order, as (check name,
# plot function). Each function is called by QAHandler._run_qa_checks
# with infile, outfile_root ({outdir}/{check name}), stage and
# overwrite, and for the derived stage also res_tag. A ported plot is
# added by adding it to the lists here.
#
# The lists hold the function objects, taken when this module is
# imported, so a test that replaces a plot function must patch
# QA_CHECKS (e.g. with monkeypatch.setitem), not utilsQACubePlots.
#
# For the derived stage the original package makes beam_info for every
# 2D derived map; here it is made once per resolution, from the cube at
# that resolution, whose beam the moment maps inherit (QA port
# deviation, see issue #6).

QA_CHECKS = {
    # Run on each input measurement set in the ms_key, see
    # QAHandler.task_qa_ms. The MS is read once and shared by the
    # checks (utilsQAMS.MSData).
    'ms': [
        ('ms_info', utilsQAMS.write_ms_info),  # issue #53
        ('uv_coverage', utilsQAMS.plot_uv_coverage),  # issue #54
        ('field_coverage', utilsQAMS.plot_field_coverage),  # issue #55
        ('spw_coverage', utilsQAMS.plot_spw_coverage),  # issue #56
        ('baseline_distribution', utilsQAMS.plot_baseline_distribution),  # issue #57
    ],
    'imaging': [
        ('cube_statistics', utilsQACubePlots.plot_cube_statistics),  # issue #5
        ('beam_info', utilsQACubePlots.plot_beam_info),  # issue #6
        ('channel_maps', utilsQACubePlots.plot_channel_maps),  # issue #10
        ('datahisto', utilsQACubeShowPlots.plot_cube_show_datahisto),  # issue #26
        ('datahisto_zoom', utilsQACubeShowPlots.plot_cube_show_datahisto_zoom),  # issue #26
        ('residshisto', utilsQACubeShowPlots.plot_cube_show_residshisto),  # issue #27
        ('noisehisto', utilsQACubeShowPlots.plot_cube_show_noisehisto),  # issue #28
        ('avnoisehisto', utilsQACubeShowPlots.plot_cube_show_avnoisehisto),  # issue #29
        ('c1_stats_per_channel', utilsQACubeShowPlots.plot_cube_show_c1_stats_per_channel),  # issue #30
        ('c1_stats_per_channel_zoom', utilsQACubeShowPlots.plot_cube_show_c1_stats_per_channel_zoom),  # issue #30
        ('c1_stats_per_channel_mask', utilsQACubeShowPlots.plot_cube_show_c1_stats_per_channel_mask),  # issue #30
        ('c1_stats_per_channel_zoom_mask', utilsQACubeShowPlots.plot_cube_show_c1_stats_per_channel_zoom_mask),  # issue #30
        ('r1_stats_per_channel', utilsQACubeShowPlots.plot_cube_show_r1_stats_per_channel),  # issue #30
        ('r1_stats_per_channel_mask', utilsQACubeShowPlots.plot_cube_show_r1_stats_per_channel_mask),  # issue #30
        ('n1_stats_per_channel', utilsQACubeShowPlots.plot_cube_show_n1_stats_per_channel),  # issue #30
        ('n1_stats_per_channel_mask', utilsQACubeShowPlots.plot_cube_show_n1_stats_per_channel_mask),  # issue #30
        ('rms_per_channel', utilsQACubeShowPlots.plot_cube_show_rms_per_channel),  # issue #31
        ('c1mom0', utilsQACubeShowPlots.plot_cube_show_c1mom0),  # issue #32
        ('c1mom0_sat', utilsQACubeShowPlots.plot_cube_show_c1mom0_sat),  # issue #32
        ('cube_show_channel_maps', utilsQACubeShowPlots.plot_cube_show_channel_maps),  # issue #33
        ('imaging_cube_and_mask', utilsQAChannelPanels.plot_channel_panels),  # issue #34
        ('Plot_diagnostic_info_total_flux_per_channel', utilsQAChannelPanels.plot_diagnostic_info_total_flux_per_channel),  # issue #36
        ('Plot_diagnostic_info_total_residual_per_channel', utilsQAChannelPanels.plot_diagnostic_info_total_residual_per_channel),  # issue #36
        ('Plot_diagnostic_info_rms_noise_per_channel', utilsQAChannelPanels.plot_diagnostic_info_rms_noise_per_channel),  # issue #36
        ('Plot_diagnostic_info_masked_areal_fraction', utilsQAChannelPanels.plot_diagnostic_info_masked_areal_fraction),  # issue #36
        ('Plot_diagnostic_info_max_pbcorr', utilsQAChannelPanels.plot_diagnostic_info_max_pbcorr),  # issue #36
        ('channel_images', utilsQACubeReport.plot_channel_images),  # issue #59
        ('spectra', utilsQACubeReport.plot_spectra),  # issue #60
        ('quality_metrics', utilsQACubeReport.write_quality_metrics),  # issue #61
        ('summary', utilsQACubePlots.plot_summary),  # issue #14
    ],
    'postprocess': [
        ('cube_statistics', utilsQACubePlots.plot_cube_statistics),  # issue #5
        ('beam_info', utilsQACubePlots.plot_beam_info),  # issue #6
        ('channel_maps', utilsQACubePlots.plot_channel_maps),  # issue #10
        ('datahisto', utilsQACubeShowPlots.plot_cube_show_datahisto),  # issue #26
        ('datahisto_zoom', utilsQACubeShowPlots.plot_cube_show_datahisto_zoom),  # issue #26
        ('noisehisto', utilsQACubeShowPlots.plot_cube_show_noisehisto),  # issue #28
        ('avnoisehisto', utilsQACubeShowPlots.plot_cube_show_avnoisehisto),  # issue #29
        ('c1_stats_per_channel', utilsQACubeShowPlots.plot_cube_show_c1_stats_per_channel),  # issue #30
        ('c1_stats_per_channel_zoom', utilsQACubeShowPlots.plot_cube_show_c1_stats_per_channel_zoom),  # issue #30
        ('c1_stats_per_channel_mask', utilsQACubeShowPlots.plot_cube_show_c1_stats_per_channel_mask),  # issue #30
        ('c1_stats_per_channel_zoom_mask', utilsQACubeShowPlots.plot_cube_show_c1_stats_per_channel_zoom_mask),  # issue #30
        ('n1_stats_per_channel', utilsQACubeShowPlots.plot_cube_show_n1_stats_per_channel),  # issue #30
        ('n1_stats_per_channel_mask', utilsQACubeShowPlots.plot_cube_show_n1_stats_per_channel_mask),  # issue #30
        ('rms_per_channel', utilsQACubeShowPlots.plot_cube_show_rms_per_channel),  # issue #31
        ('c1mom0', utilsQACubeShowPlots.plot_cube_show_c1mom0),  # issue #32
        ('c1mom0_sat', utilsQACubeShowPlots.plot_cube_show_c1mom0_sat),  # issue #32
        ('cube_show_channel_maps', utilsQACubeShowPlots.plot_cube_show_channel_maps),  # issue #33
        ('postprocess_cubes', utilsQAChannelPanels.plot_channel_panels),  # issue #35
        ('Plot_diagnostic_info_total_flux_per_channel', utilsQAChannelPanels.plot_diagnostic_info_total_flux_per_channel),  # issue #36
        ('Plot_diagnostic_info_rms_noise_per_channel', utilsQAChannelPanels.plot_diagnostic_info_rms_noise_per_channel),  # issue #36
        ('Plot_diagnostic_info_masked_areal_fraction', utilsQAChannelPanels.plot_diagnostic_info_masked_areal_fraction),  # issue #36
        ('Plot_diagnostic_info_max_pbcorr', utilsQAChannelPanels.plot_diagnostic_info_max_pbcorr),  # issue #36
        ('channel_images', utilsQACubeReport.plot_channel_images),  # issue #59
        ('spectra', utilsQACubeReport.plot_spectra),  # issue #60
        ('quality_metrics', utilsQACubeReport.write_quality_metrics),  # issue #61
        ('summary', utilsQACubePlots.plot_summary),  # issue #14
    ],
    'derived': [
        ('beam_info', utilsQACubePlots.plot_beam_info),  # issue #6
    ],
    # Run on each derived map (moment maps and the noise cube) at each
    # resolution, see QAHandler._task_qa_derived_maps
    'derived_maps': [
        ('image', utilsQAMapPlots.plot_derived_image),  # issue #20
        ('histogram', utilsQAMapPlots.plot_derived_histogram),  # issue #21
        ('derived_summary', utilsQAMapPlots.plot_derived_summary),  # issue #22
        ('quality_metrics', utilsQACubeReport.write_quality_metrics),  # issue #61
    ],
}

# The cube_show checks (issues #25-#36, and the per-channel panels
# and step plots, #34-#36): they share the statistics of
# their cube (utilsQACubeShowPlots.CubeShowData), computed once per
# cube when the first of them runs (decided 2026-12-14, QA_PLAN §9)

CUBE_SHOW_CHECKS = ['datahisto', 'datahisto_zoom', 'residshisto', 'noisehisto',
                    'avnoisehisto', 'c1_stats_per_channel', 'c1_stats_per_channel_zoom',
                    'c1_stats_per_channel_mask', 'c1_stats_per_channel_zoom_mask',
                    'r1_stats_per_channel', 'r1_stats_per_channel_mask',
                    'n1_stats_per_channel', 'n1_stats_per_channel_mask',
                    'rms_per_channel', 'c1mom0', 'c1mom0_sat', 'cube_show_channel_maps',
                    'imaging_cube_and_mask', 'postprocess_cubes']
CUBE_SHOW_CHECKS += ['Plot_diagnostic_info_' + t for t in [
    'total_flux_per_channel', 'total_residual_per_channel', 'rms_noise_per_channel',
    'masked_areal_fraction', 'max_pbcorr']]


# The checks that write a set of PNGs in the sub-directory
# {outfile_root}/ and one table listing them, not {outfile_root}.png

PNG_SET_CHECKS = ['cube_show_channel_maps', 'imaging_cube_and_mask', 'postprocess_cubes']


def _raise_input_error(error, check_name=None):
    """
    The function run instead of a QA check whose inputs could not be
    chosen (check_kwargs holds the error, see
    QAHandler._check_kwargs_or_error): it raises, so the check is
    recorded as failed with the reason and the other checks still run.
    Existing output is checked first, as the check itself would do:
    with overwrite=False and the output there, the check is skipped
    ("output exists"), not failed (review of #69). quality_metrics
    writes only a table, so for it the table alone counts; the checks
    that write a set of PNGs in a sub-directory (PNG_SET_CHECKS) use
    the rule of the checks themselves (utilsQA.check_existing_qa_png_set).
    """

    def check(**kwargs):
        outfile_root = kwargs.get('outfile_root')
        overwrite = kwargs.get('overwrite', True)
        if check_name == 'quality_metrics':
            utilsQACubeReport.check_existing_qa_table(outfile_root=outfile_root,
                                                      overwrite=overwrite)
        elif check_name in PNG_SET_CHECKS:
            utilsQA.check_existing_qa_png_set(outfile_root=outfile_root, overwrite=overwrite)
        else:
            utilsQA.check_existing_qa_output(outfile_root=outfile_root, overwrite=overwrite)
        raise RuntimeError("inputs could not be chosen: " + repr(error))

    return (check)


class QAHandler(handlerTemplate.HandlerTemplate):


    ############
    # __init__ #
    ############

    def __init__(
            self,
            key_handler=None,
            dry_run=False,
    ):
        """
        Class to make quality assessment (QA) plots from the imaging,
        postprocessed and derived products.
        """

        # inherit template class
        handlerTemplate.HandlerTemplate.__init__(self,
                                                 key_handler=key_handler,
                                                 dry_run=dry_run)

        # Record of what was run, skipped or failed
        self._qa_results = []

    ########################
    # Main processing loop #
    ########################

    def loop_qa(
            self,
            do_all: bool = False,
            do_imaging: bool = False,
            do_postprocess: bool = False,
            do_derived: bool = False,
            do_ms: bool = False,
            imaging_method: str = 'tclean',
            extra_ext: str = '',
            make_directories: bool = True,
            overwrite: bool = True,
    ):
        """
        Loops over the full set of targets, spectral products and
        configurations to make the QA plots. Toggle the pipeline stages
        to check using the do_XXX booleans. Stages are run in the
        order ms, imaging, postprocess, derived.

        Args:
            do_all (bool, optional): If True, will run the QA for all
                stages. Defaults to False.
            do_imaging (bool, optional): If True, will run the QA on the
                imaging products. Defaults to False.
            do_postprocess (bool, optional): If True, will run the QA
                on the postprocessed products. Defaults to False.
            do_derived (bool, optional): If True, will run the QA on the
                derived products. Defaults to False.
            do_ms (bool, optional): If True, will run the QA on the
                input measurement sets of the selected targets and
                interferometric configurations (the ms_key entries,
                see task_qa_ms). Needs casatools; without CASA the MS
                checks are recorded as skipped. Nothing is checked if
                no interferometric configuration is selected. Last in
                the signature so that positional calls written before
                the MS stage keep their meaning. Defaults to False.
            imaging_method (str, optional): Imaging method used to make
                the cubes, either 'tclean' or 'sdintimaging'. This sets
                the imaging file names and should match the value used
                in the imaging and postprocessing. Defaults to 'tclean'.
            extra_ext (str, optional): Filename suffix of the derived
                products, as given to
                handlerDerived.loop_derive_products (e.g. '_prior_co21').
                Only the derived stage uses it, as in the pipeline (see
                task_qa_derived); it is also added to the QA output
                directories of the derived stage, so that QA of
                different derivation contexts doesn't overwrite itself.
                Defaults to ''.
            make_directories (bool, optional): If True, will make the
                directories if they don't already exist. Defaults to True.
            overwrite (bool, optional): If True, existing QA plots are
                remade. If False, plots whose PNG and ECSV both exist
                are kept and recorded as skipped ("output exists"),
                even if the products have changed since. Must be True
                to replace older plots. Defaults to True.
        """

        if do_all:
            do_ms = True
            do_imaging = True
            do_postprocess = True
            do_derived = True

        # Error checking

        if len(self.get_targets()) == 0:
            logger.error("Need a target list.")
            return (None)

        if len(self.get_all_products()) == 0:
            logger.error("Need a products list.")
            return (None)

        if not self._kh.has_qa_root():
            logger.error("The qa root directory has not been set.")
            logger.error("Please set qa_root in your master_key file to run the QA.")
            return (None)

        if imaging_method not in ['tclean', 'sdintimaging']:
            logger.error("imaging_method %s not recognised" % imaging_method)
            return (None)

        # Start a new record of what was run, skipped or failed, so
        # that a second call does not also report the first one

        self._qa_results = []

        # If requested, make the directories

        if make_directories and not self._dry_run:
            self._kh.make_missing_directories(qa=True)

        # QA of the input measurement sets, one per entry of the
        # ms_key (target, project, array tag, obsnum), as the original
        # package reads them. The MS of the parts of a linear mosaic
        # are included, as in the staging; each MS is checked once.

        if do_ms:

            # An empty list means that every interferometric config
            # was excluded (or the key has none). It must not reach
            # loop_over_input_ms, where config=None means no filter,
            # which would read every MS of the ms_key, single-dish
            # ones included (review of #70).
            interf_configs = self.get_interf_configs()
            if interf_configs is None or len(interf_configs) == 0:
                logger.info("No interferometric configs selected; skipping the MS QA")
            else:
                done_ms = []
                for this_target in self.get_targets():
                    for this_ms in self._kh.loop_over_input_ms(
                            target=this_target, config=interf_configs, check_linmos=True):
                        if this_ms in done_ms:
                            continue
                        done_ms.append(this_ms)
                        ms_target, ms_project, ms_array_tag, ms_obsnum = this_ms
                        self.task_qa_ms(
                            target=ms_target, project=ms_project, array_tag=ms_array_tag,
                            obsnum=ms_obsnum, overwrite=overwrite)

        # QA of the imaging products. These only exist for the
        # interferometric configurations.

        if do_imaging:

            for this_target, this_product, this_config in \
                    self.looper(do_targets=True, do_products=True, do_configs=True,
                                just_interf=True):

                self.task_qa_imaging(
                    target=this_target, config=this_config, product=this_product,
                    imaging_method=imaging_method, overwrite=overwrite)

        # QA of the postprocessed products.

        if do_postprocess:

            for this_target, this_product, this_config in \
                    self.looper(do_targets=True, do_products=True, do_configs=True):

                self.task_qa_postprocess(
                    target=this_target, config=this_config, product=this_product,
                    overwrite=overwrite)

        # QA of the derived products.

        if do_derived:

            for this_target, this_product, this_config in \
                    self.looper(do_targets=True, do_products=True, do_configs=True):

                # Native resolution first, then all angular and
                # physical resolutions, in the same order as
                # handlerDerived.loop_derive_products.

                res_tag_list = [None]

                res_dict = self._kh.get_ang_res_dict(
                    config=this_config, product=this_product)
                res_list = list(res_dict)
                if len(res_list) > 0:
                    res_list.sort()
                res_tag_list += res_list

                res_dict = self._kh.get_phys_res_dict(
                    config=this_config, product=this_product)
                res_list = list(res_dict)
                if len(res_list) > 0:
                    res_list.sort()
                res_tag_list += res_list

                for this_res_tag in res_tag_list:
                    self.task_qa_derived(
                        target=this_target, config=this_config, product=this_product,
                        res_tag=this_res_tag, extra_ext=extra_ext, overwrite=overwrite)

        # Report

        self._report_qa_results()

        return (self._qa_results)

    ###########################################
    # Defined file names for various products #
    ###########################################

    def _fname_dict(
            self,
            target=None,
            config=None,
            product=None,
            imaging_method='tclean',
            res_tag=None,
            extra_ext='',
    ):
        """
        Function to define the input file names used in the QA. These
        follow the names written by the imaging, postprocess and
        derived handlers. The res_tag (e.g. '0p5as', default None for
        the native resolution) only changes the derived file names and
        the name of the output directory (qa_stem).

        extra_ext (issue #16) is the filename suffix given to
        handlerDerived.loop_derive_products. The names follow what
        handlerDerived writes with it: the suffix is added to the
        derived cube ({res_tag}{extra_ext}) and so to the moment maps
        (momentroot), but not to the noise cube and the strict and flat
        masks, whose tasks pass it as extra_ext_in, which only renames
        the postprocessed input. The broad mask is the exception: it is
        read with the suffix ({extra_ext}_broadmask), the name
        task_generate_moments reads (extra_ext_out), e.g. a prior mask
        put in place by the user. It is also added to qa_stem. The imaging
        and postprocess names don't use it: handlerPostprocess's loop
        never passes one.
        """

        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
        # Error checking
        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

        if target is None:
            raise Exception("Need a target.")
        if product is None:
            raise Exception("Need a product.")
        if config is None:
            raise Exception("Need a config.")

        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
        # Initialize
        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

        fname_dict = {}

        # Resolution string, as in handlerDerived._fname_dict

        fname_dict['res_tag'] = res_tag
        if res_tag is None:
            res_tag = ''

        # Root of the output directory name for this target, config,
        # product (and resolution) combination

        fname_dict['qa_stem'] = utilsFilenames.get_cube_filename(
            target=target, config=config, product=product,
            ext=res_tag + extra_ext,
            casa=False).replace('.fits', '')

        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
        # Imaging products
        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

        # FITS names written by casaImagingRoutines.export_imaging_to_fits.
        # sdintimaging writes the joint cube as _joint_cube.fits,
        # _joint_cube_residual.fits, etc.

        if imaging_method == 'tclean':
            imaging_ext = ''
        elif imaging_method == 'sdintimaging':
            imaging_ext = 'joint_cube'
        else:
            logger.error('imaging_method %s not recognised' % imaging_method)
            raise Exception('imaging_method %s not recognised' % imaging_method)

        for tag in ['residual', 'pb', 'mask', 'model', 'psf', 'weight']:
            fname_dict['imaging_' + tag] = utilsFilenames.get_cube_filename(
                target=target, config=config, product=product,
                ext=imaging_ext + '_' + tag,
                casa=False)

        fname_dict['imaging_cube'] = utilsFilenames.get_cube_filename(
            target=target, config=config, product=product,
            ext=imaging_ext,
            casa=False)

        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
        # Postprocessed products
        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

        # FITS names written by handlerPostprocess

        fname_dict['postprocess_cube'] = utilsFilenames.get_cube_filename(
            target=target, config=config, product=product,
            ext='pbcorr_trimmed_k',
            casa=False)

        fname_dict['postprocess_pb'] = utilsFilenames.get_cube_filename(
            target=target, config=config, product=product,
            ext='trimmed_pb',
            casa=False)

        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
        # Derived products
        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

        # FITS names written by handlerDerived (see its _fname_dict).
        # At the native resolution the cube is a copy of the
        # postprocessed cube; at other resolutions it is convolved.
        # The broad mask is the same for all resolutions.

        fname_dict['derived_cube'] = utilsFilenames.get_cube_filename(
            target=target, config=config, product=product,
            ext=res_tag + extra_ext,
            casa=False)

        # The cube the noise and masks are made from: without
        # extra_ext (handlerDerived passes it as extra_ext_in there)

        fname_dict['derived_cube_noext'] = utilsFilenames.get_cube_filename(
            target=target, config=config, product=product,
            ext=res_tag,
            casa=False)

        for tag in ['noise', 'strictmask']:
            fname_dict['derived_' + tag] = utilsFilenames.get_cube_filename(
                target=target, config=config, product=product,
                ext=res_tag + '_' + tag,
                casa=False)

        # The broad and flat masks have no resolution tag in
        # handlerDerived._fname_dict: one file per product. The flat
        # masks are rebuilt at every resolution into that one file, so
        # the file may hold the last resolution built (issue #49).

        for tag in ['broadmask', 'flatstrictmask', 'flatbroadmask']:
            fname_dict['derived_' + tag] = utilsFilenames.get_cube_filename(
                target=target, config=config, product=product,
                ext=tag,
                casa=False)

        # ... except the broad mask of a suffixed context: the moments
        # read {extra_ext}_broadmask (task_generate_moments uses
        # extra_ext_out for it), e.g. a prior mask put in place by the
        # user, so that is the mask that shaped the suffixed moments

        if extra_ext:
            fname_dict['derived_broadmask'] = utilsFilenames.get_cube_filename(
                target=target, config=config, product=product,
                ext=extra_ext + '_broadmask',
                casa=False)

        # Root of the moment map names, as handlerDerived's
        # 'momentroot': the maps are {momentroot}{ext}.fits, with ext
        # from the moment key (e.g. _broad_mom0)

        fname_dict['derived_momentroot'] = fname_dict['derived_cube'].replace('.fits', '')

        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%
        # Return
        # &%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%

        return (fname_dict)

    def _get_qa_outdir(
            self,
            target=None,
            config=None,
            product=None,
            stage=None,
            res_tag=None,
            derived_map=None,
            extra_ext='',
    ):
        """
        Return the QA output directory for a target, config, product
        and pipeline stage:

        {qa_root}/{dir}/{stage}/{target}_{config}_{product}/

        or, for a derived product at a resolution res_tag,

        {qa_root}/{dir}/{stage}/{target}_{config}_{product}_{res_tag}/

        and, for a derived map (derived_map, e.g. 'broad_mom0'),

        {qa_root}/{dir}/{stage}/{target}_{config}_{product}[_{res_tag}]_{derived_map}/

        where {dir} is the target's directory from the dir_key file
        (see KeyHandler.get_qa_dir_for_target). For the derived stage,
        extra_ext follows the res_tag ({res_tag}{extra_ext}, issue #16).
        """

        qa_dir = self._kh.get_qa_dir_for_target(target=target, changeto=False)
        if qa_dir is None:
            return (None)

        fname_dict = self._fname_dict(
            target=target, config=config, product=product, res_tag=res_tag,
            extra_ext=extra_ext)

        qa_stem = fname_dict['qa_stem']
        if derived_map is not None:
            qa_stem += '_' + derived_map

        outdir = os.path.abspath(qa_dir) + '/' + stage + '/' + qa_stem + '/'

        return (outdir)

    ######################################
    # Record of what was run and skipped #
    ######################################

    def _record_qa_result(
            self,
            stage=None,
            target=None,
            config=None,
            product=None,
            res_tag=None,
            check=None,
            status=None,
            reason='',
            outfile=None,
            derived_map=None,
            extra_ext='',
            ms_name=None,
    ):
        """
        Append the outcome of one QA check to the results list.
        Status is 'done', 'skipped' or 'failed'. derived_map names
        the derived map (e.g. 'broad_mom0'), None for the checks of
        a whole cube. extra_ext is the filename suffix of the derived
        products ('' if none, issue #16). ms_name names the input
        measurement set of the 'ms' stage
        ({target}_{project}_{array_tag}_{obsnum}), None otherwise.
        """

        result = {
            'stage': stage,
            'target': target,
            'config': config,
            'product': product,
            'res_tag': res_tag,
            'derived_map': derived_map,
            'extra_ext': extra_ext,
            'ms_name': ms_name,
            'check': check,
            'status': status,
            'reason': reason,
            'outfile': outfile,
        }
        self._qa_results.append(result)

        # Name the stage, target, config, product and resolution, so
        # that the messages for different cubes can be told apart

        where = str(stage) + ' ' + str(target) + ' ' + str(config)
        if product is not None:
            where += ' ' + str(product)
        if res_tag is not None:
            where += ' ' + str(res_tag)
        if extra_ext:
            where += ' ' + str(extra_ext)
        if derived_map is not None:
            where += ' ' + str(derived_map)
        if ms_name is not None:
            where += ' ' + str(ms_name)

        if status == 'done':
            if outfile is None:
                logger.info("QA " + str(check) + " (" + where + "): done")
            else:
                logger.info("QA " + str(check) + " (" + where + "): done " + str(outfile))
        else:
            logger.warning("QA " + str(check) + " (" + where + "): " + str(status) + ": " + str(reason))

        return (None)

    def get_results(self):
        """
        Return the list of QA results of the last loop_qa call (or
        of the task_qa_* calls since then), one dict per check with
        stage, target, config, product, res_tag, derived_map (the
        derived map, or None), ms_name (the input measurement set of
        the 'ms' stage, or None), check, status
        ('done', 'skipped' or 'failed'), reason and outfile.
        """
        return (self._qa_results)

    def _report_qa_results(self):
        """
        Print a short summary of the QA results.
        """

        n_done = len([r for r in self._qa_results if r['status'] == 'done'])
        n_skipped = len([r for r in self._qa_results if r['status'] == 'skipped'])
        n_failed = len([r for r in self._qa_results if r['status'] == 'failed'])

        logger.info("")
        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&")
        logger.info("QA summary: " + str(n_done) + " done, " + str(n_skipped) +
                    " skipped, " + str(n_failed) + " failed.")
        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&")
        logger.info("")

        return (None)

    def _run_qa_check(
            self,
            stage=None,
            target=None,
            config=None,
            product=None,
            res_tag=None,
            check=None,
            function=None,
            function_kwargs=None,
            derived_map=None,
            extra_ext='',
            ms_name=None,
    ):
        """
        Run one QA check, catching any exception so that one failing
        check does not stop the loop. The function is called with the
        keyword arguments in function_kwargs and should return the
        name of the main output file, or None if nothing was made
        (recorded as failed). A function that raises
        utilsQA.QACheckSkipped (the check does not apply to this
        input) is recorded as skipped, with the exception message as
        the reason.
        """

        if self._dry_run:
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, check=check, status='skipped', reason='dry run',
                derived_map=derived_map, extra_ext=extra_ext, ms_name=ms_name)
            return (None)

        try:
            if function_kwargs is None:
                function_kwargs = {}
            outfile = function(**function_kwargs)
        except utilsQA.QACheckSkipped as e:
            # The check does not apply to this input (e.g. no single
            # beam in the header). Not an error.
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, check=check, status='skipped', reason=str(e),
                derived_map=derived_map, extra_ext=extra_ext, ms_name=ms_name)
            return (None)
        except Exception as e:
            logger.exception("QA check " + str(check) + " failed.")
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, check=check, status='failed', reason=repr(e),
                derived_map=derived_map, extra_ext=extra_ext, ms_name=ms_name)
            return (None)

        if outfile is None:
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, check=check, status='failed', reason='no output made, see log',
                derived_map=derived_map, extra_ext=extra_ext, ms_name=ms_name)
            return (None)

        self._record_qa_result(
            stage=stage, target=target, config=config, product=product,
            res_tag=res_tag, check=check, status='done', outfile=outfile,
            derived_map=derived_map, extra_ext=extra_ext, ms_name=ms_name)

        return (outfile)

    def _check_associated_files(
            self,
            stage=None,
            target=None,
            config=None,
            product=None,
            associated_files=None,
            required=None,
    ):
        """
        Record whether the required files next to a cube (e.g. the
        imaging residual, mask and pb) exist, as the QA check
        'associated_files': done if all exist, failed if any is
        missing (the reason lists the missing files), since a missing
        file is itself a QA finding (issue #15). required lists the
        keys of associated_files to check (default None: all). The
        summary plot lists all associated files, required or not.
        """

        if self._dry_run:
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                check='associated_files', status='skipped', reason='dry run')
            return (None)

        if required is None:
            required = list(associated_files)

        missing = [key + ' (' + os.path.basename(associated_files[key]) + ')'
                   for key in required
                   if not os.path.isfile(associated_files[key])]

        if len(missing) > 0:
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                check='associated_files', status='failed',
                reason='missing ' + ', '.join(missing))
        else:
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                check='associated_files', status='done')

        return (None)

    def _run_qa_checks(
            self,
            stage=None,
            target=None,
            config=None,
            product=None,
            res_tag=None,
            infile=None,
            outdir=None,
            overwrite=True,
            checks=None,
            derived_map=None,
            check_kwargs=None,
            extra_ext='',
            ms_name=None,
    ):
        """
        Run all QA checks of a pipeline stage (QA_CHECKS[stage]) on
        one input file, in order, each through _run_qa_check. checks
        selects another list of QA_CHECKS (e.g. 'derived_maps', run
        on one derived map, named by derived_map); the functions are
        still called with the stage. check_kwargs (check name -> dict)
        gives extra keyword arguments to some checks (e.g. the
        associated files of the summary), or the error raised while
        choosing them, which fails that check only.
        """

        if checks is None:
            checks = stage

        for check, function in QA_CHECKS[checks]:

            function_kwargs = {
                'infile': infile,
                'outfile_root': outdir + check,
                'stage': stage,
                'overwrite': overwrite,
            }
            if stage == 'derived':
                function_kwargs['res_tag'] = res_tag
            if check_kwargs is not None and check in check_kwargs:
                if isinstance(check_kwargs[check], Exception):
                    function = _raise_input_error(check_kwargs[check], check)
                else:
                    function_kwargs.update(check_kwargs[check])

            self._run_qa_check(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, check=check, function=function,
                function_kwargs=function_kwargs, derived_map=derived_map,
                extra_ext=extra_ext, ms_name=ms_name)

        return (None)

    ##############################
    # QA for each pipeline stage #
    ##############################

    def _task_qa_stage(
            self,
            stage=None,
            target=None,
            config=None,
            product=None,
            input_file=None,
            indir=None,
            res_tag=None,
            extra_ext='',
    ):
        """
        Shared start of each stage's QA task: report, check that the
        main input file exists and return the output directory (or
        None if the QA for this stage should be skipped).
        """

        # Report

        logger.info("")
        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&")
        logger.info("Running " + stage + " QA for:")
        logger.info(str(target) + " , " + str(product) + " , " + str(config))
        if res_tag is not None:
            logger.info("Resolution: " + str(res_tag))
        if extra_ext:
            logger.info("Filename suffix (extra_ext): " + str(extra_ext))
        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&")
        logger.info("")

        # Check input file existence

        if indir is None:
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, extra_ext=extra_ext, check='all', status='skipped', reason='no ' + stage + ' directory for target')
            return (None)

        indir = os.path.abspath(indir) + '/'

        if not os.path.isfile(indir + input_file):
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, extra_ext=extra_ext, check='all', status='skipped', reason='missing input ' + indir + input_file)
            return (None)

        logger.info("Input file: " + indir + input_file)

        # Output directory

        outdir = self._get_qa_outdir(
            target=target, config=config, product=product, stage=stage,
            res_tag=res_tag, extra_ext=extra_ext)
        if outdir is None:
            self._record_qa_result(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, extra_ext=extra_ext, check='all', status='skipped', reason='no qa directory for target')
            return (None)

        logger.info("Output directory: " + outdir)

        if not self._dry_run:
            if not os.path.isdir(outdir):
                os.makedirs(outdir)

        return (outdir)

    def _check_kwargs_or_error(self, get_kwargs, checks, **kwargs):
        """
        get_kwargs(**kwargs), the keyword arguments of some checks,
        but an error while choosing them doesn't stop the other
        checks of the stage: each of the given checks then gets the
        error instead, and _run_qa_checks records it as failed with
        the reason (review of #67).
        """
        try:
            return (get_kwargs(**kwargs))
        except Exception as e:
            logger.exception("Could not choose the inputs of " + ", ".join(checks) + ".")
            return ({check: e for check in checks})

    def _cube_show_check_kwargs(
            self,
            stage=None,
            target=None,
            config=None,
            product=None,
            infile=None,
            fname_dict=None,
            associated_files=None,
    ):
        """
        Keyword arguments of the cube_show checks (CUBE_SHOW_CHECKS) of
        one cube: one shared utilsQACubeShowPlots.CubeShowData, so the
        statistics are computed once per cube, when the first
        cube_show check runs, and freed after the stage.

        The files, as the original (discover_associated_products in
        diagnostics/cube_show_qa.py) but from the keys instead of a
        search: the noise cube is the derived noise cube of the same
        target, config and product at the native resolution; the mask
        is, for the imaging stage, the clean mask next to the cube,
        else the derived strict mask, and for the postprocess stage the
        derived strict mask, else the broad mask; the residual (imaging
        only) and pb are the associated files.
        """

        derived_dir = self._kh.get_derived_dir_for_target(target=target, changeto=False)
        if derived_dir is not None:
            derived_dir = os.path.abspath(derived_dir) + '/'
            noise_file = derived_dir + fname_dict['derived_noise']
            strictmask = derived_dir + fname_dict['derived_strictmask']
            broadmask = derived_dir + fname_dict['derived_broadmask']
        else:
            noise_file = strictmask = broadmask = ''

        if stage == 'imaging':
            residual_file = associated_files.get('residual') or ''
            mask_file = associated_files.get('mask') or ''
            if not os.path.isfile(mask_file):
                mask_file = strictmask
        else:
            residual_file = ''
            mask_file = strictmask
            if not os.path.isfile(mask_file):
                mask_file = broadmask
        pb_file = associated_files.get('pb') or ''

        def _existing(fname):
            return (fname if fname and os.path.isfile(fname) else '')

        cube_show = utilsQACubeShowPlots.CubeShowData(
            cube_file=infile, noise_file=_existing(noise_file),
            mask_file=_existing(mask_file), residual_file=_existing(residual_file),
            pb_file=_existing(pb_file), galaxy=target,
            max_samples=utilsQACubeShow.DEFAULT_MAX_SAMPLES)

        logger.info("cube_show inputs: noise " + (cube_show.noise_file or '(none)')
                    + ", mask " + (cube_show.mask_file or '(none)')
                    + ", residual " + (cube_show.residual_file or '(none)'))

        return ({check: {'cube_show': cube_show} for check in CUBE_SHOW_CHECKS})

    def _cube_report_check_kwargs(
            self,
            stage=None,
            target=None,
            fname_dict=None,
            associated_files=None,
    ):
        """
        Keyword arguments of the spectra and quality_metrics checks
        (issues #60, #61): the files the original finds by a search,
        from the keys instead (issue #15).

        Imaging: the residual, clean mask and pb next to the cube, and
        the derived noise cube of the same target, config and product
        (the original's find_noise_cube looks for
        {cube name}_noise.fits in the derived directories).
        Postprocess: the pb next to the cube, and the imaging cube of
        the same config (the original's parent imaging cube,
        find_parent_imaging_cube); for the spectra the derived strict
        mask, else the broad mask, on the grid of the postprocessed
        cube, as for cube_show (issue #63: the original never finds a
        mask for this stage). Missing files are passed as '' and left
        out, as in the original.
        """

        def _existing(fname):
            return (fname if fname and os.path.isfile(fname) else '')

        if stage == 'imaging':
            noise_file = ''
            derived_dir = self._kh.get_derived_dir_for_target(target=target, changeto=False)
            if derived_dir is not None:
                noise_file = os.path.abspath(derived_dir) + '/' + fname_dict['derived_noise']
            return ({
                'spectra': {'mask_file': _existing(associated_files.get('mask')),
                            'residual_file': _existing(associated_files.get('residual'))},
                'quality_metrics': {
                    'residual_file': _existing(associated_files.get('residual')),
                    'mask_file': _existing(associated_files.get('mask')),
                    'pb_file': _existing(associated_files.get('pb')),
                    'noise_file': _existing(noise_file)},
            })

        imaging_cube = ''
        imaging_dir = self._kh.get_imaging_dir_for_target(target=target, changeto=False)
        if imaging_dir is not None:
            imaging_cube = os.path.abspath(imaging_dir) + '/' + fname_dict['imaging_cube']
        mask_file = ''
        derived_dir = self._kh.get_derived_dir_for_target(target=target, changeto=False)
        if derived_dir is not None:
            derived_dir = os.path.abspath(derived_dir) + '/'
            mask_file = _existing(derived_dir + fname_dict['derived_strictmask']) or \
                _existing(derived_dir + fname_dict['derived_broadmask'])
        return ({
            'spectra': {'mask_file': mask_file},
            'quality_metrics': {'pb_file': _existing(associated_files.get('pb')),
                                'imaging_file': _existing(imaging_cube)},
        })

    def task_qa_ms(
            self,
            target=None,
            project=None,
            array_tag=None,
            obsnum=None,
            overwrite=True,
    ):
        """
        Run the QA on one input measurement set, the ms_key entry of
        a target, project, array tag and obsnum (as the original
        package's looper, which reads the input MS listed in the
        ms_key, not the staged ones). The MS is found with
        KeyHandler.get_file_for_input_ms (in the ms_root directories)
        and the output goes to
        {qa_root}/{dir}/ms/{target}_{project}_{array_tag}_{obsnum}/.

        The checks read the MS with casatools (team decision
        2026-12-15); without CASA they are recorded as skipped. The
        MS is read once, on the first check, and shared by the others
        (utilsQAMS.MSData).
        """

        stage = 'ms'
        ms_name = str(target) + '_' + str(project) + '_' + str(array_tag) + '_' + str(obsnum)

        def _skip(reason):
            self._record_qa_result(
                stage=stage, target=target, config=array_tag, check='all',
                status='skipped', reason=reason, ms_name=ms_name)
            return (None)

        # Report

        logger.info("")
        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&")
        logger.info("Running ms QA for:")
        logger.info(str(target) + " , " + str(project) + " , " + str(array_tag) +
                    " , " + str(obsnum))
        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&")
        logger.info("")

        # Input MS (None if it is in none of the ms_root directories)

        infile = self._kh.get_file_for_input_ms(
            target=target, project=project, array_tag=array_tag, obsnum=obsnum)
        if infile is None or not os.path.isdir(infile):
            return (_skip('missing input MS for ' + ms_name + ' (ms_key entry not found '
                          'in the ms_root directories)'))

        logger.info("Input file: " + infile)

        # A dry run reads nothing, so it neither needs nor imports
        # casatools: each check is recorded as "dry run" below.
        if not self._dry_run and not utilsQAMS._check_casatools():
            return (_skip('casatools not available (the MS checks need CASA)'))

        # Output directory

        qa_dir = self._kh.get_qa_dir_for_target(target=target, changeto=False)
        if qa_dir is None:
            return (_skip('no qa directory for target'))
        outdir = os.path.abspath(qa_dir) + '/' + stage + '/' + ms_name + '/'

        logger.info("Output directory: " + outdir)

        if not self._dry_run:
            if not os.path.isdir(outdir):
                os.makedirs(outdir)

        # Run the QA checks of this stage (QA_CHECKS), sharing the MS

        ms_data = utilsQAMS.MSData(infile)
        check_kwargs = {check: {'ms_data': ms_data} for check, _ in QA_CHECKS[stage]}

        self._run_qa_checks(
            stage=stage, target=target, config=array_tag,
            infile=infile, outdir=outdir, overwrite=overwrite,
            check_kwargs=check_kwargs, ms_name=ms_name)

        return (None)

    def task_qa_imaging(
            self,
            target=None,
            config=None,
            product=None,
            imaging_method='tclean',
            overwrite=True,
    ):
        """
        Run the QA on the imaging products for one target, config and
        product.
        """

        stage = 'imaging'

        # Generate file names

        indir = self._kh.get_imaging_dir_for_target(target=target, changeto=False)

        fname_dict = self._fname_dict(
            target=target, config=config, product=product,
            imaging_method=imaging_method)

        input_file = fname_dict['imaging_cube']

        outdir = self._task_qa_stage(
            stage=stage, target=target, config=config, product=product,
            input_file=input_file, indir=indir)
        if outdir is None:
            return (None)

        # Files expected next to the cube (issue #15), in the order of
        # the original summary. All are listed in the summary; only
        # the residual, mask and pb are required, since the QA plots
        # of the imaging stage will need them (cube_show, #25-#39). A
        # missing one is recorded as a QA finding. sdintimaging writes
        # no weight image for the joint cube (export_imaging_to_fits
        # exports one only if CASA wrote it), so the weight is given
        # as None and listed as N/A instead of missing.

        associated_files = {}
        for tag in ['residual', 'mask', 'pb', 'model', 'psf', 'weight']:
            if tag == 'weight' and imaging_method == 'sdintimaging':
                associated_files[tag] = None
                continue
            associated_files[tag] = os.path.abspath(indir) + '/' + fname_dict['imaging_' + tag]

        self._check_associated_files(
            stage=stage, target=target, config=config, product=product,
            associated_files=associated_files,
            required=['residual', 'mask', 'pb'])

        # Run the QA checks of this stage (QA_CHECKS)

        infile = os.path.abspath(indir) + '/' + input_file
        check_kwargs = self._check_kwargs_or_error(
            self._cube_show_check_kwargs, CUBE_SHOW_CHECKS,
            stage=stage, target=target, config=config, product=product,
            infile=infile, fname_dict=fname_dict,
            associated_files=associated_files)
        check_kwargs['summary'] = {'associated_files': associated_files}
        check_kwargs.update(self._check_kwargs_or_error(
            self._cube_report_check_kwargs, ['spectra', 'quality_metrics'],
            stage=stage, target=target, fname_dict=fname_dict,
            associated_files=associated_files))

        self._run_qa_checks(
            stage=stage, target=target, config=config, product=product,
            infile=infile, outdir=outdir, overwrite=overwrite,
            check_kwargs=check_kwargs)

        return (None)

    def task_qa_postprocess(
            self,
            target=None,
            config=None,
            product=None,
            overwrite=True,
    ):
        """
        Run the QA on the postprocessed products for one target,
        config and product.
        """

        stage = 'postprocess'

        # Generate file names

        indir = self._kh.get_postprocess_dir_for_target(target=target, changeto=False)

        fname_dict = self._fname_dict(target=target, config=config, product=product)

        input_file = fname_dict['postprocess_cube']

        outdir = self._task_qa_stage(
            stage=stage, target=target, config=config, product=product,
            input_file=input_file, indir=indir)
        if outdir is None:
            return (None)

        # Files expected next to the cube (issue #15)

        associated_files = {
            'pb': os.path.abspath(indir) + '/' + fname_dict['postprocess_pb'],
        }

        self._check_associated_files(
            stage=stage, target=target, config=config, product=product,
            associated_files=associated_files)

        # Run the QA checks of this stage (QA_CHECKS)

        infile = os.path.abspath(indir) + '/' + input_file
        check_kwargs = self._check_kwargs_or_error(
            self._cube_show_check_kwargs, CUBE_SHOW_CHECKS,
            stage=stage, target=target, config=config, product=product,
            infile=infile, fname_dict=fname_dict,
            associated_files=associated_files)
        check_kwargs['summary'] = {'associated_files': associated_files}
        check_kwargs.update(self._check_kwargs_or_error(
            self._cube_report_check_kwargs, ['spectra', 'quality_metrics'],
            stage=stage, target=target, fname_dict=fname_dict,
            associated_files=associated_files))

        self._run_qa_checks(
            stage=stage, target=target, config=config, product=product,
            infile=infile, outdir=outdir, overwrite=overwrite,
            check_kwargs=check_kwargs)

        return (None)

    def task_qa_derived(
            self,
            target=None,
            config=None,
            product=None,
            res_tag=None,
            extra_ext='',
            overwrite=True,
    ):
        """
        Run the QA on the derived products for one target, config,
        product and resolution (res_tag, None for the native
        resolution): first the checks of the cube at this
        resolution, then those of each derived map (see
        _task_qa_derived_maps). If the cube is missing, the
        resolution is skipped, maps included.

        extra_ext is the filename suffix given to
        handlerDerived.loop_derive_products (issue #16): the cube and
        moment maps are read with it, the noise cube and masks
        without it, as handlerDerived writes them (see _fname_dict),
        and the QA output directories get it after the res_tag.
        """

        stage = 'derived'

        # Generate file names

        indir = self._kh.get_derived_dir_for_target(target=target, changeto=False)

        fname_dict = self._fname_dict(
            target=target, config=config, product=product, res_tag=res_tag,
            extra_ext=extra_ext)

        input_file = fname_dict['derived_cube']

        outdir = self._task_qa_stage(
            stage=stage, target=target, config=config, product=product,
            input_file=input_file, indir=indir, res_tag=res_tag,
            extra_ext=extra_ext)
        if outdir is None:
            return (None)

        # Run the QA checks of this stage (QA_CHECKS) on the cube

        self._run_qa_checks(
            stage=stage, target=target, config=config, product=product,
            res_tag=res_tag,
            infile=os.path.abspath(indir) + '/' + input_file,
            outdir=outdir, overwrite=overwrite, extra_ext=extra_ext)

        # Then the checks of each derived map at this resolution

        self._task_qa_derived_maps(
            target=target, config=config, product=product,
            res_tag=res_tag, indir=indir, extra_ext=extra_ext, overwrite=overwrite)

        return (None)

    def _get_derived_map_list(
            self,
            config=None,
            product=None,
            res_tag=None,
            target=None,
            extra_ext='',
    ):
        """
        Return the derived maps checked by the QA at one resolution,
        as a list of (map name, file name): first each moment in the
        moment list of the derived key, in that order, with file name
        {momentroot}{ext}.fits as written by handlerDerived (e.g.
        ('broad_mom0', 'ngc1097_12m+7m+tp_co21_1as_broad_mom0.fits')),
        then the noise cube ('noise'), then the signal masks (issue
        #41): the strict mask of this resolution ('strictmask'), and
        at the native resolution only (res_tag None) the masks written
        once per product ('broadmask', 'flatstrictmask',
        'flatbroadmask'). A moment without a file extension in the
        moment key gets file name None, so that the loop can report it
        as failed; a missing file is reported as skipped (e.g. no flat
        masks).

        The flat masks are checked here, under the native resolution,
        because there is one file per product. But handlerDerived
        rebuilds them at every resolution into that file name, so with
        overwrite=True the file holds the mask of the last resolution
        it built, not necessarily the native one (pipeline issue #49).

        The original package selects the maps by file name pattern
        (QAModule.can_handle in modules/derived/qa_module.py: moment
        maps, peak intensity, equivalent width, noise and masks);
        here they come from the keys. The error maps (ext_error) are
        not checked, as in the original. The original never checks
        the pipeline masks (their names don't match its '_mask'
        pattern); they are new here (issue #41).

        With extra_ext (issue #16) the moment maps carry the suffix and
        the noise cube and the strict and flat masks don't, as written
        by handlerDerived; the broad mask does, as the moments read it
        (see _fname_dict).
        """

        fname_dict = self._fname_dict(
            target=target, config=config, product=product, res_tag=res_tag,
            extra_ext=extra_ext)

        map_list = []

        moment_list = self._kh.get_moment_list(config=config, product=product)
        if moment_list is None:
            moment_list = []

        for this_mom in moment_list:
            mom_params = self._kh.get_params_for_moment(this_mom)
            if mom_params is None or 'ext' not in mom_params:
                map_list.append((str(this_mom), None))
                continue
            ext = mom_params['ext']
            map_list.append((ext.lstrip('_'), fname_dict['derived_momentroot'] + ext + '.fits'))

        map_list.append(('noise', fname_dict['derived_noise']))

        # Signal masks (issue #41)

        map_list.append(('strictmask', fname_dict['derived_strictmask']))
        if res_tag is None:
            for tag in ['broadmask', 'flatstrictmask', 'flatbroadmask']:
                map_list.append((tag, fname_dict['derived_' + tag]))

        return (map_list)

    def _task_qa_derived_maps(
            self,
            target=None,
            config=None,
            product=None,
            res_tag=None,
            indir=None,
            extra_ext='',
            overwrite=True,
    ):
        """
        Run the QA checks of the derived maps (QA_CHECKS['derived_maps'])
        on each map of one target, config, product and resolution
        (see _get_derived_map_list), each written to its own output
        directory (see _get_qa_outdir). A missing map is recorded as
        skipped, a moment without a file extension in the moment key
        as failed. The checks of a signal mask get the derived cube of
        this resolution as fov_file, which gives the field of view
        (issue #41); a mask whose cube is missing is skipped.
        """

        stage = 'derived'

        indir = os.path.abspath(indir) + '/'

        map_list = self._get_derived_map_list(
            target=target, config=config, product=product, res_tag=res_tag,
            extra_ext=extra_ext)

        # The masks are made from the cube without extra_ext (see
        # _fname_dict), so that cube gives their field of view

        fname_dict = self._fname_dict(
            target=target, config=config, product=product, res_tag=res_tag,
            extra_ext=extra_ext)
        fov_file = indir + fname_dict['derived_cube_noext']

        if extra_ext:
            logger.info("With extra_ext, the noise cube and the strict and flat masks are "
                        "read without the suffix; the broad mask with it, as the moments "
                        "read it.")

        for this_map, input_file in map_list:

            if input_file is None:
                self._record_qa_result(
                    stage=stage, target=target, config=config, product=product,
                    res_tag=res_tag, check='all', status='failed',
                    reason='no file extension for moment ' + this_map
                    + ' in the moment key',
                    derived_map=this_map, extra_ext=extra_ext)
                continue

            if not os.path.isfile(indir + input_file):
                self._record_qa_result(
                    stage=stage, target=target, config=config, product=product,
                    res_tag=res_tag, check='all', status='skipped',
                    reason='missing input ' + indir + input_file,
                    derived_map=this_map, extra_ext=extra_ext)
                continue

            if this_map.endswith('mask') and not os.path.isfile(fov_file):
                self._record_qa_result(
                    stage=stage, target=target, config=config, product=product,
                    res_tag=res_tag, check='all', status='skipped',
                    reason='missing field-of-view cube ' + fov_file,
                    derived_map=this_map, extra_ext=extra_ext)
                continue

            outdir = self._get_qa_outdir(
                target=target, config=config, product=product, stage=stage,
                res_tag=res_tag, derived_map=this_map, extra_ext=extra_ext)
            if outdir is None:
                self._record_qa_result(
                    stage=stage, target=target, config=config, product=product,
                    res_tag=res_tag, check='all', status='skipped',
                    reason='no qa directory for target', derived_map=this_map,
                    extra_ext=extra_ext)
                continue

            if not self._dry_run:
                if not os.path.isdir(outdir):
                    os.makedirs(outdir)

            check_kwargs = None
            if this_map.endswith('mask'):
                check_kwargs = {check: {'fov_file': fov_file}
                                for check, _ in QA_CHECKS['derived_maps']}

            self._run_qa_checks(
                stage=stage, target=target, config=config, product=product,
                res_tag=res_tag, infile=indir + input_file,
                outdir=outdir, overwrite=overwrite,
                checks='derived_maps', derived_map=this_map,
                check_kwargs=check_kwargs, extra_ext=extra_ext)

        return (None)
