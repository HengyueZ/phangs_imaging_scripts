# PHANGS-CMZs Imaging Quality Assurance — Plan
 
> **This file is the single source of truth for the QA effort.**
> Decisions, owners, open questions and status live here — not in individual chats.
> If a chat (with a colleague or with Claude) produces a decision or change, update this file and commit it.
 
| | |
|---|---|
| **Last updated** | 2026-12-18 |
| **Upstream repo** | [akleroy/phangs_imaging_scripts](https://github.com/akleroy/phangs_imaging_scripts) |
| **Team fork** | [HengyueZ/phangs_imaging_scripts](https://github.com/HengyueZ/phangs_imaging_scripts) |
| **Integration branch** | `CMZ-QA` (development on `QA-build`; fork `master` mirrors upstream). See §3. |
| **Task tracker** | GitHub Project on the fork (Hengyue to set up) |
| **Lead** | Hengyue (QA infrastructure build) |
| **Target** | QA infrastructure ready by Christmas 2026; QA of individual galaxies starts in the New Year |
| **Existing QA code** | See §10 (inventory of Annie's and Daizhong's code) |
| **Task tracker** | _TBD — GitHub Project board on the fork_ |
| **Related documents** | `phangs_alma_qa_design_jakob.md`: first-pass design draft (input only, not decisions; it uses different check IDs and assumes PHANGS-ALMA scope; QA_PLAN.md supersedes it where they conflict) |
---
 
## 1. Purpose
 
Build a QA layer for the PHANGS imaging pipeline that, for every target and product:
 
1. **Detects** problems in the data and products (artefacts, poor convergence, beam/sensitivity issues, flux recovery, mask inconsistencies).
2. **Localises** them to the stage where the fix belongs — pre-imaging, imaging or products — because diagnostics mostly run *after* imaging/product creation, but the remedy depends on where the problem originates.
3. **Summarises** results in a machine-readable form so we can compare across the full sample.
This extends the existing QA scripts by Daizhong and Annie (external collaborators, see §2); it does not replace them.
 
### What a QA finding should lead to
 
| Origin of problem | Example remedy |
|---|---|
| **Pre-imaging** | Re-image TP if bandwidth is insufficient (and more is available); revise field selection |
| **Imaging** | Fix artefacts, adjust clean depth / masks / iteration limits, address non-convergence |
| **Products** | Revise masks (e.g. check PHANGS masks are consistent), adjust clipping in moment maps |
 
### Scope (to be confirmed)
- Development/validation target: NGC1097 (ALMA CMZ data).
- All QA runs on MPCDF.
 
Not yet written down. To be filled in:
- Which PHANGS-CMZs data: targets, lines, array configurations (incl. which 12m arrays are combined), TP yes/no.
- Which stages are in scope. In particular, whether **postprocessing** (PB correction, feathering with TP, round-beam convolution, mosaicking) gets QA. See §5.5.
- Which product versions / resolutions, and whether QA must also run on products that already exist (see A8).
---
 
## 2. People and roles
 
### Project members
 
| Person | Current responsibility |
|---|---|
| Jakob | Claude Project Setup; Field-of-view / pointing coverage plot (scratch version exists) |
| Hengyue | Leads the QA infrastructure build (porting Daizhong's code on `QA-build` → `CMZ-QA`); owns the fork (team access, GitHub Project); liaises with Annie & Daizhong |
| Jonny | _TBD_ |
| Francesco | _TBD_ |
| _TBD_ | Owners for individual checks; assign in §5 |
 
### External contacts (not project members)
 
| Person | Relation to this work |
|---|---|
| Annie | Author of existing QA scripts |
| Daizhong | Author of existing QA scripts |
 
Annie and Daizhong do not have access to the Claude Project or this team's chats; contact goes through Hengyue. Credit their scripts in code headers and in any upstream PR.
 
_Please correct/extend these tables._
 
---
 
## 3. Workflow
 
### Git
 
Branches on the fork:
- `master`: mirrors upstream `akleroy/phangs_imaging_scripts`; no QA commits.
- `QA-build`: development of ported/new QA code. Code changes reach it only through reviewed PRs from `QA-build-<task name>` branches; updates to this file are committed to it directly (rule 7).
- `QA-build-<task name>`: one branch per issue, or per group of related port issues (e.g. `QA-build-beam`, `QA-build-derived`), off `QA-build`.
- `CMZ-QA`: integration branch. Ported code moves here from `QA-build` only once it passes the validation check below. The eventual upstream PR comes from `CMZ-QA`.

Rules:
1. Infrastructure build (Hengyue): port Daizhong's code on `QA-build`; each of Daizhong's existing plots is ported as a separate GitHub issue.
2. Validation of ported code: run Daizhong's original package and the ported version on the same NGC1097 data on MPCDF; outputs must agree within a small tolerance (definition open, see §7) before merging to `CMZ-QA`.
3. Team members may create their own branches on the fork and add their own plots/checks (not limited to Annie's or Daizhong's code), working from their own MPCDF copies. How these branches are merged into `CMZ-QA` is open (see §7).
4. Each person edits code locally, pushes to GitHub, and pulls into their own MPCDF copy.
5. Periodically sync `master` with upstream, then merge `master` into `CMZ-QA` to limit drift.
6. Review requirement for merges into `CMZ-QA`: open (see §7).
7. Per-issue branches and PRs (2026-11-26): code for each issue is committed on a branch `QA-build-<task name>` off `QA-build`, not on `QA-build` itself. It reaches `QA-build` through a pull request reviewed by other team members. The PR must show that the port is faithful: Daizhong's plot and ours side by side, plus the numerical comparison of the saved arrays. PRs go only from `QA-build-<task name>` to `QA-build`; no PRs to the upstream repo or to `CMZ-QA` as part of this workflow. PRs are for code changes only: updates to this file are committed directly to `QA-build` without a PR, and are not copied onto `QA-build-<task name>` branches with an open PR (2026-12-10); a branch that needs them is rebased onto `QA-build`.
   Grouped PRs (2026-12-09, confirmed by the team on 2026-12-14): related ports may share one branch and one PR, e.g. `QA-build-derived` for the derived image, histogram and summary (#20–#22). Each plot still has its own issue (rule 1), and the PR closes all of them and shows every plot side by side with its numerical comparison. This cuts the number of review rounds for the remaining ~20 plots from about 15 to about 5.
8. Modularity (2026-11-26): before writing a new QA utility, check whether code with the same function already exists in the repo, and reuse it. Code that exists only to reproduce Daizhong's plot faithfully but duplicates or closely resembles existing code is flagged in the issue (and PR). Separate cleanup issues will be opened later; at that stage plots may differ from Daizhong's as long as they effectively do the same.
9. Bugs in the original code (2026-11-26): the port stays faithful, but every bug found in Daizhong's code is recorded (§10 and the port issue/PR) and gets its own GitHub issue for the fix.
10. Saved plot data (2026-11-26): the data plotted in each QA plot is saved next to the PNG as an astropy Table (ECSV) instead of `.npz`, for numerical comparison.
11. Approximate statistics (2026-12-15): a port may compute some statistics only approximately (e.g. medians and percentiles from a subsample of large cubes), as long as an exact mode reproduces Daizhong's values for the validation, and the approximation is recorded in the ECSV metadata. This is a design decision, not a bug fix (§9).
### Keeping everyone in sync (Claude Project + GitHub)
 
- Claude chats are **per person** and Claude's memory is **per user** — nothing in your chat is automatically visible to others.
- Shared context = **this file** (+ code) in the Claude Project knowledge base. Re-sync / re-upload after changes.
- At the end of a productive chat, ask Claude: *"Summarise decisions, changes and open questions from this chat as an update to QA_PLAN.md"*, then commit it.
- Tasks live as GitHub issues (one per check), not in chats.
---
 
## 4. Architecture (to be decided — Phase 1)
 
Get familiar with the pipeline structure first: handlers (`phangsPipeline/handler*.py`), `scSCRIPTS` / `casaSCRIPTS` modules, plotting utilities, key files.
 
Open design decisions:
 
| # | Question | Options | Leaning | Decision |
|---|---|---|---|---|
| A1 | Where does QA live? | (a) new `handlerQA` following handler pattern; (b) standalone post-hoc tool; (c) both. Design draft suggests (c) led by (a) | (a) reuses key files and target lists. Proposal (Hengyue, 2026-11-19, not agreed): one `QAHandler(HandlerTemplate)` in `phangsPipeline/handlerQA.py`, run after all other stages, with no hooks in existing handlers. Per-stage loops (`loop_qa_imaging`, `loop_qa_postprocess`, `loop_qa_derived`, later `loop_qa_vis`) plus `loop_qa(do_all=True)`, so it can run right after one stage or all at the end. Targets/products/configs come from `KeyHandler` + `HandlerTemplate.looper()` instead of Daizhong's filename discovery. Plot/stat code in pure-Python `utilsQA*` / `scQA*` modules called by the handler. Compatible with A7(a) and A8 | **Decided (2026-11-23): (a).** QA is a handler (`QAHandler`) in `phangsPipeline`, run in series with the other stages from the pipeline run script: setting `do_qa = True` is all a user needs to produce the plots. No standalone tool for now. Option (b)/(c) may be revisited later |
| A2 | QA results format | (i) one record per *target × product × check*: status, metric values, thresholds used, plot paths. (ii) Design draft: one row per *metric* (long format), raw values stored, pass/warn/fail computed from the thresholds file at a `collect` step, so retuning thresholds needs no QA rerun and X1–X3 read raw metrics directly. Per-target JSON-lines, aggregated to one table (Parquet / ECSV). | — | _open_ |
| A3 | CASA vs pure Python | Split checks needing CASA (visibility-level: per-part PSF, sensitivity) from FITS-only checks | Keep separate | _open_; measurement-set QA reads with `casatools` (decided 2026-12-15, §9): an exception to "no CASA in ported modules"; the MS checks are skipped with a reason when CASA isn't installed (`phangsPipeline.casa_enabled`) |
| A4 | Thresholds | Config/key file, never hard-coded; per-target/per-product overrides? | Config | _open_ |
| A5 | Plots | Standard per-target diagnostic directory + naming convention (draft: `qa/plots/<target>/<product>/<config>/<check_id>.png` + thumbnails); minimal required plot set per check | — | Partly decided (2026-11-23): QA output goes under a new `qa_root` entry in `master_key.txt`, parsed by `KeyHandler` and created by `make_missing_directories` like the other stage roots. Layout below `qa_root` decided (2026-12-02): `{qa_root}/{dir_key target}/{stage}/{t}_{c}_{p}[_{res_tag}]/{plot}.png` + `{plot}.ecsv`, nested rather than flat like the other stage roots. Minimal plot set still open |
| A6 | Integration of Annie/Daizhong scripts (external) | Port into new framework vs wrap as-is; maintenance falls to us either way | — | Port Daizhong's Python code (which already ports Annie's older IDL), validated against his original outputs on NGC1097 (2026-11-18) |
| A7 | Reporting or gating? | (a) QA only reports; (b) a QA fail can block downstream stages (opt-in key-file flag). Determines whether QA hooks are needed inside existing handlers. | — | _open_ |
| A8 | Retroactive QA | Must QA run on already-existing products? If yes, checks must work without in-process records, e.g. I3 must parse logs or degrade gracefully. | — | _open_ |
| A9 | Provenance in results | Fields per record: run ID, timestamp, pipeline git hash, CASA version, QA version, key-file hashes, input file checksums. Optional "provenance-only" sidecar JSON written by existing handlers (clean-loop record, stopping reason, predicted noise, applied parameters), with no QA logic in them. | — | _open_ |
| A10 | Waivers | Curated file (target, product, check, reason, who, date) so accepted issues show as "waived"; who may waive; do waivers expire when inputs change? | — | _open_ |
| A11 | Threshold calibration | Design draft suggests: run metrics on existing products first, set thresholds from sample distributions + visual inspection, instead of adopting numbers a priori | — | _open_ |
 
**Deliverable of Phase 1:** skeleton pushed to `qa` — empty module, results schema, one trivial check running end-to-end, plot output directory.
 
---
 
## 5. QA checks
 
Status key: `exists` · `scratch` · `new` · `undefined` (needs definition before work starts)
 
### 5.1 Pre-imaging
 
| ID | Check | Purpose | Status | Needs CASA | Owner |
|---|---|---|---|---|---|
| P1 | Integrated flux over cube | Detect TP bandwidth problems | exists? Not located in the received code. Candidates: `phangs_cube_compare.pro` / `phangs_tpcube_show.pro` (Annie's older IDL, archived in Daizhong's repo under `idl_code_by_annie_hughes/cube_compare/`; not in `cmz_qa_idl`), Daizhong's `python_code_by_daizhong_liu/phangs_alma_QA_two_cube_image_comparison.py` (to confirm, see §7) | ? | _TBD (porting)_ |
| P2 | Field-of-view coverage map | Map of anchor pointings: pointing centres + primary-beam circles from field-selected data | scratch (Jakob). Daizhong's MS module has a version with a fixed 60″ primary beam (wrong for 7m and for frequencies other than ~230 GHz); Jakob's version to replace it | likely (reads MS) | Jakob |
| P3 | Per-part diagnostics of concatenated data | PSF, noise, … of part 1 vs part 2 passed to joint deconvolution | new | yes | |
| P4 | Sensitivity per array configuration | Sensitivity of each constituent config and of the combination | new | yes / sensitivity calc. | |
 
### 5.2 Imaging
 
| ID | Check | Purpose | Status | Needs CASA | Owner |
|---|---|---|---|---|---|
| I1 | Beam checks | Beam shape/size consistency, esp. when combining multiple 12m arrays — **not in previous QA** | new — **high priority**. Existing code reads one beam per cube (Daizhong: largest-area beam for multibeam cubes), so there are no per-plane checks | no (FITS headers) | |
| I2 | Residual RMS ("Antonio plot") | Residual noise diagnostics | undefined. Both code bases label the per-channel 2D value-density spectrum (+ per-channel percentiles in/out of mask) as the "Antonio" plot; implemented in Daizhong's `diagnostics/cube_show_plots.py`. Interpretation to be confirmed | no | |
| I3 | Convergence / iteration limit | Did clean converge, or hit max loop before convergence? | new. Not in Annie's or Daizhong's code; starting point: upstream `casaImagingRoutines.check_noise_convergence()` (tclean summary) | no (logs) | |
| I4 | Artefact capture | Flag imaging artefacts | undefined. Residual histograms vs. signal-free data exist in both code bases (plots only, no metric) | ? | |
 
### 5.3 Products
 
| ID | Check | Purpose | Status | Needs CASA | Owner |
|---|---|---|---|---|---|
| D1 | Mask consistency | Are PHANGS masks identical where they should be? | undefined | no | |
| D2 | Moment-map clipping | Is clipping in moment creation appropriate? | undefined | no | |
 
### 5.4 Cross-sample comparisons
 
| ID | Check | Purpose | Status | Owner |
|---|---|---|---|---|
| X1 | Beam diversity | Spread of beams across sample | new | |
| X2 | Sensitivity diversity | Spread of sensitivities across sample | new | |
| X3 | Residual skewness | Distribution of residual skewness across sample | new | |
 
Cross-sample checks read only from the QA results (A2), so they come last.
 
### 5.5 Proposed additional checks (from design draft, not agreed)
 
New IDs below avoid collisions with §5.1–5.4. Postprocessing checks use the prefix `PP` (a stage not yet in this plan). Thresholds are draft suggestions only, to be calibrated (A11). σ = robust noise (MAD × 1.4826).
 
| ID | Stage | Check | Detects | Metric / computation | Pass / warn / fail (draft) | Needs CASA | Draft priority |
|---|---|---|---|---|---|---|---|
| P5 | Pre-imaging | Staging sanity | Missing EBs/fields/SPWs; line window off the band; regridding/frame errors | Staged data vs ms_key; SPW coverage of v_sys ± ½ v_width plus line-free margins; channel width/count, frame (LSRK), rest frequency vs config | All match / margin < N chan / missing, truncated or mismatched | yes (MS) | high impact, low effort |
| I5 | Imaging | Residual noise vs prediction | Wrong weights, unflagged RFI/atmospheric lines, edge-channel rolloff | σ in signal-free residual ÷ predicted noise (`apparentsens` or sum of weights), also per channel | 0.9–1.2 / 1.2–1.5 / > 1.5 or < 0.8 | yes (prediction) | high, low. Relation to I2 ("Antonio plot") and P4 to be checked |
| I6 | Imaging | Corrupt-output sanity | Crashed/empty planes, corrupt files | NaN/zero planes; non-finite pixels inside PB-valid area; values > 10× expected peak | none / – / any | no | high, low |
| PP1 | Postprocessing | PB correction | Missing/mismatched pb, wrong cutoff, applied twice or not at all | pb exists and matches grid; pixels below cutoff masked; σ ∝ 1/PB on pbcor cube | consistent / slope off 10–25% / missing or double | no | high, low |
| PP2 | Postprocessing | Feather flux recovery (only if TP in scope) | TP–interferometer flux-scale mismatch, wrong `sdfactor`, TP unit/beam errors, failed feather | Interferometer-only and feathered cubes convolved to TP beam on common grid/mask: integrated-flux ratio and per-channel spectral ratio vs TP | feathered/TP 0.9–1.1 / 0.8–1.2 / outside; int-only/TP > 1.1 → warn | no | draft's most important single check |
| PP3 | Postprocessing | Round-beam convolution | Unreachable target resolution, surviving per-plane beams, kernel errors | Output beam round (\|BMAJ−BMIN\|/BMAJ < 1%) and identical in all channels; target ≥ native BMAJ; σ change consistent with beam-area scaling | pass / noise scaling off > 15% / non-round or target < native | no | high, low (overlaps I1) |
| PP4 | Postprocessing | Headers and units | Silent unit/metadata errors propagating to all products | BUNIT, RESTFRQ, SPECSYS, beam keywords; Jy/beam→K factor vs value from beam and frequency | exact / – / any mismatch | no | high, low |
| PP5 | Postprocessing | Mosaic consistency (multi-part targets) | Flux-scale/alignment mismatch between parts, seams | In overlaps: flux ratio, σ ratio, astrometric offset; identical spectral grids | 0.9–1.1 / 0.8–1.2 / outside | no | medium |
| D3 | Products | Noise-cube validity | Biased noise model, so masks and uncertainties are wrong | σ and MAD of data/noise in signal-free voxels, vs channel and PB radius | 0.9–1.1 / 0.8–1.2 / outside | no | high, low |
 
Lower-priority candidates in the design draft (draft IDs, which differ from this plan's): flag fraction (S3), per-EB relative weights incl. 12m vs 7m (S4, relevant to P3/P4), continuum-subtraction residual (S5), clean-mask completeness (I4), TP spatial/spectral alignment (P3), multi-resolution flux consistency (D5).
 
The draft also proposes a sample-level layer: robust z-scores of every stored metric across the sample, to flag outliers that pass fixed thresholds. This generalises X1–X3.
 
### 5.6 Candidate definitions for new / undefined checks (from design draft, not agreed)
 
These are drafts for the owners to confirm or replace. Thresholds are uncalibrated suggestions (A11).
 
```
ID / name: I1 Beam checks
Stage: Imaging
What failure does it detect? Inconsistent per-channel beams; strongly elongated beams (esp. when combining multiple 12m arrays); target round beam not attainable.
Inputs (files / products): image/residual cube FITS headers (per-plane beam table); PSF cube (for sidelobe); target resolutions from config.
Metric(s) and how computed: fractional variation of BMAJ, BMIN, BPA across channels; axial ratio BMAJ/BMIN; peak PSF sidelobe; native BMAJ vs target round beam.
Pass / warn / fail criteria (+ justification): pass if variation < 5% and axial ratio < 1.5; warn 5–10% or 1.5–2; fail > 10%, > 2, or target < native. Per-plane variation must be removed by round-beam convolution; an elongated or unreachable beam breaks fixed-resolution products.
Output (values, plots): metrics per cube; BMAJ/BMIN/BPA vs channel plot. Values feed X1.
Needs CASA? Runtime estimate: no (headers; PSF via FITS export); seconds.
Owner: _TBD_
```
 
```
ID / name: I3 Convergence / iteration limit
Stage: Imaging
What failure does it detect? Clean stopped on the iteration/cycle cap instead of the threshold or convergence criterion; under-cleaning; divergence. ("Max loop breach" is read here as stopping on the cap; interpretation not confirmed, see §7.)
Inputs (files / products): clean-loop record (stopping reason, model flux per loop) from logs or provenance sidecar (A8, A9); residual cube; clean mask; noise estimate.
Metric(s) and how computed: stopping reason; peak residual inside mask ÷ σ; model-flux growth over loops (monotonic? last-loop fractional change).
Pass / warn / fail criteria (+ justification): pass if stopped on threshold/convergence and residual < 2σ; warn if stopped on cap or residual 2–4σ; fail if residual > 4σ or model flux non-monotonic. Uncleaned flux remains in dirty-beam units, biasing fluxes and morphology.
Output (values, plots): metrics; model-flux vs loop plot.
Needs CASA? Runtime estimate: no; seconds.
Owner: _TBD_
```

Note on I3 (upstream changes, checked 2026-12-14): the clean-loop record is already on disk, so I3 need not parse logs (partly answers A8). `ImagingHandler` writes `{imagename}_multiscale_record.txt` and `{imagename}_singlescale_record.txt` (`casaImagingRoutines.clean_loop`, `record_file`), one line per loop: loop number, deconvolver, niter, cycleniter, threshold, residual noise, model flux, fractional flux change, noise z-score. Upstream since QA-build branched: chunked imaging now gathers its per-chunk records into one `{image_root}_{stage}_record.txt` per stage (#445); `max_loops` (default 20) and the saturation values `niter_saturation_perchan` and `cycleniter_saturation_value` (default 1000) are exposed in `loop_imaging` (#428, #444), so the cap to compare with depends on the run; and two convergence bugs are fixed (#439): the fractional-flux test passed on negative model flux, and the noise-z test never found the pb image for sdintimaging. So sdintimaging runs made before #439 with a noise-z threshold (possibly including NGC 1097) could only stop on the flux criterion or the loop cap; I3 should report which criterion stopped clean, and results for such runs need that context. The record does not state the stopping reason or the cap used, so these have to be inferred (last loop number vs `max_loops`, last fractional change and z-score vs the thresholds), unless the pipeline writes them (A9).
 
```
ID / name: I4 Artefact capture
Stage: Imaging
What failure does it detect? Sidelobe / deconvolution artefacts; large-scale negative bowls (missing short spacings, poor deconvolution of extended emission); striping.
Inputs (files / products): residual (and image) cube; clean/signal mask.
Metric(s) and how computed: fraction of signal-free voxels below −3σ and −4σ vs Gaussian expectation (accounting for beam-correlated voxels); repeat after smoothing to ~3× beam; FFT of residual planes for striping; residual skewness stored as raw metric (feeds X3).
Pass / warn / fail criteria (+ justification): negative-tail excess ≤ 2× Gaussian / 2–5× / > 5×; significant FFT spike → warn. Pure noise should follow Gaussian tails; excess negatives indicate artefacts.
Output (values, plots): metrics; residual histogram vs Gaussian; smoothed-residual map.
Needs CASA? Runtime estimate: no; minutes per cube (smoothing).
Owner: _TBD_
```
 
```
ID / name: D1 Mask consistency
Stage: Products
What failure does it detect? (a) Masks expected to be identical that differ; (b) masks picking up noise (false positives).
Inputs (files / products): cubes, noise cubes, strict/broad masks; mask settings.
Metric(s) and how computed: (a) if identity is expected: voxel-wise comparison of the masks in question (which products/versions is still open, see §7); (b) run strict/broad masking on the inverted cube (−data); flux of detections ÷ flux in the positive mask.
Pass / warn / fail criteria (+ justification): (a) identical / – / any difference; (b) < 2% / 2–5% / > 5%. Inverted-cube detections estimate the false-positive rate directly.
Output (values, plots): metrics; mask-difference and false-positive maps.
Needs CASA? Runtime estimate: no; minutes per cube.
Owner: _TBD_
```
 
```
ID / name: D2 Moment-map clipping
Stage: Products
What failure does it detect? Clipping/masking removing real flux; emission truncated at the velocity-window edges (biasing mom0/mom1/mom2); moment or uncertainty-map bugs.
Inputs (files / products): cube, masks, noise cube, mom0/emom0/mom1, v_sys and window from keys.
Metric(s) and how computed: mom0 map sum vs masked-cube sum; broad-mask mom0 flux ÷ total cube flux; masked flux in first/last N channels of the window; fraction of finite emom0; mom1 range vs v_sys ± v_width.
Pass / warn / fail criteria (+ justification): internal agreement < 2% and broad/total > 0.8 → pass; edge flux < 1% of total → warn; ≥ 1% or internal mismatch → fail.
Output (values, plots): metrics; edge-channel spectrum; mom0 vs masked-sum comparison.
Needs CASA? Runtime estimate: no; seconds–minutes.
Owner: _TBD_
```
 
### Template for defining a check (fill in before implementing)
 
```
ID / name:
Stage:
What failure does it detect?
Inputs (files / products):
Metric(s) and how computed:
Pass / warn / fail criteria (+ justification):
Output (values, plots):
Needs CASA? Runtime estimate:
Owner:
```
 
---
 
## 6. Phased plan
 
| Phase | Goal | Key tasks | Exit criterion |
|---|---|---|---|
| **0 — Inventory** | Know what exists | Fork + branches; obtain Annie/Daizhong code; inventory (§10) | Done 2026-11-18, except definitions of `undefined` checks |
| **1 — Baseline run** | Reference outputs | Run Daizhong's package on NGC1097 (ALMA CMZ data) on MPCDF; record environment (package versions) | Reference outputs stored on MPCDF |
| **2 — Port existing** | Prove the framework | Port each of Daizhong's plots as a separate issue on `QA-build`; validate against Phase 1 outputs (§3); merge to `CMZ-QA` | All of Daizhong's plots ported and validated; infrastructure ready by Christmas 2026. Status 2026-12-18 (end of day): every plot and data product is ported, validated on NGC 1097 and merged into `QA-build`, the MS plots included (PR #70); the fix PRs of the kept bugs are merged (PRs #71, #76, #77) except PR #75 (#37, awaiting Jonny's review); #8 (per-channel beams) has no PR yet (§8) |
| **3 — Quick wins** | High impact, low effort | I1 (beams), I3 (convergence) | Run on a test subset of targets |
| **4 — Residuals & products** | | I2, I4, D1, D2 | |
| **5 — CASA-level** | Hardest checks | P3, P4 | |
| **6 — Sample view** | | X1–X3; summary report / dashboard | QA run on full sample |
 
Proposed (design draft, not agreed):
- Phase 1: use I1 (beam checks, FITS headers only) as the "one check end-to-end" instead of a dummy check.
- Phase 3: add cheap FITS-only checks I6, PP4, D3 alongside I1 and I3, if adopted from §5.5.
- Resolve A2, A7 and A8 before Phase 1 code, since they shape the results schema and whether existing handlers need hooks.
- Use the Phase 3 test-subset run to calibrate thresholds empirically (A11).
---
 
## 7. Open questions
 
- [ ] What exactly is the **"Antonio plot"**? Candidate: per-channel 2D value-density spectrum (label used in both Annie's and Daizhong's code); to confirm with Annie
- [ ] "Max loop breach before convergence" — which parameter/log does this refer to?
- [ ] Mask consistency (D1): identical *across which products / versions*?
- [ ] Artefact capture (I4): which artefacts, detected how?
- [ ] Which CASA version(s) must QA support?
- [x] ~~Test subset of targets for development?~~ NGC1097 (2026-11-18)
- [ ] Where are QA outputs stored for the full sample, and who can access them? (QA runs on MPCDF; storage location and access still open)
- [ ] Upstream plan: PR will come from `CMZ-QA`; when do we talk to the pipeline maintainers?
- [x] ~~Are Annie & Daizhong happy for their scripts to be ported/modified in our fork?~~ Yes, incl. sharing with the team
- [ ] How do Annie & Daizhong prefer to be credited (code headers, upstream PR, publications)? (Hengyue to ask)
- [ ] Is `phangs_alma_qa_pipeline` Daizhong's current version, and will he keep developing it? (Hengyue to ask)
- [ ] Technical questions for Annie & Daizhong: final list still to be agreed (candidates: which code P1 refers to; "Antonio plot"; what `cmz_qa_idl` adds; whether self-generated noise/mask in `run_cmz_qa.pro` is intentional)
- [ ] Validation tolerance for ported code (§3). Proposal (not agreed): numeric outputs (JSON, FITS) same keys/shapes/NaN positions and `numpy.allclose(rtol=1e-6)`; plots compared via the plotted arrays saved alongside, not PNG pixels; PDF/HTML reports excluded; both versions run in the same recorded MPCDF environment
- [ ] Review requirement for merges `QA-build` → `CMZ-QA`: named reviewer per PR, or none for now?
- [ ] NGC 1097 postprocess cube rewritten after part of the validation (found 2026-12-12 while validating #11): `postprocess/ngc1097/ngc1097_12mext+12m+7m+tp_xproj_co21_pbcorr_trimmed_k.fits` was rewritten on 2026-12-02 13:08 UTC (owner `jonhe`; same file size, so same shape). Postprocess reference outputs made before then no longer match the file: Daizhong's baseline run (2026-11-23) and the port validations of cube_statistics (#5, 2026-11-24), beam_info (#6) and channel_maps (#10, both 2026-12-01; dates from the local copies). Those validations stay valid, since Daizhong's code and the port ran on the same file at the time, but later comparisons against these tables can't expect exact equality (#11: channel 0 colour range differs by 0.3 %). Open: what changed in the rerun (ask Jonathan), and whether the postprocess baseline should be rerun so that later fix PRs compare against the current file. The imaging cube was not rewritten (#11: channel 0 still matches the #10 table)
- [x] cube_show memory (#25): decided 2026-12-15, channel-by-channel reading, with medians and percentiles of large cubes from a subsample (§9). Benchmark results on #25
- [x] Reader for the measurement-set plots: decided 2026-12-15, `casatools` (no python-casacore), and the MS plots run by default (§9)
- [ ] Reports (deferred to after Christmas, Hengyue 2026-12-15): whether to port Daizhong's reports, which only arrange figures already in issues: the interactive channel viewer (HTML; shows the #59 images and #60 spectra), the cube_show PDF and HTML reports, and the survey-wide portal page. Alternative: keep the PNG + ECSV outputs and build one report later from our own results (A2)
- [x] ~~Location of QA code within the package (A1)~~ `QAHandler` in `phangsPipeline`, enabled by `do_qa = True` in the run script (2026-11-23)
- [ ] Data scope for PHANGS-CMZs: targets, lines, configurations, TP or not (see §1 Scope)
- [ ] Is postprocessing (PB correction, feathering, round-beam convolution, mosaicking) in scope for QA? (§5.5)
- [ ] Which of the proposed checks in §5.5 to adopt, and with which owners?
- [ ] Interpretation of "max loop breach" for I3: does it mean clean stopping on the iteration/cycle cap? (candidate definition in §5.6)
- [ ] Noise reference for I5: `apparentsens`, sum of weights, or Tsys-based radiometer estimate?
- [ ] Feather QA method for PP2 (if in scope): comparison region/mask, image-plane vs uv-overlap comparison, TP calibration uncertainty, which product is the flux reference
- [ ] Minimal required plot set per check (A5)
- [ ] How do members' own branches (new plots/checks) get merged into `CMZ-QA`: same review rule as the port? Only after the infrastructure is in place?
- [ ] Reporting layer: reuse Daizhong's HTML report/portal, Annie's `cmz_qa_site` (GitHub Pages), or both?
- [x] ~~Layout below `qa_root` (A5; raised in Francesco's infrastructure review, #17): nested `{stage}/{t}_{c}_{p}/{plot}.png` or flat `{t}_{c}_{p}_{stage}_{plot}.png`?~~ Keep the nested layout (team, 2026-12-02; see §9)
- [ ] Provenance in the QA tables (A9; same review): record the pipeline `__version__` (as `sc*` routines do in FITS history) and the input file in each ECSV's `table.meta`? The input file is already there; the version would be a cheap first step towards A9
- [ ] `imaging_method_override` (same review): `ImagingHandler` can switch the imaging method per target, config or product, but QA (like `loop_postprocess`) takes one global `imaging_method`, so overridden setups show up as "missing input". Accept, or make QA read the override?
- [ ] Missing `qa_root` (same review): users without `qa_root` see two warnings on every pipeline run (as for `vfield_root`). Keep as warnings, or lower to `logger.info` since QA is opt-in?
 
## 8. Next actions
 
> Interim list until the GitHub Project board exists. Once it does, replace this table with a link to the board.
 
| Task | Owner | Status | Issue / PR |
|---|---|---|---|
| Obtain Annie's and Daizhong's QA code | Hengyue | done (see §10) | — |
| Create fork and branches (`CMZ-QA`, `QA-build`) | Hengyue | done | — |
| Give team access to the fork; set up GitHub Project | Hengyue | open | — |
| Set up code copy on MPCDF | Hengyue | done | — |
| Run Daizhong's package on NGC1097 on MPCDF; record environment | Hengyue | done (baseline 2026-11-23) | — |
| Open one issue per Daizhong plot to be ported | Hengyue | done | port issues #5–#61 |
| Ports merged into `QA-build`: cube statistics, beam info, channel maps, summary, derived maps, cube_show core and histograms, cube_show plots, per-channel panels and step plots, per-cube report products | Hengyue | done (last: #68 and #69, 2026-12-18) | PRs #12, #13, #18, #24, #67, #68, #69 (cube statistics: on `QA-build` before the PR rule) |
| Port of the MS plots (casatools) | Hengyue | done (merged 2026-12-18, after Jakob's review) | #53–#57, PR #70 |
| Fix PRs of the bugs kept in the ports, validated on NGC 1097 | Hengyue | merged 2026-12-18 (Jakob's reviews), except PR #75: rebased onto `QA-build`, awaiting Jonny's review | #58 → PR #71, #38/#39 → PR #76, #62–#64 → PR #77; #37 → PR #75 (open) |
| beam_info: per-channel beams (`BEAMS` table) and imaging vs postprocess beam comparison (§10) | _TBD_ | open, no PR yet | #8 |
| Option to choose the mask of the postprocess spectra (strict or broad) | _TBD_ | open | #78 |
| cube_show imaging-stage run time (timing on MPCDF, then PR) | Hengyue | open | #66 |
| Follow-ups from the reviews of #68 and #69: weak existence check of PNG sets, shared passes over the cubes, one existence-check helper | _TBD_ | open | #72, #73, #74 |
| Agree validation tolerance and review rule (§7) | _TBD_ | open | — |
| Ask Annie & Daizhong: preferred form of credit; whether Daizhong's package is his current version | Hengyue | open | — |
| Clean up FoV coverage plot (P2) for porting | Jakob | open | — |
| Fill in data scope (§1) | All | open | — |
| Fill in definitions for `undefined` checks and assign owners (§5) | All | open | — |
| Architecture discussion: A1, A2, A6, A7, A8, with §10 as input; record outcomes in §4 | All | open | — |
 
---
 
## 9. Decision log
 
| Date | Decision | Who |
|---|---|---|
| 2026-12-18 | PRs #70, #71, #76 and #77 merged after addressing Jakob's reviews ("changes requested"), with his permission ("feel free to accept and merge") before he was back at a computer; the rebases onto `QA-build` done for the merges are noted on each PR. From his #70 review: the MS stage is skipped when no interferometric config is selected (an empty list must not reach `loop_over_input_ms`, where `None` means no filter), any error on importing casatools skips the MS checks instead of stopping the run, and `do_ms` is the last stage flag of `loop_qa` | Hengyue, Jakob |
| 2026-12-18 | Postprocess spectra: the mask is the derived strict mask, else the broad mask (PR #77); a `loop_qa` option to choose between them is to be added (#78; open question: also for the cube_show checks of the postprocess stage?) | Hengyue |
| 2026-12-18 | Checks that write a set of PNGs in `{outfile_root}/` plus one ECSV (cube_show channel maps, per-channel panels) count their output as existing if the ECSV can be read and every PNG it lists exists (`utilsQA.check_existing_qa_png_set`); with `overwrite=False` an incomplete set is remade whole, so the ECSV never mixes old and new rows. A check whose inputs can't be chosen still reports existing output as "skipped / output exists" before failing (reviews of #68 and #69, Jakob) | Hengyue, Jakob |
| 2026-12-17 | Christmas goal extended: besides porting every plot and data product, every fix issue of the kept bugs (#37, #38, #39, #58, #62–#64) gets an open, validated PR before Christmas; review and merge may follow after. Fix PRs may be stacked on unmerged port PRs and are rebased onto `QA-build` once those are merged | Hengyue |
| 2026-12-15 | Measurement-set plots (uv coverage, field coverage, spw coverage, baseline distribution) are read with `casatools` (already in the pipeline's optional `casa` extra; no python-casacore) and run by default in the QA. Without CASA they are skipped with a reason | ALMA data reduction meeting (presented by Hengyue) |
| 2026-12-15 | cube_show (#25) reads the cubes one channel at a time, to keep memory low (benchmark on #25: 1.3 instead of 145 GiB peak for the NGC 1097 imaging cube, at about 3 times the run time) | ALMA data reduction meeting (presented by Hengyue) |
| 2026-12-15 | cube_show statistics don't need to be exact for QA. Proposal adopted (Hengyue, Claude): only the whole-cube medians and robust rms come from a subsample; everything else (min, max, mean, sum, counts, per-channel statistics, histograms, `avn1`, `rms0`) stays exact. Finite values are collected per channel; above a cap (default 2×10⁷ values per quantity) they are decimated deterministically (drop every second value, double the stride), so small cubes stay exact and reruns give the same numbers. `max_samples=None` gives the exact values used for the validation against Daizhong. Sample size and stride are saved in the ECSV metadata (§3 rule 11) | ALMA data reduction meeting (presented by Hengyue) |
| 2026-12-14 | Grouped PRs for related plots (2026-12-09 rule, §3 rule 7) confirmed | Team meeting (presented by Hengyue) |
| 2026-12-14 | cube_show (#25): the handler computes the inputs and statistics (`cstr`) once per cube and passes them to every cube_show check (option (a) in #25); no read-back of a saved table, no single all-in-one check | Team meeting (presented by Hengyue) |
| 2026-12-14 | cube_show memory (#25): reading the cubes one channel at a time is acceptable in principle, but the choice waits for a benchmark of the memory saved against the extra run time (§7) | Team meeting (presented by Hengyue) |
| 2026-12-14 | Measurement-set plots (Daizhong's uv coverage, field coverage, spw coverage and baseline distribution) are in scope, at least as optional outputs. python-casacore would be acceptable only if the pipeline already depended on it; it does not (§7), so the reader is still open | Team meeting (presented by Hengyue) |
| 2026-12-14 | CHANGELOG: fixes to the QA plots (bugs of Daizhong's package kept in the ports) get no "Fixed" entry, since the plots themselves are new in the unreleased version and the bugs never reached a release (Keep a Changelog; review of PR #42). Removed from #42, #43 and #44. When the upstream PR is prepared, add "(with fixes to bugs of the original package)" to the QA "Added" entries | Hengyue |
| 2026-12-10 | Updates to this file are no longer copied onto `QA-build-<task name>` branches with an open PR, only committed to `QA-build` (§3 rule 7), because planning commits don't belong in a code review (raised in the review of PR #24) | Hengyue |
| 2026-12-09 | cube_show output conventions (#25): a check that writes many PNGs (per-channel channel maps and panels, #33–#35) saves **one ECSV table per set**, one row per PNG with a column naming it, and is recorded as one result, instead of one table per PNG (up to ~1200 for an imaging cube). Histograms save **only the non-empty bins**, with the bin count and range in the metadata (#26–#29), because the faithful bin count gives ~7 million bins for the NGC 1097 imaging cube (bug, #37) | Hengyue |
| 2026-12-09 | Remaining ports are reviewed in grouped PRs, one per group of related plots (derived maps; cube_show core and histograms; other cube_show plots; per-cube report images, spectra and quality metrics; measurement-set plots, pending scope), instead of one PR per plot; one issue per plot is kept (§3 rule 7). Confirmed by the team on 2026-12-14 | Hengyue |
| 2026-12-09 | QA plots are remade by default (`overwrite=True` in `QAHandler.loop_qa`, the plot functions and `utilsQA.check_existing_qa_output`), because QA is usually re-run after the products change; `overwrite=False` keeps existing plots and records them as skipped ("output exists"). Documented in the handler docs; from Francesco's review of #19 (finding 1) | Hengyue |
| 2026-12-08 | The per-cube QA plot module `utilsQAModulePlots` is renamed `utilsQACubePlots` ("module" referred to the layout of Daizhong's package); done in the infrastructure-review PR (#17, F7), which also covers the other review items | Hengyue |
| 2026-12-02 | A5 (partial): QA output layout below `qa_root` is nested, `{qa_root}/{target}/{stage}/{t}_{c}_{p}[_{res_tag}]/{plot}.png` + `{plot}.ecsv` (target directory from `dir_key`), not flat like the other stage roots; raised in Francesco's review (#17) | Team (presented by Hengyue) |
| 2026-11-26 | Each issue is developed on a branch `QA-build-<task name>` off `QA-build` and merged via a PR into `QA-build` after review by team members; the PR shows Daizhong's and our plot side by side (§3 rule 7) | Team meeting |
| 2026-11-26 | Every bug found in Daizhong's code while porting is recorded and gets its own fix issue; the port itself stays faithful (§3 rule 9) | Team meeting |
| 2026-11-26 | Plot data saved as astropy Tables (ECSV) instead of `.npz` (§3 rule 10) | Team meeting |
| 2026-11-26 | Modularity: reuse existing repo code for QA utilities; flag port-only duplicates in issues for later cleanup issues, where plots may then differ from Daizhong's (§3 rule 8) | Team meeting |
| 2026-11-23 | A1: QA is a handler (`QAHandler`) in `phangsPipeline`, run in series with the other pipeline stages; `do_qa = True` in the run script produces the plots. No standalone tool for now | Team |
| 2026-11-23 | A5 (partial): QA output root is a new `qa_root` key in `master_key.txt`, handled by `KeyHandler` like the other stage roots | Hengyue |
| 2026-11-18 | Work in Hengyue's fork; `CMZ-QA` is the integration branch (supersedes `qa` from 2026-11-05); development on `QA-build`; fork `master` mirrors upstream; upstream PR from `CMZ-QA` | Team meeting |
| 2026-11-18 | Hengyue leads the infrastructure build; goal: QA infrastructure by Christmas 2026, galaxy QA from the New Year | Team meeting |
| 2026-11-18 | Port Daizhong's code; validate on NGC1097 (ALMA CMZ data): ported output must agree with Daizhong's within a small tolerance before merging to `CMZ-QA` | Team meeting |
| 2026-11-18 | One GitHub issue per ported Daizhong plot; plots not in Daizhong's code are not part of the infrastructure port. Members may develop their own plots/checks on their own branches | Team meeting |
| 2026-11-18 | All QA runs on MPCDF; each member works from their own MPCDF copy (edit → push to GitHub → pull on MPCDF) | Team meeting |
| 2026-11-12 | Annie & Daizhong agree that their QA code may be shared with the team and ported/modified in our fork; form of credit still open (reported by Hengyue) | Annie, Daizhong |
| 2026-11-05 | Work in team fork; `qa` integration branch; feature branches off `qa` | Team meeting |
| 2026-11-05 | This file is the shared source of truth for the QA effort | Team meeting |

## 10. Inventory of existing QA code (2026-11-16)

Status as received; not yet tested on PHANGS-CMZs products.

**Daizhong: `phangs-alma-data-quality-assessment-scripts`** (private; package `phangs_alma_qa_pipeline`, v0.1.0)
- Pure Python (astropy, spectral-cube, radio-beam; optional python-casacore for MS QA; the port reads with `casatools` instead, decided 2026-12-15, see §9). No CASA. Standalone tool reading the PHANGS master key; no pipeline handler hooks.
- Modules: MS (metadata, uv coverage, field/SPW coverage), imaging, postprocess (incl. postprocess/imaging flux ratio, PB stats), derived (moment maps).
- `diagnostics/`: line-by-line port of Annie's older `phangs_cube_show.pro` (robust_sigma, per-channel stats in/out of mask, rms0, histograms, "Antonio" density spectra, channel maps) plus Daizhong's legacy per-channel 5-panel figures.
- Outputs per cube: JSON stats, pdflatex PDF (IDL layout), unified HTML report; survey-wide portal `index.html`. Production run on 90 cubes reported in its TODO.
- No pass/warn/fail or thresholds; raw metrics and plots only.
- Suspected issues: beam-area unit conversion in `imaging_utils.extract_cube_info` (BMAJ in degrees treated as radians; checked 2026-11-30: the result `beam_area_sq_arcsec` is never used anywhere in the package, so it changes no output and is not ported; no fix issue); fixed 60″ PB in MS coverage plot (#55); hard-coded test paths; vendored `analysisUtils.py` (upstream is removing this dependency, PR #402).
- MS code bugs (found 2026-12-15 while writing the MS issues #53–#57, fix issue #58; run on NGC 1097 on 2026-12-17, PR #70): (1) `get_uv_coverage` treats python-casacore's UVW `(nrow, 3)` as `(3, nrow)`, so the uv plot shows the first row's three values only; (2) `getcol(col, i)` reads rows i to the end, so each spectral window's frequency range covers the later windows too, or is missing if their channel counts differ; (3) unseeded uv subsample; (4) baseline lengths from every pair of antennas in the ANTENNA table, not from the data; (5) uv axes labelled kλ but in km; (6) field circles of a fixed 60″ radius, RA without cos(Dec) and not inverted; (7) spw label `%d` on a possible 'N/A'; (8) found 2026-12-17 while porting (#56): the spw bars are patches added with `add_patch`, and nothing rescales the axes, so the x axis stays at 0–1 GHz and the spw coverage plot is always empty (confirmed by running the original on a fake MS: its PNG is pixel-identical to the port's). On NGC 1097 (12mext obs 1 and 7m obs 1, PR #70): the first UVW row is an autocorrelation, so the uv plot is one point at (0, 0) and all uv statistics are 0 (1); every science spw has `channel_width_hz` 0 and `freq_range_ghz` [0, 0], because the read fails on the differing channel counts and a bare `except: pass` hides it (2); the calibrators are among the fields, so the field plot spans ~20° and the 60″ circles are invisible (6); with 70 and 144 spws the spw legend is taller than the empty plot (8). The port reads with casatools (§9, 2026-12-15) and transposes the columns to the casacore order, so the code and its bugs stay as in the original. The port reads the input MS of the ms_key, as the original's looper; whether to also check the staged MS is left to #58. Fix PR #71 (validated on NGC 1097, 2026-12-17; merged 2026-12-18 after PR #70).
- Per-channel images, spectra and quality metrics (found 2026-12-15 while writing #59–#61; fix issues #62–#64): `generate_channel_images` and `extract_spectra` label the sign-flipped offset from the reference channel as the velocity (the #11 bug, with CRPIX3), and the channel images label K cubes as Jy/beam; the postprocess spectra and the postprocess-vs-imaging comparison need the imaging files to have the postprocessed cube's shape, so they never run for trimmed or regridded cubes (NGC 1097: no masked spectra, no `comparison` in the reference JSON); `rms_residual` and `peak_snr` are never computed (they read a `data` key that `compute_statistics` doesn't return; absent from the NGC 1097 imaging reference JSON); `flux_pb_corrected` multiplies the PB-corrected cube by the pb, undoing the correction; masked fractions divide by all pixels, padding included; empty channels give 0 in the spectra. Found while porting (2026-12-16): the postprocess masked spectra are never made at all, since `extract_spectra` looks for the parent cube's mask with the postprocess `find_associated_files`, which only returns a pb (added to #63); the postprocess `comparison` is never saved either (`run_qa` keeps only `statistics`), so it is not ported. Fix PR #77 (validated on NGC 1097, 2026-12-18; merged 2026-12-18). With #77 the postprocess spectra use the derived strict mask (else the broad mask); a choice between the two is #78.
- Per-channel beams not supported (found 2026-11-23, NGC 1097 imaging baseline): `extract_cube_info` reads only the `BMAJ`/`BMIN`/`BPA` header keywords. CASA imaging cubes with per-channel beams store them in a `BEAMS` table extension with no `BMAJ` keyword (confirmed for `ngc1097_12mext+12m+7m_xproj_co21_joint_cube.fits`: HDUs `PRIMARY`, `BEAMS`), so the beam is set to 0 and `plot_beam_info` is skipped ("No valid beam information"). Affects imaging-stage cubes; postprocessed cubes have a common beam. A faithful port has the same limitation, so `beam_info` can only be validated on postprocessed cubes. Fix: GitHub issue #8, which also adds the imaging vs postprocess beam comparison that the package lacks (its HTML report has a "Comparison with Imaging" beam row, but nothing fills it). Fix part (per-channel beams) on branch `QA-build-beam-perchannel` (2026-12-18): the largest-area valid channel beam, read with radio_beam; checked on the NGC 1097 imaging cube (236 channel beams, all valid; 0.310″ × 0.227″, PA 83.87°; BMAJ/BMIN identical to a plain read and to the original's cube_show reader); the comparison part of #8 (imaging vs postprocess, derived achieved vs requested) is left for later.
- BPA unit of per-channel beams (found 2026-12-18 while validating #8; fix issue #79): CASA 6.7.5 (sdintimaging) writes the BPA column of the `BEAMS` table in degrees (NGC 1097: 83.80–83.89) but labels it `TUNIT3 = 'rad'`. `diagnostics/cube_show_stats.get_beam_from_header` converts with the label, so the PA is ~4805°; it shows in the original's cube_show reports only (stats summary text, PDF input-cube table, JSON `beam_as`, which also multiplies the PA by 3600 along with BMAJ and BMIN). The port's copy (`utilsQACubeShow.get_beam_from_header`) has the same bug but no output uses the PA (the K → Jy/beam conversion depends on the beam area only); radio_beam ignores the BPA unit and takes degrees, so the port's beam_info is right. Its `np.argmax(BMAJ*BMIN)` can also pick a NaN channel beam (none in NGC 1097).
- Other `plot_beam_info` bugs (found 2026-11-30 while drafting the port, #6), kept in the port: fixed 0–1 axes, so beams > ~1″ overflow the panel, and a literal `\n` in the imaging text box (fix: #7); suspected mirrored PA sign, `angle=-BPA` vs radio_beam's `+BPA` convention (to confirm: #9). Confirmed 2026-12-12 (#9): for a 0.4″ × 0.2″ beam at PA 30° Daizhong's ellipse leans towards west, while `radio_beam.Beam.ellipse_to_plot` on an RA/Dec image (east to the left) leans towards east; fixed together with #7 in PR #44 (merged 2026-12-14). The pipeline's own `utilsTestImagingPlots` has the same kind of bug, worse in two of three places (traced 2026-12-14, #45): with `width=bmin, height=bmaj` on axes with east to the left, the correct rotation is `angle=+BPA`. The PSF-panel ellipses (L716, L733) use `angle=-BPA+90`, so a PA 0 beam is drawn east–west (right only at PA 45° and 225°); the image-panel ellipse (L971) uses `angle=-BPA`, mirrored (right only at PA 0° and 90°). Not QA code, so not changed in PR #44; fix in #45.
- `plot_channel_maps` bugs (found 2026-12-01 while drafting the port, #10), kept in the port, fixed in #11: the imaging panel titles show `(CRVAL3 − value)/1e3`, i.e. the velocity offset from channel 0 with the sign flipped (NGC 1097: 0.0, 35.6, … km/s vs 1569.2, 1533.6, … km/s in the postprocess plot), and both stages ignore CRPIX3 and CTYPE3/CUNIT3; channel selection `step = nchan // n_channels` keeping the first `n_channels` never shows the last channels (NGC 1097: channels 211–235 missing; `nchan = 31` shows only channels 0–15).
- `plot_{imaging,postprocess}_summary` bugs (found 2026-12-02 while drafting the port, #14), kept in the port, fixed in #15: the postprocess summary reads the minor axis from a key that does not exist (`beam_minor_arcsec` instead of `beam_min_arcsec`), so it always shows 0 (NGC 1097: `0.320" x 0.000"`); the postprocess `find_associated_files` never finds the pb file (its patterns give `..._pbcorr_trimmed_k_pb.fits` and `..._co21ed_k_pb.fits`, while handlerPostprocess writes `..._trimmed_pb.fits`); the associated-files box lists only files that were found, so missing files never appear. Also: `extract_cube_info` reads the whole data cube only to get header values (about 28 GB for the NGC 1097 imaging cube); the port reads the header only.
- cube_show (found 2026-12-09 while drafting #25–#36), kept in the ports, fixed in #37 (statistics core and histograms), #38 (density spectra, rms per channel, moment 0, channel maps) and #39 (per-channel panels and step plots); the full lists, with line numbers, are in those issues. Main ones: `parse_cube_name` cuts names with an extra `_` (e.g. `ngc1097_12mext+12m+7m+tp_xproj_co21` → product `xproj`), so the noise cube and derived masks are never found for them (this also affects reruns of Daizhong's package for validation: pass the files explicitly); every cube is read fully into memory and a missing noise cube or mask is replaced by a full-size placeholder cube (> 90 GB for the NGC 1097 imaging stage, 9364 s); the histogram bin counts include NaN pixels (~7 million bins for the imaging cube); the residual histogram's "Signal-free Cube" curve uses the residuals outside the mask instead of the data cube (IDL), and its legend colours are swapped; the moment-0 map uses `nansum`, so pixels outside the field of view become 0 and the colour range collapses (imaging: −0.35 to 0); the density-spectrum lines are half a channel off; residual diagnostics are filled with zeros when there is no residual cube; the masked areal fraction divides by the whole image, padding included; the JSON beam PA is multiplied by 3600. Fix PRs (validated on NGC 1097, 2026-12-18): #75 (#37), #76 (#38, #39). Found in the #37 validation: the imaging clean mask `ngc1097_12mext+12m+7m_xproj_co21_mask.fits` has the shape of the imaging cube but a different celestial WCS; like the original, the port uses a same-shape mask as it is (Daizhong: clean-mask WCS can be wrong) and now records a note. Whether to regrid such masks is open (#37).
- Derived plots (found 2026-12-09 while drafting #20–#22), kept in the ports, fixed in #23: `determine_product_type` classes `_tpeak12p5`/`_etpeak12p5` as `peak_intensity`/`error_peak_intensity` (tested after `_tpeak`), and the pipeline masks (`_strictmask`, `_broadmask`, `_flat*mask`) as `unknown`; `plot_derived_summary` reads the minor axis from `beam_minor_arcsec`, so it always shows 0 (as in #15); `plot_image` falls back to plain pixel axes inside a `try` around `WCS(header, naxis=2)`, but astropy accepts any header, so the fallback never runs and a map without a celestial WCS fails on the RA/Dec tick formatters (found 2026-12-09 while porting #20; pipeline maps always have a WCS). Not in the port: `phangs-qa run` never plots the derived maps, because `DataDiscovery.parse_filename` classes `..._strict_mom0.fits` etc. as `other`, so the derived module only runs on the derived cubes `{t}_{c}_{p}[_{res}].fits` (channel-averaged, product type `unknown`); the maps are only used in Daizhong's own tests (`examples/run_all_qa.py`). The fixed output names (`histogram.png`, `derived_summary.png`, `image_<type>.png`) also overwrite each other when several maps share one output directory. The port builds the map names from the moment key and writes each map to its own directory (#20).
- `sdintimaging` imaging cubes are not found (found 2026-11-23, GitHub issue #3): FITS export names them `<t>_<c>_<p>_joint_cube.fits` (+ `_joint_cube_residual`, …), which `DataDiscovery.parse_filename` classes as 'other', so `phangs-qa run` silently does no imaging QA. Baseline workaround: symlinks with the plain `tclean` names. The port builds file names from `imaging_method` instead (#4).
- `qa_results.json` always reports `"success": false` (found 2026-11-23): `modules/imaging/qa_module.py` writes the JSON before setting `result['success'] = True`. The run-level `qa_summary.json` reports the correct status.
- PDF failures are not recorded as errors (found 2026-11-23): the cube_show PDF needs `subfigure.sty` (loaded twice in `reporting/pdf_generator.py`, never used), which is missing from the MPCDF TeX Live, so pdflatex stops. The cube_show `errors` list stays empty; the only sign is `pdf_file: null` and `success: false` in `<name>_cube_show.json` (details in `pdf_build/*.log`). Workaround: `--skip-pdf`.
- Also contains archived legacy code: Annie's older IDL suite (`idl_code_by_annie_hughes/cube_compare/`, incl. `phangs_cube_show.pro`, the reference for the Python port) and Daizhong's older Python QA (`python_code_by_daizhong_liu/`).
- Not ported to the package (legacy only): `phangs_cube_compare.pro` (regrid two cubes to common grid/resolution/FoV and compare statistics, e.g. ALMA TP vs. IRAM HERA), `phangs_tpcube_show.pro` (TP cube inspection), Daizhong's two-cube comparison and calibrator-flux scripts.
- Vendors a copy of `analysisUtils.py` (upstream is removing this dependency, PR #402).

**Annie: `cmz_qa_idl`** (public)
- IDL; CMZ-specific fork of `phangs_cube_show.pro` (`cmz_cube_show.pro`); one-row FITS summary table (~100 stats columns), PNG plots. Does not include the cube-comparison or TP routines.
- Dependencies not bundled: IDLAstro, Freudenreich robust routines, CPROPStoo, Coyote Graphics, ImageMagick.
- `run_cmz_qa.pro` currently passes the data cube as residual and generates noise and mask from the cube (CPROPStoo), so residual-based outputs are not meaningful yet.
- `cmz_check_header` requires K units and reads only single-beam keywords.
- Code comparison with the older `phangs_cube_show.pro` (and hence Daizhong's port): helper routines identical; statistics identical. CMZ version adds per-channel mask maps, a velocity-collapsed mask map and a channel-averaged noise map (not in Daizhong's port); enables channel maps (already in Daizhong's port); drops the uv report and LaTeX PDF. `gennoise`/`genmask` exist in both IDL versions but not in Daizhong's port. Numerical agreement IDL vs. Python untested.

**Annie: `cmz_qa_site`** (public)
- jinja2 static-site generator deployed via GitHub Pages; displays Annie's PNGs and selected FITS-table columns per galaxy/product. Display only.
- Expects `cmz_qa_output.fits`, whereas the IDL code writes `<name>_cube_show_output.fits`.

**Already in upstream `phangs_imaging_scripts`** (relevant to QA)
- `casaImagingRoutines.check_noise_convergence()` (+ tests): candidate basis for I3.
- `handlerTestImaging`: beam properties, PSF radial profiles, CSV summary (relevant to I1, P3).
- `utilsTheoreticalNoise`: theoretical noise maps from AOT pointings (candidate noise reference for P4, I5).

**Reuse candidates from the infrastructure review** (Francesco, 2026-12-02, #17), in addition to those listed in the port issues:
- `cube_statistics` (#5): spectral-cube per-channel reductions (`cube.mean/std/max/median(axis=(1, 2), how='slice')`) would replace most of `compute_cube_statistics` and give units from BUNIT (extends #5's "read with spectral-cube" candidate). `scMosaicRoutines.noise_for_cube(infile, pbfile, maskfile, exclude_mask)` is an existing pure-Python cube noise estimate with PB and mask handling (`mad_zero_centered`), a candidate for the "RMS" cleanup.
- File names: `QAHandler._fname_dict` re-encodes names defined in `PostProcessHandler._fname_dict`, `casaImagingRoutines.export_imaging_to_fits` and `DerivedHandler._fname_dict`. The copy is needed for now (the first two sit behind the CASA import guard), but it can drift (#16; `utilsFilenames.get_derived_rootname` already gives names `DerivedHandler` doesn't write). Later refactor, upstream change, own issue: product-name construction in pure-Python `utilsFilenames` helpers used by all handlers.
- Results bookkeeping (`_record_qa_result`, `_report_qa_results`) does the same job as `TestImagingHandler`'s `_test_results`, `get_results`, `print_summary` and `export_summary_csv`. Not reusable (CASA guard, test-imaging specific), but A2 should follow its pattern and names.
- Matplotlib setup: `utilsTestImagingPlots` forces the Agg backend on import; the QA plot modules don't set a backend. Decide on one setup for both plot modules in the #5 cleanup (with the DPI and style differences).
