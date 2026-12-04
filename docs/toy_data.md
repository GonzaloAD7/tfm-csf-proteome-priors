# Toy data: running the pipeline without the ADNI data

The analysis uses ADNI data (the ADNIMERGE clinical table and the CSF
SomaScan 7K matrix of the Cruchaga lab, with its analyte manifest). They are
available from ADNI on request and cannot be shared. To let anyone run the
code, this repository can write a **toy dataset**: purely random data in the
layout of the three raw files, plus random pathway definitions in the layout
of the pathway download.

> **The toy data are random and the results computed on them mean nothing.**
> No value in them comes from, or describes, any participant. The toy run
> only shows that the code runs end to end; its C-indices, contrasts and
> figures say nothing about the scientific question.

## Quick start

```bash
python scripts/make_toy_data.py              # write the toy data (~15-30 s)
python scripts/run_toy_pipeline.py           # run every toy step (see timings)
python scripts/run_toy_pipeline.py pipeline.quick=true   # the fast subset
```

`run_toy_pipeline.py` writes the toy data itself if they are missing, so the
first command is optional. Everything is written under `data/toy/`, which is
git-ignored (the generator also writes a `.gitignore` with `*` in it) and can
be deleted at any time.

Useful options (Hydra overrides, all in `configs/toy_data.yaml`):

| Override | Effect |
|---|---|
| `pipeline.quick=true` | Run only the steps marked `quick: true` |
| `"pipeline.only=[cohort,covariates]"` | Run only the named steps (outputs of earlier steps must exist) |
| `pipeline.keep_going=true` | Continue after a failed step |
| `pipeline.regenerate=true` | Rewrite the toy data before running |
| `pipeline.n_jobs=2` | Worker processes of the nested-CV runner |
| `toy.root=/some/folder` | Write the toy data and the run elsewhere |
| `toy.seed=7` | Another random toy dataset |

## What the toy data contain

`scripts/make_toy_data.py` (configuration block `toy` of
`configs/toy_data.yaml`) writes, under `toy.root` (`data/toy` by default):

* `raw/adni/` with the three raw files under the names the data config expects
  (`configs/data/adni.yaml`), with only the columns the pipeline reads:
  * `ADNIMERGE_27Apr2026.csv`: one row per visit, with diagnosis, demographics,
    APOE4, cognitive scores, hippocampal volume, study phase and, at baseline,
    Elecsys-like CSF Aβ42, total tau and pTau181 (Aβ42 above 1,700 written as
    `>1700`, ADR-0018);
  * `CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv`: one row per
    CSF sample, seven metadata columns (including the plate) and one RFU column
    per analyte, with about 2% empty cells;
  * `ADNI_Cruchaga_lab_CSF_SOMAscan7k_analyte_information_20_06_2023.csv`: one
    row per analyte (SeqId, UniProt, gene symbol, organism, type, dilution);
  * a `README.md` saying that the files are random.
* `external/pathways/`: KEGG-like and Reactome-like GMT files of random
  pathways over the toy gene symbols, the UniProt to gene-symbol table
  (`id_mapping.parquet`) and `MANIFEST.json`. No network access is needed.
* `README.md`, `.gitignore` and the marker file `TOY_DATA` (the runner only
  deletes outputs in a folder that carries it).

The sizes are chosen so that the size checks of the pipeline pass: exactly
339 patients in the main cohort (170 converters and 169 patients censored after
at least 730 days, ADR-0007/0009), plus baseline MCI participants that the
cohort filters drop, and CN and AD participants; exactly 7,005 human protein
aptamers (ADR-0004/0005) plus three non-human or non-protein analytes; and
pathways of 5 to 200 proteins (ADR-0015), plus a few too small, too large,
duplicated or nested pathways that exercise the filter and the
deduplication (ADR-0020).

The data are random but not structureless, so that every step has something
to fit: each participant has a latent risk factor (which makes conversion
likelier and earlier, and the cognitive decline faster) and a correlated
"dominant axis" factor that drives total tau and a third of the proteome; the
proteome also has one factor per co-expression module, and every pathway is
built around one module. The output depends only on `toy.seed` and the sizes:
two runs with the same configuration write byte-identical files. Before
writing, the generator runs the cohort builder in memory and stops if the
cohort does not have the planned size.

## How the toy run is isolated from the real project

`scripts/run_toy_pipeline.py` runs each pipeline script in its own process,
with every input and output redirected under `toy.root`:

* Hydra overrides `paths.data=<root>`, `paths.reports=<root>/reports`,
  `paths.adni_data_dir=<root>/raw/adni` and
  `hydra.run.dir=<root>/hydra/steps/<step>`, plus each step's own overrides
  (smaller budgets, one repetition of the nested CV);
* environment variables `ADNI_DATA_DIR=<root>/raw/adni` and
  `TFM_LOG_DIR=<root>/reports/logs`. `TFM_LOG_DIR` is read by
  `tfm.utils.logging`: when set, the timestamped log files of every process
  (workers included) go there instead of `reports/logs`; when unset, nothing
  changes. The generator and the runner themselves log to `data/toy/logs`;
* `nested_cv.n_jobs=<pipeline.n_jobs>` (4 by default; the clinical arms run in
  one process, where starting workers would cost more than it saves);
* `splits.repeated.sha256=null`: the sha256 pins of the real split files
  (`configs/base.yaml`) cannot match toy splits, so the split loader checks
  the structure of the toy split files only (it logs a warning per
  repetition). The repeated-splits script requires a pin for repetition 1,
  which it only verifies, so the runner pins the toy `cv_splits.pkl` written
  by the previous step.

A step cannot override `paths.*`, `data.*` or `hydra.*` (the runner refuses
such a step). The runner and the generator refuse a toy folder that is the
project root, its `data/`, `reports/` or `outputs/` folder, or a folder inside
`data/raw`, `data/interim`, `data/processed` or `data/external`. Before a run of every
step, the outputs of the previous toy run are deleted (`interim/`,
`processed/`, `reports/`, `outputs/` and the step run folders), never the toy
inputs, and only in a folder with the `TOY_DATA` marker.

The output of each step goes to `<root>/reports/logs/toy_<nn>_<step>.out`, the
usual logs and tables of each script to `<root>/reports/logs` and
`<root>/reports/tables`, and a summary with the wall time of every step to
`<root>/reports/toy_pipeline_summary.txt` (and `.csv`).

## What runs

Steps, in order (`pipeline.steps` in `configs/toy_data.yaml`); `quick` marks
the fast subset.

| # | Step | Script | Quick | Toy budget |
|---|---|---|---|---|
| 1 | `cohort` | `01_build_cohort.py` | yes | as configured |
| 2 | `covariates` | `01b_extract_covariates.py` | yes | as configured |
| 3 | `somascan_load` | `02_load_somascan.py` | yes | as configured |
| 4 | `log2` | `02b_log2_transform.py` | yes | as configured |
| 5 | `batch_metadata` | `02b_discover_batch_metadata.py` | yes | as configured |
| 6 | `combat_demo` | `02c_apply_combat.py` | no | as configured (ComBat diagnostics) |
| 7 | `pathway_mask` | `03_map_pathways.py` | yes | toy pathway files |
| 8 | `masks` | `05_build_masks.py` | yes | 40 within-strata permutations; 3 strict, 3 uniform, 3 Curveball |
| 9 | `mask_figures` | `04d_mask_figures.py` | no | as configured |
| 10 | `splits` | `03b_make_splits.py` | yes | as configured |
| 11 | `repeated_splits` | `03e_make_repeated_splits.py` | yes | toy pin for repetition 1 |
| 12 | `outcomes` | `04c_build_outcomes.py` | yes | as configured |
| 13 | `cohort_figures` | `10b_cohort_figures.py` | no | as configured |
| 14 | `dominant_axis` | `04b_dominant_axis.py` | no | 2 outer folds, 10 reference masks |
| 15 | `clinical_baseline` | `04_train_baselines.py` | yes | `baseline.model=clinical` (single-split loop) |
| 16 | `clinical_full` | `04_train_baselines.py` | yes | repetition 1 |
| 17 | `clinical_light` | `04_train_baselines.py` | no | repetition 1 |
| 18 | `clinical_csf` | `04_train_baselines.py` | no | repetition 1 |
| 19 | `coxnet` | `04_train_baselines.py` | no | repetition 1, 20 α per path |
| 20 | `pca_cox` | `04_train_baselines.py` | no | repetition 1 |
| 21 | `pc1_cox` | `04_train_baselines.py` | no | repetition 1, 19 permuted masks |
| 22 | `logit_interval` | `07a_interval_comparators.py` | no | repetition 1 |
| 23 | `hgb_interval` | `07a_interval_comparators.py` | no | repetition 1, 3 trials, k ∈ {250, 500}, 30 trees |
| 24 | `coexpression` | `05d_coexpression_masks.py` | no | repetition 1, 2 versions, primary variant |
| 25 | `pae_cox` | `06_train_representations.py` | no | repetition 1, 3 permuted and 2 co-expression masks, 2 seeds, 3 trials, ≤ 8 epochs |
| 26 | `vae_cox` | `06_train_representations.py` | no | repetition 1, 2 seeds, 3 trials, ≤ 8 epochs |

Every arm runs through the same nested-CV runner, fold pipeline (ComBat,
imputation and z-score fitted on each training fold), prediction store and
fold tables as on the real data; only the budgets are smaller.

## Reading the toy logs

Several scripts compare what they find with the values expected on the real
data (cohort of 339 with 170 events, 576 pathway nodes over 5,305 proteins,
the dominant-axis reference values, and so on) and log a `DIFF`, `MISMATCH`
or a warning when they differ. On toy data these lines are expected: the toy
cohort has the same size, but the random pathways, plates and proteome do
not reproduce the real counts. The split loader also warns, once per
repetition, that the split files are not checked against a pinned sha256.
Only a failed step (`failed` in the summary, with the last lines of its
output in the runner's log) means something is wrong.

## What does not run, and why

* **TabPFN** (`07_run_tabpfn.py`, `03f_tabpfn_feasibility.py`): the arm
  needs the pretrained TabPFN weights (pinned by sha256 in
  `configs/model/tabpfn.yaml`), which are obtained separately under their own
  license and are not distributed with this repository.
* **The statistics of the contrasts and the result figures**
  (`08_run_ablation.py`, `08b_secondary_contrasts.py`,
  `08c_secondary_metrics.py`, `08d_sensitivities.py`, `10_results_figures.py`):
  they read the stores of every arm over all five repetitions, TabPFN's
  included, and check that they share one data fingerprint; the toy run has
  one repetition and no TabPFN store. The stability analysis
  (`09_stability.py`) also reads TabPFN's permutation importance.
* **The sensitivity variants** (`variant=nopc1`, `03h_fold_cache.py`), the
  reliable-aptamer list (`05b_reliable_aptamers.py`, which reads the
  supplement of a published article), the pathway download
  (`00_download_pathways.py`, network access) and the reproducibility record
  (`11_reproducibility_record.py`, which checks the hashes of the real
  artifacts).
* **Repetitions 2–5** of the nested CV: the toy steps fit repetition 1 only
  (the five split files are still written and checked).
* Scripts that only audit or time what the steps above already do
  (`03c_apply_imputation.py`, `03d_apply_zscore.py`,
  `03g_fold_pipeline_audit.py`, `04e_method_diagrams.py`,
  `05c_representation_timing.py`) are left out to keep the run short.

## Timings

Wall time of one full run from a clean folder (`python
scripts/run_toy_pipeline.py pipeline.regenerate=true`), measured on the
development laptop (Intel i5-1235U, 16 GB, CPU only, `pipeline.n_jobs=4`).
Every step pays about 10 s of process start-up; other programs running at the
same time can make the model steps several times slower.

| Step | Seconds | Step | Seconds |
|---|---:|---|---:|
| (generate the toy data) | ~15 | `clinical_baseline` | 22.6 |
| `cohort` | 15.7 | `clinical_full` | 18.8 |
| `covariates` | 13.4 | `clinical_light` | 18.7 |
| `somascan_load` | 16.5 | `clinical_csf` | 19.7 |
| `log2` | 12.9 | `coxnet` | 430.8 |
| `batch_metadata` | 15.4 | `pca_cox` | 99.9 |
| `combat_demo` | 54.8 | `pc1_cox` | 109.7 |
| `pathway_mask` | 9.6 | `logit_interval` | 157.3 |
| `masks` | 13.5 | `hgb_interval` | 79.5 |
| `mask_figures` | 16.6 | `coexpression` | 42.8 |
| `splits` | 11.3 | `pae_cox` | 196.0 |
| `repeated_splits` | 11.3 | `vae_cox` | 130.2 |
| `outcomes` | 17.7 | | |
| `cohort_figures` | 14.1 | | |
| `dominant_axis` | 54.1 | **Total** | **1,620 (27 min)** |

The quick subset (`pipeline.quick=true`: data preparation, masks, splits,
outcomes and the two clinical runs, no proteomic model) is the twelve `quick`
steps of the table: about 3 minutes by the times above; a separate quick run,
with another heavy process on the machine, took 7.7 minutes. `coxnet` is
the first step that preprocesses the proteome inside the folds (ComBat,
imputation, z-score on each of the 20 outer and inner training folds of
repetition 1) and caches the matrices in `<root>/interim/folds/`; the later
model steps read that cache.

## Tests

`tests/test_toy_data.py` builds a small toy dataset under a temporary folder,
checks its layout (file names, columns, sizes) and that it depends on the seed
only, checks the runner's overrides and folder checks, and runs the cohort,
covariate and SomaScan-loading scripts on toy data in the test process.
