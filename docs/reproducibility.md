# Reproducibility record

> What is needed to rerun the analysis and to check a rerun or a copy: the
> data versions (§ 1), the two environments (§ 2), every seed (§ 3), what is
> deterministic and under which conditions (§ 4), the pipeline in order with
> the machine and cost of each run (§ 5), the provenance of each prediction
> store (§ 6) and the sha256 of every artifact (§ 7). Limits in § 8.
>
> **No hash in this file is typed by hand.** `scripts/11_reproducibility_record.py`
> computes them and checks each one against the pin it already had in the
> repository; its two tables are the full record:
> `reports/tables/reproducibility_hashes.csv` (one row per file, folder or
> fingerprint) and `reports/tables/reproducibility_stores.csv` (one row per
> prediction store). The values below are copied from them as written on
> 2026-12-02, and updated on 2026-12-03 with what the preregistered
> sensitivity Δ_bio⊥ (ADR-0025 item 7) added: two variant stores
> (`pae_cox__nopc1`, `pc1_cox__nopc1`), the PC1-removed matrices of the fold
> cache, three result tables and one folder of Optuna studies.
>
> This file records; it decides nothing: the decisions are in
> `docs/decisions.md`.

---

## 0. Checking a copy

To check that a machine holds the same files as the record:

```
python scripts/11_reproducibility_record.py reproducibility.mode=verify
```

It recomputes the whole record (25 s to 2.5 min on the PC; 3.6 GB read) and
compares it path by path with the versioned CSV. It writes
`reports/logs/reproducibility_verify.txt` and exits with status 1 if a file
differs or is missing. On a machine that holds only part of the files (the
Mac, for example, has none of the PC's stores) the missing ones are listed
apart from the ones that differ, so read the list rather than the status.
`reproducibility.check_data_fingerprint=false` skips reloading the cohort.

To write the record again after a deliberate change:
`python scripts/11_reproducibility_record.py`. It refuses to write its tables
if any artifact differs from its pin; then only its log is written, with the
list of failures.

Without the project's environment, a single file is checked with
`sha256sum <file>` (`shasum -a 256 <file>` on macOS) against its row of the
CSV. A *collection* (a folder summarised by one digest) is the sha256 of the
lines `"<sha256>  <path>\n"` of its members, sorted by path, with paths
relative to the repository root; from the root, for example:

```
find data/interim/folds -type f -name '*.parquet' -print0 | LC_ALL=C sort -z \
    | xargs -0 sha256sum | sha256sum
```

gives `7cbb056aa9fe43d068251c5ea6b707158b0fd0c98aa11dd93b7d0cc42537e44a`,
the digest of the fold cache with its 240 matrices (checked on the PC on
2026-12-03; before the 40 PC1-removed matrices of the Δ_bio⊥ sensitivity
were added, the
200 matrices of the main analysis gave
`9045f380d8a44c339a1522deaa1ef1f3154228e5a4c54746e067b6186485c4db`). In
Git Bash for Windows, write `sha256sum -t` in the middle of the pipe:
without `-t` the lines end in `" *<path>"` and the digest differs.

**Line endings of the versioned tables.** Since 2026-12-03 `.gitattributes`
marks `reports/tables/**` as `-text`, so git stores and checks out every
table byte for byte on any machine. Before that git normalized them: a
fresh clone on Windows (`core.autocrlf=true`) wrote CRLF into the tables
written with LF, and a clone on macOS or Linux wrote LF into the seven
written with CRLF (pandas' default line terminator on Windows):
`baseline_clinical.csv`, `baseline_clinical.local.csv`, `dominant_axis.csv`,
`dominant_axis_perm_reference.csv`, `fold_pipeline_audit.csv`,
`mask_summary.csv` and `missingness.csv`. Either way, `verify` would have
reported as different tables whose content is identical. With the rule, a
checkout made before the seven were re-added (checked on 2026-12-03 with
`git cat-file --filters`, which applies the checkout conversion) gave the
record's bytes for 33 of the 37 tracked tables the record pins; the other
four are among those seven, of which git still held an LF copy. The rule
needs the seven re-added once (`git add --renormalize reports/tables`),
which stores their CRLF bytes; in all seven the carriage returns are the
only difference from the copy git held. An earlier version of the
repository still gives them as LF. The seven
also depend on the system that writes them: their scripts use pandas'
default line terminator, so a rerun on macOS writes LF and gives another
hash with the same content.

**State on 2026-12-03** (`reports/logs/reproducibility.txt`): 146 records,
that is 136 files, 7 folders with 4,106 files and 3 fingerprints, 3.61 GB
read. **82 match the pin they already had, 64 have no pin, 0 fail;**
`verify` right after gave 146 of 146 equal. The first record (2026-12-02,
132 records: 74 matched, 58 had no pin) was its own first check for those
58; 16 of them had a hash written earlier by a script that made or read
them (in full in a log, or as an 8-character prefix: for example the masks
audit of `scripts/05_build_masks.py` recorded the pathway mask and the
aptamer manifest), and all 16 were equal, so those files had not changed. Two runs
of the script on 2026-12-02 gave byte-identical tables. The 14 records added
on 2026-12-03 are the two variant stores (2 metadata files and their 8
files), three result tables and the variant's folder of Optuna studies; the
fold-cache folder grew from 200 to 240 matrices.

What each group is checked against:

| Group | Records | Pinned by |
|---|---|---|
| ADNI files | 5 | nothing before this record |
| Pathway databases | 4 | nothing |
| Aptamer-reliability supplement | 3 | `configs/aptamer_reliability.yaml` |
| TabPFN weights | 3 | `configs/model/tabpfn.yaml` |
| Interim tables | 9 | nothing |
| Splits | 5 | `configs/base.yaml`, `splits.repeated.sha256` |
| Pathway mask (`pathway_mask.npz`) and its metadata | 2 | nothing |
| Reliable aptamers | 1 | the preregistered sha256 |
| Masks (`data/processed/masks/`) | manifest, 2 files, folder of 1,096 | the manifest, whose own sha256 `pc1_cox`, `pae_cox` and their two variants recorded when they read the masks |
| Co-expression masks | manifest, folder of 2,100 | the manifest |
| Fold cache | folder of 240 matrices (200 of the main analysis, 40 PC1-removed of repetition 1) | each fold's metadata (120: one per fold and variant): the sha256 of both matrices, the input fingerprint and the pipeline version |
| Fingerprints | 3 | the fold-cache metadata; every store's metadata |
| Prediction stores | 13 metadata files and their 61 files | each store's `.meta.json` |
| Result tables | 26 | nothing |
| Checkpoints and studies | 4 folders (670 files) | nothing |

---

## 1. Data

### 1.1 ADNI

Participant-level data of the Alzheimer's Disease Neuroimaging Initiative
(https://adni.loni.usc.edu), downloaded from the LONI Image and Data Archive
(https://ida.loni.usc.edu) on **27 April 2026** under the ADNI Data Use
Agreement. They are not in the repository and cannot be redistributed; anyone
with ADNI access can download the same files and check them against these
hashes. `$ADNI_DATA_DIR` is the folder named in `.env` (default
`data/raw/adni/`, never written to).

| File | What | Bytes | sha256 |
|---|---|---|---|
| `ADNIMERGE_27Apr2026.csv` | Clinical table; visits from 2005-09-07 to **2023-09-06** (ADNI1, GO, 2, 3). The last date is the converters' end of follow-up | 13,259,788 | `b8af95d55fc43e92700adf027498f036a8655cedfbfd19c90399a2867e093a19` |
| `ADNIMERGE_DICT_27Apr2026.csv` | Its data dictionary | 28,368 | `b9d9f7570828fe23e9fb8f0ddb23e4185d7fadb446702cfe1a30d0b43b0b62db` |
| `CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv` | CSF SomaScan 7K (v4.1) matrix of the Cruchaga laboratory, post-QC release of 20 June 2023 | 30,052,586 | `9dba13e9fb91c2840e5a69d35c6517283e0933c6521a4218de38d79a2462c22c` |
| `ADNI_Cruchaga_lab_CSF_SOMAscan7k_analyte_information_20_06_2023.csv` | Its aptamer manifest | 967,736 | `4405ad747d7aecc749320a02b9b331c88d5e5820e8384327c84b30942cc5e64f` |
| `ADNI_CruchagaLab_Methods_CSF_SomaScan7K_Proteomic_Data_20230817.pdf` | Methods document (assay, QC, outlier recoding) | 417,856 | `b0c647eb150f80953bb4ab35e37ba36bdac7c8e7e54214833ee4dca3cbf3657d` |

The CSF Aβ42, total tau and pTau181 (Elecsys) come from ADNIMERGE. 7,005
aptamers remain after ADR-0004 and ADR-0005.

### 1.2 External sources

| Source | Version | Obtained | Record |
|---|---|---|---|
| KEGG | release 118.0+/04-30 (April 2026) | 2026-04-29, `scripts/00_download_pathways.py` | `kegg_118.0p_04-30__Apr_26.gmt` |
| Reactome | release 96 (`UniProt2Reactome_All_Levels`) | 2026-04-29, same script | `reactome_96.gmt` |
| HGNC complete set | last modified 2026-04-28 13:47:23 GMT | 2026-04-29, same script | `id_mapping.parquet` |
| Supplement of Puerta et al. (2025), Int. J. Mol. Sci. 26(1):286 | Europe PMC supplementary files of PMC11720409 | 2026-11-27 | the archive, the article's own archive inside it and its workbook, pinned in `configs/aptamer_reliability.yaml` |
| TabPFN weights (Prior Labs, Hugging Face) | for `tabpfn` 10.2.0: TabPFN-3.5 `tabpfn-v3.5-20260909.safetensors`; RealTabPFN-2.5 classifier `tabpfn-v2.5-classifier-v2.5_default.ckpt` and regressor `tabpfn-v2.5-regressor-v2.5_real.ckpt` | 2026-11-23, after accepting their licences on the Prior Labs platform | pinned in `configs/model/tabpfn.yaml`; each file equalled its Hugging Face download etag; two more files were downloaded and are not used (`unpinned` in that config) |

`data/external/pathways/MANIFEST.json` holds the URLs and download times. The
download script fetches the current releases, so running it again later
gives other files: to reproduce the masks exactly, use files whose sha256
equal the record's (§ 7.2).

---

## 2. Environments

### 2.1 Machines

| | PC | Mac |
|---|---|---|
| Machine | Windows laptop | MacBook Pro M5 |
| Operating system | Windows 11 Pro 10.0.26200 | macOS 27.0.1 (the same in the 2026-11-26 log and on 2026-12-02) |
| CPU | Intel Core i5-1235U, 10 cores (2 performance, 8 efficiency), 12 logical processors | Apple M5, 10 cores (4 performance, 6 efficiency) |
| Memory | 16 GB (2 × 8 GB DDR4-3200) | 24 GB unified |
| GPU | none (no CUDA) | 10-core GPU, used through PyTorch `mps` (TabPFN only) |
| Python | 3.11.15 (conda-forge) | 3.11.18 (miniforge) |
| Ran | development and tests, data preparation, masks and splits (§ 5), the clinical arms, `coxnet`, `pca_cox`, `logit_interval`, the statistics, the PC1-removed fold matrices of the Δ_bio⊥ sensitivity, this record | TabPFN on the GPU; on the CPU every run of more than 1–2 h on the PC: `pc1_cox`, `hgb_interval`, `pae_cox`, `vae_cox`, the stability analysis, the two PC1-removed variants of the Δ_bio⊥ sensitivity; before each run, the tests of its code |

The PC launched the Mac's runs over SSH through Tailscale and brought the
results back as a tar stream checked file by file against a sha256
manifest.

### 2.2 Packages

Only `tabpfn` and `optuna` are pinned exactly in `pyproject.toml` (ADR-0023);
the other dependencies have lower bounds, and `environment.yml` installs
Python 3.11 and then `pip install -e ".[dev]"`. Installing from them today
would give other versions, so the versions actually installed were read on
2026-12-02 with `python -m pip list --format=freeze --exclude-editable`:
`docs/environment/pc-win64.txt` (167 packages) and
`docs/environment/mac-arm64.txt` (147 packages). The packages that the code
uses directly:

| Package | `pyproject.toml` | PC | Mac |
|---|---|---|---|
| numpy | ≥ 2.0 | 2.4.4 | 2.4.6 |
| scipy | (through scikit-learn) | 1.17.1 | 1.17.1 |
| pandas | ≥ 2.2 | 2.3.3 | 2.3.3 |
| pyarrow | ≥ 15 | 24.0.0 | 26.0.1 |
| scikit-learn | ≥ 1.4 | 1.8.0 | 1.9.1 |
| scikit-survival | ≥ 0.24 | 0.27.0 | 0.28.0 |
| torch | ≥ 2.0 | 2.11.0 (CPU build, `2.11.0+cpu`) | 2.15.0 (with MPS) |
| optuna | == 4.8.0 | 4.8.0 | 4.8.0 |
| tabpfn | == 10.2.0 | 10.2.0 | 10.2.0 |
| joblib | ≥ 1.4 (ADR-0027) | 1.5.3 | 1.6.0 |
| statsmodels | ≥ 0.14 | 0.14.6 | 0.15.0 |
| lifelines | ≥ 0.30 | 0.30.3 | 0.30.3 |
| hydra-core | ≥ 1.3 | 1.3.2 | 1.3.8 |
| omegaconf | ≥ 2.3 | 2.3.0 | 2.3.1 |
| matplotlib | ≥ 3.9 | 3.10.8 | 3.11.2 |

Most proteomic stores also record the versions of the libraries their arm
relies on (§ 6), taken when they ran. The
PC's list also holds packages of the previous plan (scanpy, anndata, shap,
pydeseq2, umap-learn and their dependencies): they were removed from
`pyproject.toml` (ADR-0026), not from the environment, and no code imports them
(checked with a search on 2026-12-02).

### 2.3 Recreating an environment

```
conda create -n tfm-proteomics python=3.11.15 pip     # 3.11.18 for the Mac's list
conda activate tfm-proteomics
python -m pip install -r docs/environment/pc-win64.txt   # or mac-arm64.txt
python -m pip install -e . --no-deps
pre-commit install
nbstripout --install
```

Then `.env` from `.env.example`: `ADNI_DATA_DIR` (the ADNI files of § 1.1)
and `TABPFN_MODEL_CACHE_DIR` (the three weight files). The scripts read only
`TABPFN_MODEL_CACHE_DIR` from `.env`; the Prior Labs token is needed only to
download the weights and never enters a run (ADR-0023 item 4).

### 2.4 Settings that the results depend on

- **Threads.** Every worker process runs with one torch and BLAS thread
  (`nested_cv.threads_per_worker: 1`, ADR-0027). The autoencoders' weights
  depend on the thread count (1 against 4 threads differ by 8e-6 after 10
  steps); the number of workers does not change any result (tested).
- **Device.** Each arm ran whole on one machine and one device (§ 6). TabPFN
  ran on the Mac's GPU with `inference_precision: auto` (fp16 autocast on
  `mps`). The Pathway-AE cannot run on `mps` in deterministic mode (its
  `index_add` has no deterministic MPS kernel; ADR-0029), so it ran
  on the CPU.
- **Deterministic algorithms.** `set_all_seeds` turns on
  `torch.use_deterministic_algorithms(True)`; TabPFN on `mps` runs in
  warn-only mode, and no warning was printed (`scripts/03f_tabpfn_feasibility.py`).
- **TabPFN offline.** `HF_HUB_OFFLINE=1`, `TABPFN_DISABLE_TELEMETRY=1`, every
  fit and prediction inside `tfm.models.tabpfn_local.block_network`, which
  refuses any connection (the feasibility checks of
  `scripts/03f_tabpfn_feasibility.py` logged 0 attempts; the
  `tabpfn_interval` run ended without an error).
- **Analysis settings** (converters' censoring `data_end`, Uno's τ of 1,461
  days, AUC horizons, survival horizons, base seed, `remove_pc1`, runner
  version) are part of each store's identity in its `.meta.json`; a store is
  never merged with another written under other settings.

---

## 3. Seeds

The global seed is **42** (`configs/base.yaml`, `seed`). Every script calls
`tfm.utils.seeds.set_all_seeds(cfg.seed)` at its entry point (Python,
NumPy, torch, deterministic algorithms). Every other random number derives
from it, from a fold, or from a model seed, as follows.

| What | Seed or stream | Where |
|---|---|---|
| Outer folds of repetition r | `StratifiedKFold(shuffle=True, random_state=s_r)`, s_r = 42, 43, 44, 45, 46 | `splits.repeated.seeds`; `tfm.data.splits` |
| Inner folds | `random_state = s_r + outer_fold + 1` | `tfm.data.splits` |
| Control masks | `np.random.default_rng(s)`: s = 1…999 (`perm`), 1…30 (`perm_strict`, `perm_uniform`, `curveball`, 30,000 Curveball steps each) | `configs/masks.yaml` |
| Co-expression masks | `SeedSequence([42, 505, rep, outer, level, v])`, level 0 for an outer fold and inner + 1 for an inner one, v = 1…10 | `tfm.data.coexpression` |
| Tuning generator of a fold | `SeedSequence([42, rep, outer])`, the same for every mask family of the fold | `tfm.training.nested_cv` |
| Global state before each tune and fit | `set_all_seeds(derived(42, rep, outer, level, model seed + 1))`, with 0 for the tuning; never depends on the mask or the order of the masks | `tfm.training.nested_cv` |
| Optuna TPE sampler (`pae_cox`, `vae_cox`, `hgb_interval`) | seed drawn from the fold's tuning generator; 10 random trials, then TPE; 20 trials | `tfm.models.representation_arms`, `tfm.models.interval_arms` |
| Early-stopping split of the autoencoders | `SeedSequence([42, 504, rep, outer, level])`: depends on the fold, never on the model seed or the mask | `tfm.training.representations` |
| Model seeds | prediction 0–4 (the stored risk is their mean within one mask), tuning 0, stability 0–9 | `configs/train_representations.yaml`, `configs/stability.yaml` |
| Streams of one model seed | `SeedSequence(seed).spawn(3)`: initialization, batch order, VAE noise and dropout; the initialization stream seeds one generator per block (4 in the Pathway-AE, 5 in the VAE) | `tfm.training.representations`, `tfm.models.pathway_ae`, `tfm.models.vae` |
| Gradient boosting (`hgb_interval`) | `random_state=42` (unused by a fit without early stopping or feature subsampling) | `tfm.models.interval_arms` |
| TabPFN | `random_state=42` for every classifier | `configs/model/tabpfn.yaml` |
| TabPFN permutation importance | `SeedSequence([42, 603, rep, outer, rank])` | `tfm.models.tabpfn_arm` |
| Paired bootstrap (primary and secondary contrasts) | `default_rng(42)`, 2,000 replicates | `tfm.evaluation.statistical` |
| Synthetic data | `data_seed: 0` (`03f`); `default_rng(42)` (`05c`) | their configs |
| Figures and diagnostics | jitter of the strip plots (`04d`); the 80/20 demonstration split and the PCA of the ComBat diagnostic (`02c`, `random_state` 42 and 0); no reported number depends on them | their scripts |

No seed enters the deterministic arms: the clinical Cox ridge models,
`coxnet`, `pca_cox` (full SVD), `pc1_cox` and `logit_interval` (L-BFGS-B).

`set_all_seeds` also sets `PYTHONHASHSEED`, which fixes the hash salt of the
worker processes started afterwards, not of the running process; the reruns
of § 4, each with a fresh salt in the main process, gave identical bytes, so
none of those outputs depends on it.

---

## 4. Determinism: what was checked

**Byte-identical reruns on the same machine.** The masks of
`scripts/05_build_masks.py` (their `.npz` files carry a fixed ZIP
timestamp); the splits (`03e` regenerates repetition 1 byte for byte, and
`03b` rewrites the same file); the outcome tables of `04c`; the 2,100
co-expression masks with their manifest and table (`05d`); the three
clinical stores (rerun twice); `coxnet` (rerun from the fold cache);
`pca_cox` (four runs, and twice more with the Newton solver of the Cox ridge
head); `logit_interval` (its 7 store files); the result tables (`08`, `08b`,
`08c`, `10`, `10b`) and the result figures, which are written without dates;
the tables of the Δ_bio⊥ sensitivity (its CSV, fold table and Markdown);
this record. On 2026-12-02, for this record, the arms run on the PC were
also rerun from the code of the repository: see § 4.1.

**On the Mac**, the arms were not rerun as a whole. What backs them: two fits
of a model with the same seed, device and thread count are bit-identical
(tests of the autoencoder, VAE and training-loop modules, run there; the
timing runs of 2026-11-30 logged it for the Mac's CPU); TabPFN gave
identical probabilities in two fits and in two separate script runs on
`mps` (`03f`); every store file came back to the PC with its sha256
checked, and `verify_store` recomputed every fold table from its
predictions. The two Δ_bio⊥ variants read the PC1-removed matrices built on
the PC: their manifest (60 files) was checked
on the Mac before and after the run, so the Mac rebuilt nothing.

**Across machines the numbers differ in the last bits.** The univariate Cox
preselection computed on the Mac (in `hgb_interval` and `tabpfn_interval`)
has the same full ranking of the 7,005 proteins as the PC's (in
`logit_interval`) in all 25 folds, with |Δz| at most 8e-15, but its file has
other bytes (`0a824465…` against `d2d595ce…`); the 26 synthetic fits of the
timing run (both autoencoders, one seed, the same code) stopped at a
different epoch on the two machines in 15 cases; TabPFN probabilities
differ between the CPU and `mps`. A store therefore
reproduces byte for byte only on the machine, device and thread count that
wrote it, and with the same library versions (pyarrow, for one, writes its
version into every parquet file).

**Not byte-stable by design** (their hash identifies this copy only): the
logs (they hold the time of the run); the metadata of the fold cache
(timings; only the matrices enter its digest); the stability checkpoints (the
`.npz` files hold the time of writing); the TabPFN importance checkpoints
(timings); the Optuna studies (SQLite with trial timestamps); and
`stability_fits.csv` (a seconds column). What matters in them is also in
byte-stable stores and tables.

### 4.1 The PC arms rerun from the repository's code

The stores written on the PC were produced before their code reached its
final form in the repository, so on 2026-12-02 the seven runs made on the PC
were repeated with the code of the repository as of that date, writing into
a temporary folder (overrides `paths.tables`, `paths.logs`,
`data.outputs.predictions_dir` and `data.outputs.nested_cv_checkpoint_dir`;
the fold cache was only read): `baseline.model=clinical` (the original
single-repetition clinical loop), `clinical_light`, `clinical_full`,
`clinical_csf`, `coxnet`, `pca_cox` and `interval.model=logit_interval`. **All 37 files are byte-identical** to
the ones the record hashes: the 34 files of the six stores (outer and inner
predictions, artifacts, fold tables and `.meta.json`) and
`baseline_clinical.csv`, `baseline_clinical_cw.csv` and
`baseline_clinical_cw.tex`. The seven runs took 21 min with 4 workers. So the
stores written on the PC are exactly what the repository's code gives, and no
later change to the code has altered them. The temporary store was deleted
after the comparison.

---

## 5. The pipeline in order

From the raw data to the results, in the order the steps ran. Times are the
measured wall times of the logged runs; "—" means not recorded. Unless
noted, a run uses the defaults of its config, 4 workers of one thread, and
the PC.

| Step | Command | Machine | Wall time |
|---|---|---|---|
| Pathway databases | `python scripts/00_download_pathways.py` (online, § 1.2) | PC | — |
| Cohort | `python scripts/01_build_cohort.py` | PC | — |
| Covariates (Aβ42 clipped) | `python scripts/01b_extract_covariates.py` | PC | ~2 s |
| SomaScan load | `python scripts/02_load_somascan.py` | PC | — |
| log2 | `python scripts/02b_log2_transform.py` | PC | — |
| Plate metadata | `python scripts/02b_discover_batch_metadata.py` | PC | — |
| ComBat diagnostics | `python scripts/02c_apply_combat.py` (diagnostics and the ComBat figure only) | PC | — |
| Pathway mapping | `python scripts/03_map_pathways.py` | PC | — |
| Splits (repetition 1) | `python scripts/03b_make_splits.py` (with `PYTHONIOENCODING=utf-8`) | PC | — |
| Imputation and z-score audits | `python scripts/03c_apply_imputation.py`, `03d_apply_zscore.py` (audits) | PC | — |
| Masks | `python scripts/05_build_masks.py` | PC | ~5.5 min |
| TabPFN feasibility | `python scripts/03f_tabpfn_feasibility.py` (synthetic) | PC; Mac with `model.device=mps feasibility.memory_cap_gb=14` | 45–70 min; ~5 min |
| Repeated splits | `python scripts/03e_make_repeated_splits.py` | PC | ~2 s |
| Fold-pipeline audit | `python scripts/03g_fold_pipeline_audit.py` | PC | 17 min |
| Dominant axis | `python scripts/04b_dominant_axis.py` | PC | 7 min |
| Outcomes | `python scripts/04c_build_outcomes.py` | PC | ~20 s |
| Reliable aptamers | `python scripts/05b_reliable_aptamers.py` | PC | ~8 s |
| Mask figures, method diagrams | `python scripts/04d_mask_figures.py`, `04e_method_diagrams.py` | PC | ~1.5 min, ~10 s |
| Clinical loop (repetition 1, rank-pooled) | `python scripts/04_train_baselines.py baseline.model=clinical` | PC | ~20 s |
| Clinical arms | `python scripts/04_train_baselines.py baseline.model=clinical_light` (also `clinical_full`, `clinical_csf`) | PC | 30–50 s each |
| `coxnet` | `python scripts/04_train_baselines.py baseline.model=coxnet` | PC | 28 min the first time (it fills the fold cache), 5–9 min after |
| `pca_cox` | `python scripts/04_train_baselines.py baseline.model=pca_cox` | PC | ~3 min |
| `pc1_cox` | `python scripts/04_train_baselines.py baseline.model=pc1_cox` | Mac CPU | 32 min |
| Representation timing | `python scripts/05c_representation_timing.py` (synthetic; timing only) | PC; Mac CPU | 26 min; 1.5 min |
| Co-expression masks | `python scripts/05d_coexpression_masks.py` | PC | 19 min |
| `logit_interval` | `python scripts/07a_interval_comparators.py interval.model=logit_interval` | PC | 11 min |
| `hgb_interval` | `python scripts/07a_interval_comparators.py interval.model=hgb_interval` | Mac CPU | 23 min |
| `pae_cox` | `python scripts/06_train_representations.py representation.arm=pae_cox nested_cv.n_jobs=5 'nested_cv.store_inner_predictions=[expert_tau1,coexp_v01,coexp_v02,coexp_v03,coexp_v04,coexp_v05,coexp_v06,coexp_v07,coexp_v08,coexp_v09,coexp_v10]'` | Mac CPU, 5 × 1 | 12.4 h |
| `vae_cox` | `python scripts/06_train_representations.py representation.arm=vae_cox nested_cv.n_jobs=5` | Mac CPU, 5 × 1 | 1.4 h |
| `tabpfn_interval` | `python scripts/07_run_tabpfn.py model.device=mps` | Mac GPU, one worker | 4.9 h (2.15 h of folds, 2.75 h of importance) |
| Stability (H4) | `python scripts/09_stability.py` | Mac CPU, 8 × 1 | 19.2 h |
| Primary contrasts | `python scripts/08_run_ablation.py` | PC | ~40 s |
| Secondary contrasts | `python scripts/08b_secondary_contrasts.py` | PC | ~11 s |
| Secondary metrics | `python scripts/08c_secondary_metrics.py` | PC | 1–2.5 min |
| Result figures and tables | `python scripts/10_results_figures.py`, `10b_cohort_figures.py` | PC | ~1 min each |
| Reproducibility record | `python scripts/11_reproducibility_record.py` | PC | 25 s; 2.5 min on 2026-12-03 |
| Δ_bio⊥: PC1-removed fold matrices | `python scripts/03h_fold_cache.py` (the PC1-removed matrices of the 20 folds of repetition 1; outcome-free) | PC | 7.7 min |
| Δ_bio⊥: `pae_cox__nopc1` | `python scripts/06_train_representations.py representation.arm=pae_cox representation.variant=nopc1 nested_cv.n_jobs=5` | Mac CPU, 5 × 1 | 82 min |
| Δ_bio⊥: `pc1_cox__nopc1` | `python scripts/04_train_baselines.py baseline.model=pc1_cox baseline.variant=nopc1 nested_cv.n_jobs=5` | Mac CPU, 5 × 1 | 18 min |
| Δ_bio⊥: contrasts | `python scripts/08d_sensitivities.py` | PC | ~2 min |

Notes:

- The override of the `pae_cox` run matters for one file: with the default
  (`store_inner_predictions: true`) the inner predictions would cover all 41
  masks and `inner/pae_cox.parquet` would differ (the other store files do
  not depend on it).
- The two Δ_bio⊥ variant runs need no other override: the variant
  `nopc1` (`configs/train_representations.yaml` and
  `configs/train_baselines.yaml` § `variants`) sets `remove_pc1`,
  repetition 1, no co-expression mask and no inner predictions, and names
  the store, log and Optuna folder `<arm>__nopc1`. Both read the matrices
  that `03h` wrote on the PC and that were copied to the Mac.
- The worker counts change no result; the thread count does (§ 2.4).
- The Mac runs went under `nohup caffeinate -i`; their wrappers paused
  macOS's media analysis service during the run.
- Tests: `pytest tests/` (615 pass and 4 skip in the last full run; the 4
  run only on the Mac's GPU).

---

## 6. Provenance of the prediction stores

Every number of the contrasts and metrics reads the first eleven stores
(`data/processed/predictions/<arm>.parquet` with its `.meta.json`, `inner/`,
`artifacts/` and `reports/tables/folds/<arm>.csv`); the Δ_bio⊥ sensitivity
also reads the last two, written by the arm variants `<arm>__nopc1` (no
`inner/` file). Each store's `.meta.json` records the arm configuration,
the data fingerprint, the options and the sha256 of every store file, and
`scripts/11_reproducibility_record.py` checks them (§ 7.3). The run time is
read from each arm's log.

| Arm | Machine, device | Workers | Run (UTC) | Versions the store records |
|---|---|---|---|---|
| `clinical_light` | PC, CPU | 4 × 1 | 2026-11-28 00:49 | — |
| `clinical_full` | PC, CPU | 4 × 1 | 2026-11-28 00:43 | — |
| `clinical_csf` | PC, CPU | 4 × 1 | 2026-11-28 00:44 | — |
| `coxnet` | PC, CPU | 4 × 1 | 2026-11-28 20:43 | scikit-survival 0.27.0 |
| `pca_cox` (rerun with the Newton solver) | PC, CPU | 4 × 1 | 2026-11-29 17:23 | scikit-learn 1.8.0, scikit-survival 0.27.0 |
| `pc1_cox` | Mac, CPU | 4 × 1 | 2026-11-29 18:14 | numpy 2.4.6, scikit-learn 1.9.1, scikit-survival 0.28.0 |
| `logit_interval` | PC, CPU | 4 × 1 | 2026-11-29 12:04 | scipy 1.17.1 |
| `hgb_interval` | Mac, CPU | 4 × 1 | 2026-11-29 16:38 | optuna 4.8.0, scikit-learn 1.9.1 |
| `pae_cox` | Mac, CPU | 5 × 1 | 2026-11-30 14:59 | numpy 2.4.6, optuna 4.8.0, torch 2.15.0 |
| `vae_cox` | Mac, CPU | 5 × 1 | 2026-11-30 16:24 | numpy 2.4.6, optuna 4.8.0, torch 2.15.0 |
| `tabpfn_interval` | Mac, `mps` | 1 | 2026-12-01 01:04 | tabpfn 10.2.0 |
| `pae_cox__nopc1` | Mac, CPU | 5 × 1 | 2026-12-02 22:58 | numpy 2.4.6, optuna 4.8.0, torch 2.15.0 |
| `pc1_cox__nopc1` | Mac, CPU | 5 × 1 | 2026-12-02 23:16 | numpy 2.4.6, scikit-learn 1.9.1, scikit-survival 0.28.0 |

The run time is the one each log records, written when its run ended (for
`tabpfn_interval`, after the permutation importance that follows the store,
so about 2.75 h after the store was written). The Mac only pulled and ran
the repository's code; it never edited code. All thirteen stores carry
runner version 1; `pae_cox`, `vae_cox` and `pae_cox__nopc1` record model
seeds 0–4, the others none. The data fingerprint (the sha256 of everything
a model can read from the cohort) is `bca0091a…` for the three clinical stores and
`6877acd5…` for the ten with proteome (the two variants included: removing
the PC1 happens inside the fold pipeline, after the data are read), and the
current interim files give both again (§ 7.1). The configuration hash of
each arm is in `reproducibility_stores.csv`; `pc1_cox__nopc1` has the same
arm configuration as `pc1_cox` (`f78df6fd…`): what differs, `remove_pc1`, is
part of the store's identity (`identity.remove_pc1` in its `.meta.json`),
not of the arm's configuration, and the store simply holds repetition 1
only.

Two more runs wrote no store: the stability analysis (Mac CPU, 8 workers of
one thread; its tables in § 7.4) and the TabPFN permutation importance (part
of the `tabpfn_interval` run; `reports/tables/tabpfn_importance.parquet`).

---

## 7. Hashes

The full list, with sizes and the source of each pin, is
`reports/tables/reproducibility_hashes.csv`. The script also writes a LaTeX
table of the main ones (`reports/tables/reproducibility_hashes.tex`).

### 7.1 Splits, masks, preprocessing and fingerprints

| Artifact | sha256 | Checked against |
|---|---|---|
| `data/processed/cv_splits.pkl` (repetition 1) | `2bed70036cf0f345617335622a7141c79590e97002d4ec05d1833d1832db67ed` | `configs/base.yaml` |
| `data/processed/cv_splits_rep2.pkl` | `2c62cff52ef23051f096e7da725779e75ef046acdcb582b5383fa0ec05c640a8` | `configs/base.yaml` |
| `data/processed/cv_splits_rep3.pkl` | `4900c5528e788262f1a07fd513766ef9347e174df27ca2005611c317d67d55bb` | `configs/base.yaml` |
| `data/processed/cv_splits_rep4.pkl` | `4fe29f17894204b3604322714ba848fb1826f163db09580c64a8bc5413ebd2f0` | `configs/base.yaml` |
| `data/processed/cv_splits_rep5.pkl` | `94bb551e48e761f984b5b574c856207145d8177709bc9d71542f83726fac9c4c` | `configs/base.yaml` |
| `data/processed/masks/expert_tau1.npz` | `7511a15364a8d7d479cc62d0be17236c11cd8095d33b5d9e523dcfad6581c085` | masks manifest |
| `data/processed/masks/unassigned_rows.npy` | `75ce08e16cf27a675eece193302ba67ea970d677eeb346f48c4f7e76add9cd99` | masks manifest |
| `data/processed/masks/manifest.csv` | `9fe8752fcdc0102a9cd3c2d1aade822996a4ab554a115800ec48f600e4fee328` | metadata of `pc1_cox`, `pae_cox` and their two variants |
| `data/processed/masks/*` (1,096 files, 52.7 MB) | `00591ab796a323ec78a9b6ed5b27827a55a81dac979bab531bcf2eaf8be2f56d` | every file against the manifest |
| `data/processed/aptamer_reliability/reliable_seqids.txt` | `cf0ae997a3acbf77fc7f8b677bab271f91bca8d26864eda8db498cdb684719e3` | the preregistered sha256 |
| `data/interim/coexp/manifest.csv` | `290a735ffb3d2e0681672c8778ead6224fd161443cbace94f4a89f8d169fe452` | (the log of `scripts/05d_coexpression_masks.py` has the same value) |
| `data/interim/coexp/*.npz` (2,100 files, 109 MB) | `9866a5f93b24230e1a7706ee07d41be3c8f5991d13753deb208304c555d6e4fe` | every file against the manifest |
| `data/interim/folds/**/*.parquet` (240 matrices: 200 of the main analysis and 40 PC1-removed of repetition 1; 2.10 GB) | `7cbb056aa9fe43d068251c5ea6b707158b0fd0c98aa11dd93b7d0cc42537e44a` | every matrix against its fold's metadata |
| Input fingerprint of the fold pipeline | `7be18a5a7c9762c0f0a245e296fd4766f843f2cab7f9eff6affd3e58f74a4a57` | recomputed from the two interim files; equal in the 120 metadata files of the fold cache |
| Data fingerprint without proteome | `bca0091a5df80b59d5195de9ed051a9f83990fb5916f52c8474bfb03e92efc32` | recomputed from the current files; equal in the 3 clinical stores |
| Data fingerprint with proteome | `6877acd5ecaf578a6d70faf063a1538b75f46f2ce28e71f1b5838abec3952d1f` | recomputed from the current files; equal in the 10 proteomic stores |

The input fingerprint of the fold pipeline is
`sha256("log2=<sha256 of somascan_log2.parquet>;batch=<sha256 of batch_metadata.parquet>")`
(`tfm.data.fold_pipeline.read_fold_inputs`). The data fingerprint is
recomputed by `tfm.training.nested_cv.load_cohort_data`, exactly as the
runner computed it when each store was written; finding it equal ties every
store to the interim files present today.

### 7.2 Inputs and interim tables

| File | sha256 |
|---|---|
| `data/external/pathways/kegg_118.0p_04-30__Apr_26.gmt` | `e6d7ed3c4bb08c022a13f39ba80ecfd09ae5185bbd7ec0e8b8071a91b9ea9a66` |
| `data/external/pathways/reactome_96.gmt` | `0f013f8f44968079930753cb16cfaa6b9c6b9604b6a5937a495c7f155f3a96ff` |
| `data/external/pathways/id_mapping.parquet` | `f6a7f75e07597624b41aff6d36453c370e7bf673aee83d2dc354ea524a19f8a3` |
| `data/external/pathways/MANIFEST.json` | `79fe136a65dfdf9d63da14b9df99f9b17288d8c954e3da18c1a1267e18dd36e8` |
| `data/external/aptamer_reliability/europepmc_PMC11720409_supplementary.zip` (pinned) | `35c47819a26b400ac4b241c891f5d39a6ed369e152387b3cd101e15078d2e053` |
| `data/external/aptamer_reliability/ijms-26-00286-s001.zip` (pinned) | `acd87c191a5c3797a87a0c2e0b4841657b9995076e48b215e55275cbb8cc20c1` |
| `data/external/aptamer_reliability/20230626_Tables_v12.xlsx` (pinned) | `ea769404cb5a83f0274b1583900dcb8c3679e8824c42e11c8165460e3213c442` |
| `$TABPFN_MODEL_CACHE_DIR/tabpfn-v3.5-20260909.safetensors` (pinned) | `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3` |
| `$TABPFN_MODEL_CACHE_DIR/tabpfn-v2.5-classifier-v2.5_default.ckpt` (pinned) | `5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12` |
| `$TABPFN_MODEL_CACHE_DIR/tabpfn-v2.5-regressor-v2.5_real.ckpt` (pinned) | `8ab42d2d0abe3886a2c54a336b2abf251658a23a9b3f6559c4fdf0c024f48e63` |
| `data/interim/cohort.parquet` | `43e5b1c89e057c1ff38b06a5b1525a951d3f7a821ae3e218085b6fac1026f992` |
| `data/interim/covariates_baseline.parquet` | `938074ff14a262c014f1346936151e069c5d925537066071dbe48cacad0a9cd0` |
| `data/interim/covariates_baseline_adr0010.parquet` | `b63ceae910fb4eedce0b2116e41522373e3d639f420d9cc4763510f10708a7cb` |
| `data/interim/converter_followup.parquet` | `117fe7932bf6c2adf11c34a3f567ded7808df0b1fb73df52d739c223f6585b7e` |
| `data/interim/decline_slopes.parquet` | `27a46688c1105af41fe3235942a13fd004f238932e9f04ceac24d95ecfc60ddc` |
| `data/interim/somascan_raw.parquet` | `6fee3474968651bb63f97f277dfbf115c54e5d83ebbb4e375ec7ccafe415c030` |
| `data/interim/somascan_log2.parquet` | `87136cb2852e87f4b774cbe5334aa739b1fa25aca4500f43f8a195ee04601d10` |
| `data/interim/batch_metadata.parquet` | `4e4a78cd65a858a6218facb99a827651026621bfa94b504d4123b318e641218e` |
| `data/interim/aptamer_meta.parquet` | `4f48a50f02a678591a285edacd382e98acc1fda538a14f14ce59826c846db3a6` |
| `data/processed/pathway_mask.npz` | `ae70e4c95797e9b69c2515fd628598663cd69720e3f638b6c704626a07e4dde9` |
| `data/processed/pathway_meta.parquet` | `1dc96c1406f783a67bdb93f47e77e1b3ece0b416c25a69b188af6c4fd78d55de` |

### 7.3 Prediction stores

Every file listed in a store's `.meta.json` equals the sha256 written there
(61 of 61). The outer-test predictions and the fold tables, which the
contrasts, the metrics and the Δ_bio⊥ sensitivity read:

| Arm | `data/processed/predictions/<arm>.parquet` | `reports/tables/folds/<arm>.csv` |
|---|---|---|
| `clinical_light` | `8ecfa474fc2e9058dcaa2c236fbba8b03632e95bf932aff4dcbd2056ee155278` | `d4e424fc7226ddc3d552cd0827d0f8a228d2cbfad3ecedc9b207cc20a77e7c99` |
| `clinical_full` | `c4ca5788df8b48a1a15a298325a4ce133bcc1cb8a79f16357f3e5674aa216af5` | `ea24862e42f832363a5061d73af33aaf35f670f419d61b48ba9756d5e4d4d32c` |
| `clinical_csf` | `246e397740f422f136dd1eb3f2360f8064d1f73d2798300031cc0d85cbf12e78` | `a0f4b579ed38f49396ccb25f283f8bfe0fa1ffcbc4e5d001ae7b19decb4123df` |
| `coxnet` | `7a095509162d69305febb5b7d09fe9a57734c5f365e936da31f050cd242becc1` | `f9d047cbf969fa66ffc772d28562130753e1965b51657e6abfaead0aa269aee5` |
| `pca_cox` | `ccc46393bcb34d92066533fc8dba7ae6de2a50abd4f2ce0c64b54238014f08b0` | `a0c0aad3838b72981697b0b7c91ed813f403c62f17fcc7d5fe797cb16462655d` |
| `pc1_cox` | `5d12f29048d895305363220b8ac146283517227a4ab99e59f79fb030e07dff82` | `8718fb6ca8e7123ccef9070a6489a54ec267ae712b98d5e15ff96dd1c124cdbd` |
| `logit_interval` | `3ab57480ec6ae44a1a32d6eed1a1e2d852767c8785b9d54657336b1eda24a3c1` | `df8f611dce3437012c0feafcf113c01ca669695cc86302290139e0661e4e313e` |
| `hgb_interval` | `ab6580a072247acfe7f0d90b296481fab6e0bfb4d23fd5319b0cfff7135d6a6c` | `3745a8ab1c5a71657b8ac2fc8c2718d00dd83771cc273d5ad3008e14c5186467` |
| `pae_cox` | `b4cfcc398bda4f75fd767319db04e7029653468450fe018bc73adb1c58d5e936` | `d04e6d69331526c6677251e8564ffb2e62b82e08b458cd843ca8dfda82f54644` |
| `vae_cox` | `2addbb7547104952af63f007b6cea5b7a26e116fdc1b1efee18a24cc5c3a6322` | `87f108f27805f49f68bec7a4f02279448f3bec9ffed43e2aef334a2533e9fbb3` |
| `tabpfn_interval` | `5d11002df1e1f810e79c73a0df3876e7656c9a6fe9ce85b98eb78a1c127ad145` | `2291f13bdedffae33f0dfaa67bf2d50c971d22aec3b032a39b07fa6bb6ee5cc1` |
| `pae_cox__nopc1` | `2a5ecdb36cb5a959094c055734112052b47c4dffc661664453f9e09d3735d665` | `48dec7fcee4631f0796097a1b6b91306139bc0662c777911af9bbbb806e7588a` |
| `pc1_cox__nopc1` | `10f764d8b46b82f65af71ad4cac705d07ca61ec3abc63b798cc2f5fc9ed81590` | `4ed909f0c1789d0d58ccc3ea28dee1d71a017d04a340988886695d5e9bb3c4dc` |

The `pca_cox` predictions are those of its rerun with the Newton solver of
the Cox ridge head (the first run's predictions were `8245db45…`; its fold
table did not change). The inner predictions, the artifacts and the metadata
files are in the CSV.

### 7.4 Result tables, checkpoints and studies

The 26 result tables (the contrasts,
metrics, stability, Table 1, C_w by arm, the mask, co-expression and
dominant-axis tables, and the three of the Δ_bio⊥ sensitivity:
`sensitivities_preregistered.csv`, its fold table and `pc1_cox__nopc1_h1.csv`)
are in the CSV, group `results`. Four folders without pins, recorded by
their digest only:

| Folder | Files | Digest | Note |
|---|---|---|---|
| `data/interim/stability/*.npz` | 550 | `4047e85b870b8933defe7e699cd3dbcfd0b05bcefa3089c5798bedbc4ca3ca76` | stability checkpoints; hold the time of writing |
| `data/interim/tabpfn_importance/*` | 10 | `854a455fc47e8c0177740a43fa7f54cec7d1ace35e7cd124922f914001c616c1` | TabPFN importance checkpoints; hold timings |
| `outputs/optuna/*.db` | 100 | `844babf8d33f9701159c2198167519a4c748580f47a79755d99a05d90cd922d7` | Optuna studies of `pae_cox` and `vae_cox`; hold trial timestamps |
| `outputs/optuna/pae_cox__nopc1/*.db` | 10 | `43ba6db00c344895c27261cf202fa48c1053cfc75057fe6e0be95d6caf0a1574` | Optuna studies of the PC1-removed variant; hold trial timestamps |

---

## 8. Limits

- **The environments are recorded, not pinned.** Apart from `tabpfn` and
  `optuna`, `pyproject.toml` gives lower bounds; the snapshots of § 2.2 are
  the way to the same versions, and they were read on 2026-12-02, after the
  runs (each store's own record of its versions is the one taken at run
  time).
- **The Mac arms were not rerun as a whole** (§ 4); a rerun would take about
  40 h of the Mac (the sum of the wall times of § 5, the two Δ_bio⊥ variants
  included).
- **What cannot be shared.** The ADNI files and everything derived from
  participant-level data stay off the repository (ADNI Data Use Agreement);
  the pathway files follow their own licences and change with each release.
  The record lets someone with access check that they hold the same files.
- **Conditional analyses that did not run** (`docs/methodology.md` § 8.1)
  have no store and no hash; of them, only Δ_bio⊥ has run.
- **The record covers the files on the PC.** The Mac's copies of the inputs
  were checked against sha256 manifests when they were copied (2026-11-29)
  and are not rechecked here; `verify` can be run there once the script is
  pulled.
