# Which prior knowledge helps predict progression from mild cognitive impairment? Inductive biases for the cerebrospinal-fluid proteome with few patients

Code of a Master's thesis in Artificial Intelligence (ETSI Informáticos,
Universidad Politécnica de Madrid, 2026).

With few patients, which kind of prior knowledge actually helps a model learn
from the cerebrospinal-fluid (CSF) proteome to predict progression from mild
cognitive impairment (MCI) to Alzheimer's dementia? Five kinds of prior
knowledge are compared under one evaluation protocol, on 339 MCI patients of
the Alzheimer's Disease Neuroimaging Initiative (ADNI) with CSF SomaScan 7K
measurements (7,005 aptamers, 170 conversions):

| Prior | Model |
|---|---|
| None | Cox elastic net, PCA + Cox, VAE + Cox |
| Structure only | Pathway autoencoder with the expert mask permuted within degree strata |
| Learned from the data | Pathway autoencoder with co-expression modules built in each training fold |
| Expert | Pathway autoencoder with deduplicated KEGG/Reactome pathways; first principal component per pathway as a deterministic reference |
| Pretrained | TabPFN (TabPFN-3.5 and RealTabPFN-2.5) on a discrete-time interval formulation |

Every model is evaluated by repeated nested cross-validation (5 repetitions × 5
outer folds × 3 inner folds), with every data-dependent step (batch correction,
imputation, scaling, feature selection, co-expression modules, interval
boundaries) fitted inside the training fold. The primary metric is Harrell's C
computed within each test fold (C_w); contrasts use the corrected resampled t
over the 25 per-fold differences. The analysis plan was registered before any
proteomic model was fitted (ADR-0028).

## Main results

C_w over the 25 outer folds (`reports/tables/cw_arms_ci.csv`):

| Model | C_w |
|---|---|
| Clinical covariates (9) | 0.822 |
| Clinical covariates + CSF Aβ42, tau, pTau181 | 0.824 |
| Cox elastic net on the proteome | 0.751 |
| PCA + Cox | 0.745 |
| TabPFN on the interval table | 0.743 |
| Penalized logistic regression on the interval table | 0.735 |
| Pathway autoencoder + Cox, co-expression modules (mean of 10 versions) | 0.738 |
| Pathway autoencoder + Cox, expert pathways | 0.728 |
| Pathway autoencoder + Cox, permuted pathways (mean of 30 masks) | 0.719 |
| Gradient boosting on the interval table | 0.721 |
| PC1 per pathway + Cox, permuted pathways (mean of 30 masks) | 0.713 |
| PC1 per pathway + Cox, expert pathways | 0.709 |
| VAE + Cox | 0.695 |
| Clinical covariates (age, sex, education, APOE4) | 0.627 |

- **H1** (curated pathways against the same structure with permuted
  memberships): equivalent within ±0.03 of C (difference +0.009, 90% CI −0.007
  to +0.025); curated biology adds at most 0.025 of C with the full proteome.
- **H2**: co-expression modules learned in each training fold are
  non-inferior to curated pathways (+0.010, 90% CI −0.010 to +0.029).
- **H3**: TabPFN is non-inferior to the comparable penalized logistic
  regression (+0.008, 90% CI −0.019 to +0.035).
- **H4**: the curated pathway nodes are not more stable across seeds than
  permuted ones after size and coherence (p = 0.79).

Full results: `reports/tables/primary_contrasts.md`,
`reports/tables/secondary_contrasts.md`,
`reports/tables/sensitivities_preregistered.md` and the other tables and
figures in `reports/`.

## Repository layout

| Path | Contents |
|---|---|
| `src/tfm/` | The package: data loading and preprocessing, masks, models, the nested-CV runner, metrics and statistics |
| `scripts/` | Entry points, numbered in pipeline order |
| `configs/` | Hydra configuration of every script |
| `tests/` | pytest suite (synthetic data; tests that need the real data skip without it) |
| `docs/decisions.md` | Architecture decision records (ADR-0001 to ADR-0030): every design decision and its reasons |
| `docs/methodology.md` | Methods |
| `docs/reproducibility.md` | Data versions, environments, seeds, determinism, the pipeline in order, hashes |
| `docs/data_dictionary.md` | Variables |
| `docs/toy_data.md` | Running the pipeline on random toy data |
| `reports/tables/`, `reports/figures/` | Results |

The exploratory notebook that ADR-0011 and ADR-0012 mention is not included
(every result comes from the scripts), nor is
`reports/tables/reproducibility_stores.csv`, which records local run details;
`reports/tables/reproducibility_hashes.csv` holds every hash.

## Data

**No data are included.** The clinical table (ADNIMERGE) and the CSF SomaScan
7K matrix (Cruchaga lab, post-QC release of 20 June 2023) are available from
ADNI on request (https://adni.loni.usc.edu) under its Data Use Agreement. The
analysis used the ADNIMERGE file downloaded on 27 April 2026. Pathway
definitions (KEGG release 118, Reactome release 96) are downloaded by
`scripts/00_download_pathways.py` under each resource's own terms. The TabPFN
weights are downloaded from Prior Labs under their licence and run locally;
no data ever go to a remote service.

To run the code without ADNI access, generate random data in the same file
layout and run the pipeline on them: see `docs/toy_data.md`. Results on toy
data mean nothing.

## Installation

```bash
conda env create -f environment.yml
conda activate tfm-proteomics
pip install -e .
cp .env.example .env    # then set ADNI_DATA_DIR and, for TabPFN, TABPFN_MODEL_CACHE_DIR
pytest tests/ -q
```

## Running on ADNI data

The scripts are numbered in order. `docs/reproducibility.md` (§ 5) lists every
command with its overrides, the machine it ran on and its wall time. In short:

```bash
python scripts/00_download_pathways.py
python scripts/01_build_cohort.py
python scripts/01b_extract_covariates.py
python scripts/02_load_somascan.py
python scripts/02b_log2_transform.py
python scripts/02b_discover_batch_metadata.py
python scripts/03_map_pathways.py
python scripts/03b_make_splits.py
python scripts/03e_make_repeated_splits.py
python scripts/04c_build_outcomes.py
python scripts/05_build_masks.py
python scripts/05d_coexpression_masks.py
python scripts/04_train_baselines.py baseline.model=clinical_full   # also clinical_light, clinical_csf, coxnet, pca_cox, pc1_cox
python scripts/06_train_representations.py representation.arm=pae_cox   # also vae_cox
python scripts/07a_interval_comparators.py interval.model=logit_interval   # also hgb_interval
python scripts/07_run_tabpfn.py model.device=mps    # GPU recommended
python scripts/09_stability.py
python scripts/08_run_ablation.py
python scripts/08b_secondary_contrasts.py
python scripts/08c_secondary_metrics.py
python scripts/10_results_figures.py
python scripts/11_reproducibility_record.py reproducibility.mode=verify
```

The autoencoder arms, the stability analysis and TabPFN take hours; the rest
takes minutes on a laptop CPU.

## Acknowledgments

Data used in preparation of this work were obtained from the Alzheimer's
Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). As such,
the investigators within the ADNI contributed to the design and
implementation of ADNI and/or provided data but did not participate in the
analysis or writing of this report. A complete listing of ADNI investigators
can be found at:
http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf

Data collection and sharing for the Alzheimer's Disease Neuroimaging
Initiative (ADNI) is funded by the National Institute on Aging (National
Institutes of Health Grant U19AG024904). The grantee organization is the
Northern California Institute for Research and Education. In the past, ADNI
has also received funding from the National Institute of Biomedical Imaging
and Bioengineering, the Canadian Institutes of Health Research, and private
sector contributions through the Foundation for the National Institutes of
Health (FNIH) including generous contributions from the following: AbbVie,
Alzheimer’s Association; Alzheimer’s Drug Discovery Foundation; Araclon
Biotech; BioClinica, Inc.; Biogen; Bristol-Myers Squibb Company; CereSpir,
Inc.; Cogstate; Eisai Inc.; Elan Pharmaceuticals, Inc.; Eli Lilly and
Company; EuroImmun; F. Hoffmann-La Roche Ltd and its affiliated company
Genentech, Inc.; Fujirebio; GE Healthcare; IXICO Ltd.; Janssen Alzheimer
Immunotherapy Research & Development, LLC.; Johnson & Johnson
Pharmaceutical Research & Development LLC.; Lumosity; Lundbeck; Merck &
Co., Inc.; Meso Scale Diagnostics, LLC.; NeuroRx Research; Neurotrack
Technologies; Novartis Pharmaceuticals Corporation; Pfizer Inc.; Piramal
Imaging; Servier; Takeda Pharmaceutical Company; and Transition
Therapeutics.

## License

The code is released under the MIT License (`LICENSE`). It covers the code
only: the ADNI data, the pathway databases and the TabPFN weights keep their
own terms.
