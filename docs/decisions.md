# Decisions Log (ADRs)

This file records non-trivial architectural and methodological decisions.
Each entry is a short **ADR** (Architectural Decision Record).

## Format

```markdown
## ADR-NNNN — Descriptive title

**Date:** YYYY-MM-DD
**Status:** Proposed | Accepted | Rejected | Superseded by ADR-MMMM

### Context
What problem needs to be solved. What constraints apply.

### Decision
What was decided.

### Alternatives considered
Other options evaluated and why they were discarded.

### Consequences
What this decision implies (positive and negative). Risks.
```

## Rules

- **Sequential numbering** (ADR-0001, ADR-0002, …). Do not reuse numbers.
- **Do not edit accepted ADRs.** If a decision changes, create a new ADR that
  marks the previous one as *Superseded*.
- Any divergence from the original proposal requires an ADR before
  implementation.
- A new dependency in `environment.yml`/`pyproject.toml` → an ADR justifying it.

---

## ADR-0001 — Methodological source of truth

**Date:** 2026-04-21
**Status:** Accepted. Amended by ADR-0017.

### Context
The project has multiple documents describing methodology: the original proposal,
this decision log, `docs/methodology.md`, and an operational task list.
We need a clear hierarchy to avoid contradictions.

### Decision
Hierarchy of sources of truth:

1. **The original proposal** — high-level source of truth (question, objectives,
   global experimental design). Not modified. If something needs to change, it
   is recorded in this log.
2. **`docs/decisions.md` (this file)** — records all deviations and concrete
   decisions. Overrides the proposal if in conflict.
3. **`docs/methodology.md`** — operational expansion of methods. Must be
   consistent with 1+2.
4. **The task list** — operational tasks. Consistent with 1+2+3.

### Alternatives considered
Keep only the proposal as single source: rejected, does not reflect iterations.

### Consequences
- Any scope or method change is documented here before implementation.
- The advisor and the committee can follow the traceability of decisions.

---

## ADR-0002 - Environment baseline

**Date:** 2026-04-23
**Status:** Accepted

### Context
The project needs a reproducible but not over-pinned Python environment before
the pipeline has been exercised end to end.

### Decision
Use Python 3.11 as the baseline. `pyproject.toml` owns package dependencies and
tool configuration. `environment.yml` owns Conda environment creation and
delegates installation to `pip install -e ".[dev]"`. PyTorch is declared as a
normal dependency without a CUDA-specific pin. `rpy2` is optional because it
depends on the local R installation. `auton-survival` is deferred because its
legacy dependency metadata conflicts with the modern survival stack.

### Alternatives considered
Exact-pinning the full scientific stack now: rejected until early stages reveal
the real compatibility constraints.

### Consequences
The base environment should install more flexibly across machines. Exact pins
can be tightened later once the first pipeline stages run successfully.

---

## ADR-0003 — Pivot from plasma to CSF SomaScan as primary input tissue

**Date:** 2026-04-27
**Status:** Accepted

### Context

The original TFM proposal specified plasma SomaScan
7K (~6,900 aptamers, ~300–500 MCI subjects) from ADNI as the primary input
modality. This decision was motivated by clinical translatability: plasma is
non-invasive and scalable to population screening.

Verification of ADNI data availability in LONI IDA on 2026-04-27 revealed:

1. The dataset matching the proposal's description does not exist in plasma
   form. ADNI's publicly available plasma SomaScan in 2026 is limited to
   historical FNIH SomaScan 1.3K (~1,001 proteins, ADNI-1 era) or newer plasma
   proteomics datasets with substantially smaller MCI subsets (~120 subjects).
2. The cited Xi et al. 2026 Lancet eBioMedicine paper (48-protein plasma model,
   c-index ~0.69) cannot be verified as published. Closest matches in the
   literature use Luminex/xMAP or non-ADNI cohorts. The reference appears to be
   a misattribution introduced during proposal drafting and is removed.
3. The actually-available SomaScan 7K dataset in ADNI is **CSF**, not plasma:
   `CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC` released June 2023, 7,008
   aptamers post-QC, 708 baseline samples across ADNI1/GO/2.

Joining the Cruchaga matrix with ADNIMERGE (2026-04-27 release) confirms 403
MCI baseline subjects with usable CSF SomaScan, of which 170 converted to
dementia within available follow-up.

### Decision

Adopt **CSF SomaScan 7K (Cruchaga et al. 2023)** as the primary input modality.
The architectural research question — does a pathway-constrained autoencoder
produce more interpretable representations than VAE/LASSO — is tissue-agnostic
and is preserved unchanged.

The thesis title and motivation will reflect CSF, not plasma. The "non-invasive
screening" framing is removed from the introduction and listed among the
limitations.

This decision also resolves the question raised by the planned (placeholder)
ADR on "SomaScan platform: 7K vs 1.3K": the chosen platform is the SomaScan
7K assay v4.1 in CSF.

### Alternatives considered

- **Plasma SomaScan 1.3K (FNIH, ADNI-1).** Smaller feature space (~1,000
  proteins) constrains the autoencoder's expressive capacity and limits
  pathway coverage. Rejected.
- **Maintain plasma + restrict to ~120 MCI subjects** (newer plasma proteomics
  releases). Insufficient sample size for 5×3 nested CV with deep-learning
  representations. Rejected.
- **Multi-modal plasma + CSF.** Increases scope beyond TFM time budget;
  introduces multi-modality questions outside the architectural research
  question. Deferred as a future line.

### Consequences

**Positive.** Higher-quality signal: CSF directly reflects CNS protein dynamics
with substantially better signal-to-noise than plasma. Convergent evidence
is biologically more natural — CSF proteome → brain snRNA-seq
(SEA-AD) → brain neuropathology (ROSMAP) is a coherent multi-level chain
without the plasma-to-brain inferential leap. Sample size confirmed at N=403
MCI baseline (170 events), within the proposal's predicted range.

**Negative.** Loss of the "non-invasive screening" narrative — CSF requires
lumbar puncture and is not a population screening tool. Direct comparison with
the (unverified) Xi 2026 plasma benchmark is no longer meaningful. The benchmark
frame shifts to CSF SomaScan literature: Sung et al. STM 2023, Cruchaga et al.
preprint 2023, Sim et al. 2025. To be re-anchored in the state-of-the-art
positioning.

**Downstream stage adjustments.**

- Cohort construction (`build_cohort`): inclusion criterion now "MCI baseline
  with CSF SomaScan available" (replaces plasma).
- Covariates: the Aβ42/tTau/pTau181 baseline biomarkers come from the same CSF
  sample as the proteomics. Document that they are immunoassay measurements
  (Roche Elecsys via UPENN), not from the SomaScan run, to avoid feature
  redundancy with the proteomic vector.
- The "covariates baseline" arm of the ablation should clarify
  whether CSF Aβ/tau used as covariates are immunoassay values or
  aptamer-derived equivalents. Recommended: keep immunoassay (clinical-grade
  reference); evaluate aptamer-vs-immunoassay correlation as a sensitivity
  analysis (cf. Timsina et al. 2022).

---

## ADR-0004 — Acceptance of Cruchaga lab pre-applied QC; redefinition of CV sensitivity analysis

**Date:** 2026-04-27
**Status:** Accepted

### Context

The Cruchaga lab CSF SomaScan 7K dataset
(`Methods_CSF_SomaScan7K_Proteomic_Data_20230817`) ships with substantial QC
already applied:

- **SomaLogic-internal:** hybridization normalization → S1/S2/S3 normalization-
  group separation → median normalization → ANML reference normalization.
- **Cruchaga lab additional QC:** removed 291 aptamers via scale-factor filter;
  removed 18 aptamers with median cross-plate CV ≥ 0.15; replaced 1.93% of
  values with NA via 1.5×IQR outlier detection on log10 scale; removed 21+62
  subjects via 65% and 85% call-rate thresholds; removed 237 non-human and 23
  untargeted aptamers.
- **Final delivered matrix:** 7,008 analytes × 2,982 subjects across 5 cohorts;
  ADNI subset is 737 samples (708 baseline, 735 unique RIDs).

The proposal's preprocessing plan included a CV-based filtering step ("CV > 10%
threshold; sensitivity over 5/10/15%"). The Cruchaga QC has effectively
pre-applied a stricter version of this filter (CV ≥ 0.15 = 15%), making the
proposal's sensitivity analysis logically redundant with the source data.

### Decision

Inherit the Cruchaga QC as-is for the default pipeline. **Do not** re-apply
CV-based aptamer filtering on top of Cruchaga's filtering.

Redefine the CV sensitivity analysis. Instead of varying CV thresholds
(5/10/15%), the sensitivity question becomes: **does adding a cohort-specific
CV filter computed on ADNI MCI alone change the signature?** The contrast is
now "trust the multi-cohort QC" vs "tighten with cohort-specific
signal-to-noise". Both outcomes are scientifically informative.

### Alternatives considered

- **Inherit silently and skip CV sensitivity entirely.** Cleaner but loses one
  robustness check listed in the proposal. Rejected.
- **Re-filter at CV > 10% on top of Cruchaga.** Reduces feature count to
  ~5,000–6,000 but anchors the analysis at a threshold that contradicts the
  source data's QC. Methodologically muddier; introduces double filtering with
  unclear interpretation. Rejected.

### Consequences

- The default preprocessing operates on the 7,008-analyte matrix as
  delivered (after dropping non-human/non-protein analytes per ADR-0005 →
  7,005 analytes).
- The sensitivity analysis reformulates the CV question: compute
  per-aptamer CV across ADNI MCI baseline samples post-log2; apply at CV >
  0.15 and CV > 0.20 thresholds; compare downstream stability of selected
  pathways.
- The 1.93% NA values from IQR outlier replacement remain in the matrix and
  need explicit imputation handling. The preprocessing must add an imputation
  step (median per protein, fit on train fold only; ADR-0016).
- The proposal's claim of "filtering CV > 10% to ~2,000–3,000 features" no
  longer applies. Final feature count entering the autoencoder is **~7,005**,
  not ~2,500. Architectural implications for the Pathway-AE: input layer is
  roughly 2.5× wider than the proposal planned, and the regularization role of
  the pathway mask becomes more important (a limitation to report).

---

## ADR-0005 — Treatment of non-human, ungeneable, and multi-UniProt analytes

**Date:** 2026-04-27
**Status:** Accepted

### Context

Inspection of the Cruchaga analyte manifest (7,008 entries) reveals three
categories that require an explicit handling rule:

1. **Non-human analytes:** 2 HIV-targeting aptamers (HIV-1, HIV-2) plus 1
   generic non-protein entry retained intentionally by Cruchaga.
2. **Aptamers without gene symbol:** 15 entries with missing
   `EntrezGeneSymbol` (and 4 with missing `EntrezGeneID`). These have UniProt
   IDs but no clean gene-level annotation, blocking direct KEGG/Reactome
   mapping which uses gene symbols as keys.
3. **Multi-UniProt aptamers:** 78 entries whose UniProt field encodes multiple
   protein IDs (e.g. `P12345|Q67890`), corresponding to protein complexes,
   paralog families, or non-specific binding.

Each category requires a decision before the pathway mapping
(`build_pathway_mask`) can run. This decision also resolves the question raised by the planned
(placeholder) ADR on "Inclusion/exclusion of proteins without pathway".

### Decision

1. **Non-human / non-protein:** drop entirely from the input matrix when the
   SomaScan matrix is loaded. Retained only for completeness in raw artifacts
   (`data/interim/`);
   excluded from `data/processed/X.parquet`. Final analyte count: **7,005
   human protein aptamers**.
2. **Ungeneable aptamers (no gene symbol):** retain in the matrix; route to
   the `unassigned` node of the Pathway-AE. Document the count in
   the coverage report.
3. **Multi-UniProt aptamers:** "explode" — each multi-UniProt aptamer is
   treated as belonging to the **union** of pathways across all its
   constituent UniProt IDs. The pathway mask cell is set to 1 if any
   constituent UniProt belongs to the pathway. This preserves biological
   signal at the cost of slight over-coverage in pathway membership.

### Alternatives considered

- **Drop multi-UniProt aptamers.** Loses 78 features and disproportionately
  removes biologically meaningful complexes (heterodimer kinases, MHC
  complexes). Rejected.
- **Pick first UniProt arbitrarily.** Fast but arbitrary; results not
  reproducible across versions of the manifest if order changes. Rejected.
- **Treat each multi-UniProt aptamer as a separate "complex" pseudo-pathway.**
  Adds nodes to the latent space that don't correspond to KEGG/Reactome
  entities. Methodologically inconsistent with the architectural prior.
  Rejected.
- **Exclude proteins without any pathway membership** (the option named by the
  earlier placeholder ADR). Loses signal and breaks the design symmetry
  between VAE (which sees all proteins) and Pathway-AE. Rejected in favor of
  the `unassigned` node.

### Consequences

- Pathway mask construction must implement explosion logic
  explicitly. Test required: `test_multi_uniprot_explosion_correct` verifying
  that an aptamer with UniProts `[A, B]` belongs to pathway P iff A or B does.
- The coverage report must split coverage stats: with and without
  explosion, with and without unassigned-routing, to expose the impact of
  these decisions.
- The `unassigned` node in the Pathway-AE will receive ~15–80 inputs
  (depending on KEGG/Reactome final coverage). Its activation should be
  monitored as a sanity check; if it dominates SHAP rankings, the
  architectural prior is being undermined and a follow-up ADR is required.

---

## ADR-0006 — Stratification scheme for nested CV: APOE4 carrier dichotomization

**Date:** 2026-04-27
**Status:** Accepted. Amended by ADR-0024.

### Context

The original proposal specifies stratified
5-fold outer CV by `event × APOE4`, where APOE4 has three levels (0/1/2
alleles). This produces 6 strata.

The actual MCI cohort (post-filter B, see ADR-0007) has the following
distribution:

```
APOE4    0    1    2   Total
event=0  104  51   13   168
event=1  59   80   31   170
Total    163  131  44   338
```

The smallest cell (event=0, APOE4=2) contains 13 subjects. Distributed across
5 outer folds, the expected count per stratum-fold is **~2.6 subjects**. With
Poisson variance, individual folds will have 0–5 censored APOE4=2 subjects,
producing materially different APOE4 distributions across folds and unstable
test-set composition.

### Decision

Stratify outer 5-fold CV by **`event × APOE4_carrier`** (binary: 0 alleles vs.
≥1 allele). 4 strata total. The resulting distribution is:

```
carrier  0    1    Total
event=0  104  64   168
event=1  59   111  170
```

Smallest cell: 59 (~11.8 per fold). Robust.

Inner 3-fold tuning continues to use the same stratification scheme.

### Alternatives considered

- **Maintain 6 strata as planned.** Forces some folds into degenerate APOE4=2
  distributions. Rejected.
- **Stratify by event only (2 strata).** Simpler, but the marginal APOE4
  imbalance across folds is then approximate, not controlled. Acceptable but
  loses an axis of guaranteed balance. Rejected as inferior to the
  APOE4-carrier dichotomy.
- **Repeated 5-fold CV with multiple seeds.** Increases compute by 5×; the
  proposal's nested CV is already tight on budget. Rejected.

### Consequences

- The split builder (`make_nested_cv_splits`) takes
  `strat="event_x_apoe4_carrier"` as the default stratification key.
- APOE4 dose-response (0 vs 1 vs 2) becomes a **post-hoc subgroup analysis**
  (secondary), not a stratification axis. To be reported descriptively
  per fold.
- Test `test_stratification_approximate` in `tests/test_splits.py` must be
  updated to check the 4-cell scheme, not the 6-cell scheme.

---

## ADR-0007 — Follow-up filter: ≥24 months for censored only

**Date:** 2026-04-27
**Status:** Accepted

### Context

The original proposal specifies "≥24 months of follow-up" as an inclusion
criterion. The clause is ambiguous: it can be read as "all subjects need ≥24
months follow-up" or "censored subjects need ≥24 months follow-up; converters
keep their event regardless".

Empirical impact on the cohort:

- **No filter:** N=403, events=170 (42%), censored=233.
- **Censored ≥24mo only (filter B):** N=338, events=170 (50%), censored=168.
- **All ≥24mo (filter C):** N=259, events=91 (35%), censored=168.

Filter C drops 79 real conversion events (subjects who converted before 24
months) for a calendar-time rule that is not informative in a survival
framework. Survival models with censoring are designed to handle exactly this
situation: an early conversion is a real event regardless of whether the
subject was followed for an additional year afterwards.

Filter A retains subjects censored at e.g. 6 months who provide no usable
follow-up information for predicting conversion within a 24-month horizon,
introducing informative early censoring.

### Decision

Apply **filter B**: censored subjects must have ≥24 months of follow-up to be
included; converters (event=1) are included regardless of time-to-event.

Final cohort: **N=338, 170 events, 168 censored, 50% conversion rate.**

### Alternatives considered

- **Filter A (no filter).** 65 censored subjects with <24 months follow-up
  provide little information about within-24-month conversion risk and inflate
  the censored arm with non-informative subjects. Rejected.
- **Filter C (all ≥24mo).** Discards 79 real events. Methodologically wrong
  for survival analysis with censoring. Rejected.
- **Filter B with a more permissive threshold (≥18mo or ≥12mo).** Marginal
  gain in N at the cost of looser inclusion. Stay with the proposal's stated
  24-month criterion.

### Consequences

- Cohort inclusion logic (`build_cohort`):
  `(event == 1) | (event == 0 & time_months >= 24)`.
- The cohort statistics report
  (`reports/logs/cohort_stats.txt`) documents the 65 dropped subjects with a
  histogram of their censoring times for transparency.
- Test `test_cohort.py` adds case: every retained censored subject has
  `time_to_event_days >= 730`.
- The 50/50 event/censored balance is favorable for c-index estimation but
  should be reported transparently — ADNI is enriched for converters relative
  to community-based MCI populations, and this affects external
  generalizability of absolute predicted risks (calibration), though not of
  relative ranking (discrimination). To be discussed among the limitations.

---

## ADR-0008 — KEGG and Reactome version pinning

**Date:** 2026-04-28
**Status:** Accepted

### Context

The pathway download (`scripts/00_download_pathways.py`) is the only point in the
pipeline that talks to KEGG and Reactome servers. Every downstream task
(`02_preprocess`, `03_map_pathways`, `tests/test_pathway_mask`, ...) reads
exclusively from `data/external/pathways/`. We therefore need a fixed,
reproducible source for both databases, with version capture at download
time, before the download runs.

Three viable source families exist for each database:

- **KEGG:** (a) KEGG REST API (`https://rest.kegg.jp`), (b) MSigDB
  `C2:CP:KEGG_LEGACY` / `C2:CP:KEGG_MEDICUS`, (c) `gseapy.get_library`
  (Enrichr-mirrored).
- **Reactome:** (a) Direct download of the official flat files
  (`UniProt2Reactome_All_Levels.txt`, `ReactomePathways.txt`) plus
  ContentService for the release version, (b) MSigDB `C2:CP:REACTOME`,
  (c) Reactome ContentService REST.

KEGG has an academic-use license that prohibits redistribution of bulk
dumps; MSigDB requires an account and packages KEGG via a third party
(Broad). Reactome is freely redistributable (CC-BY 4.0) and ships
canonical flat files with explicit `release_version` metadata.

A separate question is gene-identifier unification. KEGG returns Entrez
IDs (`hsa:NNNN`); Reactome's UniProt2Reactome returns UniProt accessions;
the Cruchaga manifest uses `EntrezGeneSymbol` as the join key (ADR-0005).
Three-way mapping (UniProt ↔ EntrezGeneSymbol ↔ EntrezGeneID) is needed
once and should come from a versioned, freely redistributable source.

### Decision

1. **KEGG:** download via the **KEGG REST API**.
   - Version: `GET https://rest.kegg.jp/info/kegg` (parses the
     `Release` line; recorded verbatim in `MANIFEST.json` as
     `kegg_version`).
   - Pathway list: `GET https://rest.kegg.jp/list/pathway/hsa`
     (human pathways only).
   - Pathway ↔ Entrez gene mapping:
     `GET https://rest.kegg.jp/link/hsa/pathway`. Entrez IDs are
     converted to gene symbols via the HGNC mapping table (point 3) so
     the on-disk dump uses the same key as the Cruchaga manifest.
   - On-disk format: GMT (`pathway_id<TAB>name<TAB>gene_symbol1<TAB>...`)
     at `data/external/pathways/kegg_<version>.gmt`.

2. **Reactome:** download the **official flat files** plus the
   ContentService version endpoint.
   - Version: `GET https://reactome.org/ContentService/data/database/version`
     (recorded as `reactome_version`).
   - Pathway names: `https://reactome.org/download/current/ReactomePathways.txt`,
     filtered to `Homo sapiens`.
   - Pathway ↔ UniProt mapping:
     `https://reactome.org/download/current/UniProt2Reactome_All_Levels.txt`,
     filtered to `Homo sapiens`. UniProt accessions are converted to
     gene symbols via the HGNC mapping table (point 3).
     **`All_Levels` propagates membership up the Reactome pathway
     hierarchy**: a UniProt mapped to a leaf event also appears in every
     ancestor pathway. As a result, very general categories (e.g.
     `R-HSA-1430728` Metabolism, `R-HSA-162582` Signal Transduction) end
     up listing thousands of UniProts. We accept this on download and
     handle it downstream (see Consequences and ADR-0015).
   - On-disk format: GMT at
     `data/external/pathways/reactome_<version>.gmt`.

3. **Identifier mapping:** download the **HGNC complete set**
   (`https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt`),
   keep `symbol`, `entrez_id`, `uniprot_ids` and persist a long-format
   table at `data/external/pathways/id_mapping.parquet` with columns
   `uniprot`, `entrez_gene_symbol`, `entrez_gene_id`. The HGNC complete
   set is CC0 and stable; the file's HTTP `Last-Modified` header is
   recorded under `hgnc_download_date` in `MANIFEST.json`.

4. **Redistribution:** `data/external/pathways/` is treated as raw
   external data and remains in `.gitignore` (already covered by the
   blanket `data/**` rule). The KEGG academic-use license blocks any
   redistribution; Reactome and HGNC are CC-BY/CC0 but kept out of git
   for symmetry. Reproducibility comes from `MANIFEST.json` versions +
   the download script, not from a checked-in copy.

### Alternatives considered

- **MSigDB for both KEGG and Reactome.** Single source, consistent
  formatting, but requires Broad account credentials and re-mirrors the
  upstream sources with possible lag. Rejected as it adds an
  authentication step and an indirection without buying reproducibility
  beyond what the upstream sources already provide.
- **`gseapy.get_library('KEGG_2021_Human')` and `Reactome_2022`.**
  Trivial to call but the Enrichr snapshot is a frozen 2021/2022 dump;
  the version label is hard-coded in the library name and we cannot
  easily refresh it. Rejected; we want the current upstream release
  captured at download time.
- **Live REST calls from downstream tasks.** Convenient but breaks
  reproducibility (each test run could see a different KEGG release).
  Rejected by design: only `00_download_pathways.py`
  talks to upstream servers.
- **Use UniProt's ID Mapping REST service for the auxiliary mapping
  instead of HGNC.** UniProt's mapping is authoritative for UniProt ↔
  symbol but is rate-limited and asynchronous (job-poll style). HGNC
  ships a single TSV with all three keys, no auth, no rate limit.
  Rejected in favor of HGNC.

### Consequences

- The download script depends on three external endpoints: KEGG REST,
  Reactome (download + ContentService), HGNC public bucket. Each
  contributor needs network access at first install; after that the
  pipeline is fully offline.
- All gene-symbol joins downstream (the pathway mapping in particular)
  operate on the same symbol vocabulary as the Cruchaga manifest, with HGNC
  as the canonical mapping. Aptamers without `EntrezGeneSymbol` (≈ 15,
  ADR-0005) cannot be coverage-checked at download and are routed to the
  `unassigned` node by the pathway mapping.
- Multi-UniProt aptamers (ADR-0005) are *not* exploded at download: the
  pathway dumps store one row per pathway with its symbol set; explosion
  semantics live in `build_pathway_mask`.
- If KEGG REST is unreachable when a contributor sets up the project,
  the script fails loudly. Plan B (re-fetch from a KEGG mirror or a
  colleague's previously-downloaded GMT, validating against the same
  `kegg_version` recorded in `MANIFEST.json`) is documented in
  `00_download_pathways.py`'s module docstring; we do not version a
  fallback dump.
- Because `UniProt2Reactome_All_Levels.txt` propagates membership up the
  pathway hierarchy, downstream `build_pathway_mask` must
  apply an **upper-bound size filter** on pathway size. Without it,
  parent categories with thousands of members would dilute the
  Pathway-AE prior into a near-dense layer and undercut the
  architectural contribution. The exact upper-bound threshold is
  deferred to the pathway-mapping step (ADR-0015); the lower-bound filter
  (drop pathways with < 5 mapped aptamers) is already specified for it.

---

## ADR-0009 — Cohort frontier subject and N=339 vs ADR-0007 N=338

**Date:** 2026-05-07
**Status:** Accepted

### Context

The cohort builder (`build_cohort`) executed on the ADNIMERGE 27Apr2026 snapshot
yields **N=339** (170 converters, 169 censored), one subject above the
N=338 captured by ADR-0007 (170 converters, 168 censored).

Investigation identified the discrepancy as a single censored subject with
`time_to_event_days = 730` exactly — i.e. on the boundary of filter B's
`>= 730` rule. ADR-0007 specifies the inclusion criterion as
`(event == 1) | ((event == 0) & (time_to_event_days >= 730))`, under
which this subject is included. The N=338 reported in ADR-0007 appears
to derive from a marginally stricter interpretation of "≥24 months of
follow-up" (e.g. `> 730` strict, or month-rounded `>= 24.0` with monthly
units), under which the same subject was excluded.

Total cohort size before filter B is unchanged (403). All 12 cohort
schema and anti-leakage tests in `tests/test_cohort.py` pass. The
filter B subject drop count moves from 65 (ADR-0007) to 64 (current
implementation), exactly accounting for that subject crossing the boundary.

### Decision

Adopt **N=339** as the canonical cohort size for all subsequent stages.
The inclusion criterion `time_to_event_days >= 730` is preserved
verbatim from ADR-0007's specification text; no change to filter B
logic. Downstream stage targets and tests are updated to expect 339.

### Alternatives considered

- **Tighten filter B to `> 730`.** Would restore N=338 but contradicts
  the ADR-0007 specification text. Rejected as cosmetic and
  methodologically arbitrary; introduces a 1-day distinction that has
  no biological meaning.
- **Drop that subject manually.** Hard-codes a special case into the
  cohort builder. Rejected.
- **Re-derive the threshold in months instead of days** (e.g.
  `time_months >= 24.0` with months computed as
  `time_to_event_days / 30.4375`). Algebraically equivalent for most
  subjects but produces fractional-month boundaries that are harder
  to test and harder to interpret. Rejected.

### Consequences

- **Cohort:** N=339, 170 events (50.1%), 169 censored ≥730 days. Event
  rate essentially unchanged (50.3% → 50.1%).
- **Stratification (ADR-0006):** 4-cell `event × APOE4_carrier` strata
  marginally rebalanced; smallest cell remains comfortably above the
  10-per-fold threshold that motivated the dichotomization.
- **Documentation:** all project references to N=338 were updated to
  N=339 alongside this ADR. ADR-0007
  itself is left untouched (per the rule "do not edit accepted ADRs");
  the discrepancy is resolved by this ADR superseding the count
  specifically.
- **Reproducibility:** the boundary subject (730 days exact)
  is documented here so future runs landing on N=339 vs N=338 are
  immediately diagnosable.



  ## ADR-0010 — Treatment of Elecsys assay-saturated CSF biomarker values

**Date:** 2026-05-09
**Status:** Superseded by ADR-0018 (upper-bound Aβ42 only)

### Context

The covariate extraction (`extract_baseline_covariates`) on the ADNIMERGE
27Apr2026 snapshot revealed that **47 of 339 Aβ42 values (≈ 13.9%)** arrive as
strings encoding upper-bound assay saturation (e.g. `>1700`), and zero
values arrive as lower-bound saturation (`<X`). The current
parser strips the `>` / `<` prefixes and coerces the remaining number
to float, so a value reported as `>1700` lands in
`covariates_baseline.parquet` as the float `1700.0`.

This count (≈ 14%) closely matches the **expected Aβ42 missingness**
documented in ADR-0003 and the earlier planning notes, which were
based on older ADNIMERGE snapshots that reported saturated values as
NaN. The non-MCAR pattern flagged in those notes (≈ 4% missingness in
event=1 vs ≈ 24% in event=0, reflecting that Aβ42 measurement was
prioritized in symptomatic subjects) has not disappeared in the
27Apr2026 snapshot — it has been **recoded from NaN into upper-bound
saturated strings**. The structural information bias is unchanged;
only the storage format changed.

The implication for downstream modeling is non-trivial. Aβ42 in CSF
is a biomarker where **low values indicate amyloid pathology** (the
peptide aggregates into brain plaques and is depleted in CSF). The
47 saturated subjects are therefore concentrated among
amyloid-negative, biologically healthier subjects. If their values
flow into the clinical + CSF Cox baseline as plain
floats anchored at 1700.0, the model sees a degenerate cluster of 47
subjects at exactly the same value, which:

- creates an artificial "spike" at the upper end of the Aβ42
  distribution that no real biology produces;
- is silently learned as a meaningful feature by Cox / autoencoder
  models that have no way to distinguish a saturated value from a
  precise one;
- contradicts the no-imputation-outside-fold rule indirectly, because
  the parser is effectively imputing "the value is exactly 1700" for
  all saturated subjects, before any fold has been drawn.

A decision is required before the clinical + CSF baseline,
which is the model ADR-0003 explicitly identifies as the hardest
baseline to beat and the one whose result determines whether the
proteomic contribution is meaningful.

### Decision

Treat Elecsys assay-saturated CSF biomarker values (`>X` and `<X`
strings) as **missing data** in `covariates_baseline.parquet`. The
parser is updated so that:

- Lower-bound saturated strings (`<X`) become `NaN`.
- Upper-bound saturated strings (`>X`) become `NaN`.
- Numeric strings within the linear range of the assay are coerced to
  float as before.
- The audit log continues to report the count of stripped lower-bound
  and upper-bound values per CSF column, so the recoding is fully
  traceable.

These NaNs are then handled identically to any other missing
covariate: imputed inside the outer training fold (median for
continuous, mode for categorical) in every model. **No
imputation is applied at extraction.**

The underlying biological information of "this subject is at least
above the assay upper limit" is acknowledged as lost under this
decision. The cost is judged acceptable for the reasons in
"Consequences" below.

### Alternatives considered

- **Option 1 — keep parsed floats as-is** (the current parser
  behavior). Introduces a silent 47-subject artificial cluster at
  exactly 1700.0, indistinguishable to downstream models from a real
  measurement of 1700.0. The bias is undocumented from the model's
  perspective and biases the most decision-critical baseline (clinical +
  CSF). **Rejected as the worst of the three options because it
  buries the issue.**
- **Option 3 — preserve numeric values plus a binary saturation
  indicator** (`abeta42_saturated_high` ∈ {0, 1}). Methodologically
  the most rigorous: preserves the directional information ("at least
  1700") and lets the model learn a separate coefficient for the
  saturation effect. Rejected for this thesis because of compounded
  operational costs documented in the deliberation:
  - schema growth (13 → 14+ covariate columns, propagating to tests,
    documentation, and downstream stage interfaces);
  - imputation ambiguity for the indicator when the underlying value
    is itself NaN (no principled choice between "0", "mode", or
    "leave NaN" — each leaks slightly different information);
  - near-perfect collinearity between `abeta42 == 1700` and
    `abeta42_saturated_high == 1`, producing identifiability warnings
    in Cox / scikit-survival that must not be silenced without
    justification;
  - reduced comparability with published Aβ42 coefficients in the CSF
    SomaScan literature (Sung 2023, Cruchaga 2023, Sim 2025), none of
    which model saturation as a separate covariate;
  - mandatory sensitivity analysis re-running the full ablation with
    and without the indicator, doubling the ablation's compute cost on a
    nested-CV pipeline that is already tight.
  Option 3 is preserved as a deferred sensitivity analysis (see
  Consequences) so the methodological rigor is not lost; it is only
  not the default pipeline.

### Consequences

**Positive.**
- Restores the Aβ42 missingness pattern documented in ADR-0003 and the
  earlier planning notes (≈ 14% overall, asymmetric across event
  classes), making the actual missingness visible in the report
  rather than disguised as a degenerate cluster.
- Pipeline continues with one column per biomarker; schema, tests,
  and stage interfaces unchanged at 13 covariate columns.
- Fold-level imputation handles saturated values uniformly with all
  other NaNs — single mechanism, no per-variable special cases, no
  identifiability problems.
- Defensible in a single sentence among the limitations: *"47 Aβ42
  values (≈ 14%) fell outside the linear range of the Elecsys
  immunoassay; consistent with prior ADNI snapshots that reported
  these values as missing, they were treated as NaN and imputed
  inside the outer training fold as any other missing covariate."*

**Negative.**
- The directional information "at least above the upper assay limit"
  is lost. For Aβ42 specifically, this information would identify
  47 amyloid-negative subjects, a biologically meaningful subgroup.
  We accept this loss because (i) imputation of upper-saturated
  values via the train-fold median will land in a high-but-finite
  range that preserves the qualitative signal "this subject has high
  Aβ42", and (ii) the alternative (Option 3) carries operational
  costs that outweigh the marginal informational gain.
- Aβ42 imputation now affects ≈ 14% of cohort values rather than
  ≈ 0%, increasing the influence of the imputation choice on
  downstream baselines. This is documented and quantified, not
  hidden.

**Stage-level adjustments.**

- **Covariate extraction (`src/tfm/data/adni.py`).** The Elecsys parser is
  updated so that strings matching `^[<>]\s*-?\d+(\.\d+)?$` return
  `NaN` (not the stripped float). The audit return continues to
  report counts of lower-bound and upper-bound saturated values per
  column. The function's docstring documents that saturated values
  are intentionally mapped to NaN per ADR-0010.
- **Tests (`tests/test_covariates.py`).** Update synthetic fixtures:
  a subject with `ABETA == "<8.0"` now expects `abeta42 == NaN`
  (not 8.0). A subject with `ABETA == ">1700.0"` now expects
  `abeta42 == NaN` (not 1700.0). The audit count for that fixture's
  lower- or upper-bound stripping increments by 1 regardless of
  whether the parsed value is float or NaN — counting is independent
  of the recoding decision. Add a test
  `test_saturated_values_are_nan` that exercises this behavior
  explicitly.
- **`reports/tables/missingness.csv`.** After re-running the extraction,
  the `abeta42` row will move from ≈ 0% missing to ≈ 14% overall,
  with the asymmetric event-stratified pattern restored. The
  extraction log "DEVIATION" flag for `abeta42` should disappear,
  since the observed missingness will now match the ADR-0003
  expectation. A note referencing ADR-0010 should appear in the log
  header explaining the recoding.
- **Clinical + CSF baseline and full model with covariates.** No
  change in their logic. The fold-level
  median imputation already specified handles the new NaNs without
  modification. Document in the methods section that Aβ42 imputation
  affects ≈ 14% of values and is performed inside the outer training
  fold.
- **Sensitivity analysis.** Add an explicit sensitivity
  variant that reruns the clinical + CSF baseline (and optionally the
  ablation row) using **Option 3** (saturated values
  preserved as floats with a binary saturation indicator). Compare
  the resulting C-index and Aβ42 coefficient interpretation against
  the default (Option 2) pipeline. This preserves the methodological
  rigor that Option 3 would have given by default, without paying
  its operational cost in the main pipeline.
- **tTau and pTau181.** The current 27Apr2026 snapshot reports zero
  saturated values for both (per the extraction audit). The parser
  recoding rule applies symmetrically, so if a future snapshot or a
  different cohort introduces saturated tTau or pTau181 values, they
  will be handled identically without further changes to ADR or
  code.

**Reproducibility.** Future runs on snapshots that report saturated
values directly as NaN (instead of as `>X` strings) will produce
identical post-parser output, since the recoding maps both
representations to the same NaN. Future runs on snapshots that
report saturated values as plain floats (e.g. raw `1700.0` with no
prefix) will silently treat them as real measurements; this risk is
mitigated by the parser audit log, which records the count of
prefix-stripped values per run, and any sudden change in this count
between snapshots should trigger investigation.

---

## ADR-0011 — Notebook execution tooling as dev-only dependencies

**Date:** 2026-05-10
**Status:** Accepted

### Context

The exploratory data analysis produces a notebook
(`notebooks/01_eda_adni.ipynb`) that must *"execute
top-to-bottom on a fresh kernel without errors"*. The notebook itself
is not pipeline (a project rule: notebooks are not pipeline) — any
artifact that goes into the thesis is reproducible through scripts —
but the EDA explicitly bypasses `scripts/` because it is
exploratory rather than canonical pipeline output.

The current `tfm-proteomics` environment carries `nbformat` and
`jupyter_core` but lacks the execution stack required to run an
`.ipynb` end-to-end (`ipykernel`, `nbclient`, `jupyter_client`,
`nbconvert`). Without these, that requirement cannot be verified
programmatically, and contributors cannot re-run the EDA notebook
locally as a sanity check.

### Decision

Add three packages to `[project.optional-dependencies].dev` in
`pyproject.toml`:

- `ipykernel>=6.29` — provides the Python kernel used by
  `nbclient`/`jupyter`.
- `nbclient>=0.10` — programmatic notebook execution; used by CI and
  by the EDA's "execute on fresh kernel" check.
- `nbconvert>=7.16` — needed for human-readable exports of the
  exploratory notebooks (e.g. HTML or PDF for the thesis appendix).

These are **dev-only** (`pip install -e ".[dev]"`) and are not part
of the runtime dependency set. The production pipeline
(`scripts/0X_*.py`) never imports them.

### Alternatives considered

- **Keep them out of `pyproject.toml`; rely on contributors having
  jupyter system-wide.** Rejected as fragile: silently passes on
  some machines and fails on the CI image and on fresh Conda envs
  built from `environment.yml`.
- **Add a full `jupyter` meta-package.** Pulls in JupyterLab,
  Notebook server and friends — unnecessary surface area for an
  exploratory-notebook execution role. Rejected in favor of the
  minimal trio above.
- **Replace the notebook with a script.** Contradicts the EDA's role
  ("exploratory, not pipeline") and the project's notebook
  policy. Rejected.

### Consequences

- `pyproject.toml` declares `ipykernel`, `nbclient`, and `nbconvert`
  under `[project.optional-dependencies].dev`. `environment.yml` is
  unchanged because it already chains through `pip install -e
  ".[dev]"`.
- The EDA notebook (and any future exploratory notebook) can verify
  top-to-bottom execution via `nbclient`/`jupyter execute`.
- No methodological consequence: the deps are runtime tooling for
  notebooks, not part of the analysis chain.

---

## ADR-0012 — nbstripout as a git filter rather than a pre-commit hook

**Date:** 2026-05-13
**Status:** Accepted

### Context

The initial environment setup configures `nbstripout` as a `pre-commit`
hook (see `.pre-commit-config.yaml`, `kynan/nbstripout` entry). In
that mode, every `git commit` that touches a `.ipynb` triggers
`nbstripout` to **rewrite the file in place on disk**, stripping
`outputs`, `execution_count`, and metadata before the commit
proceeds. The working copy on disk ends up identical to the
output-less version that gets committed.

For lightweight EDA notebooks this is invisible. For expensive
notebooks — the EDA notebook `notebooks/01_eda_adni.ipynb` already
takes several minutes to run end-to-end on a fresh kernel, and
future stages (single-cell pseudo-bulk, SHAP) will produce notebooks
whose outputs cost minutes to hours to
regenerate — this means a routine commit silently destroys local
outputs the contributor was actively using as working context.
Re-running the kernel to recover them is wasted compute and breaks
the "edit ↔ commit ↔ keep working" loop.

`nbstripout` supports an alternative installation mode as a **git
clean filter**: stripping happens on `git add` / `git commit` as
the file is staged into the index, but the working copy on disk is
untouched. Git stores the output-less version; the contributor's
local file keeps its outputs. This is the mode `nbstripout`
upstream documents as the default recommendation
(`nbstripout --install`).

### Decision

Run `nbstripout` as a **git clean filter**, not as a pre-commit
hook. Concretely:

1. Remove the `kynan/nbstripout` entry from
   `.pre-commit-config.yaml`. The remaining hooks (`ruff`, `black`,
   `check-yaml`) are unaffected.
2. Add a `.gitattributes` file at the repo root declaring:

   ```
   *.ipynb filter=nbstripout
   *.ipynb diff=ipynb
   ```

   This is versioned and committed; it tells every clone that
   `.ipynb` files go through the `nbstripout` filter when staged.
3. Each contributor must run `nbstripout --install` once per local
   clone. This registers the `filter.nbstripout.clean` and
   `filter.nbstripout.smudge` commands in `.git/config`, which is
   **not** versioned. The step is documented in the README's
   "Quick setup" block, right after `pre-commit install`.

`nbstripout` itself remains declared as a dev dependency (it is
already in `pyproject.toml` `[project.optional-dependencies].dev`).

### Alternatives considered

- **Keep `nbstripout` as a pre-commit hook.** Rejected: it
  rewrites the working copy on disk and destroys local notebook
  outputs on every commit. The cost of regenerating those outputs
  grows quickly as the project moves past the EDA (SHAP,
  single-cell pseudo-bulk).
- **Replace `.ipynb` files with Jupytext-paired `.py` / `.md`
  representations.** Jupytext stores notebooks as text and avoids
  the output-vs-source coupling entirely. Rejected as overkill for
  a solo TFM: it adds a second dependency, a pairing config, and a
  divergence between the notebook the contributor edits and the
  text representation that ends up in git. The clean-filter
  approach achieves the same git-side property (no outputs
  committed) without changing the on-disk format.
- **Manually clear outputs before committing
  (`jupyter nbconvert --clear-output`).** Rejected: relies on
  discipline, not infrastructure; one forgotten step pollutes git
  history with binary-ish base64 image blobs.

### Consequences

**Positive.**
- Expensive notebook outputs survive `git commit`. The
  "edit notebook → commit → keep iterating with outputs visible"
  loop works as expected.
- Git history stays clean: stored `.ipynb` files contain no
  `outputs` or `execution_count`, matching the previous behavior
  from the contributor's point of view.
- One less hook in the pre-commit chain, marginally faster
  commits.

**Negative.**
- The `nbstripout --install` step lives in `.git/config` and is
  **not** captured by `.pre-commit-config.yaml` or `environment.yml`.
  A contributor who clones the repo and skips this step will see
  `.ipynb` files committed with their outputs intact, polluting
  git history. Mitigations:
  - Documented prominently in the README "Quick setup" block.
  - `nbstripout --install` is idempotent and safe to re-run, so
    "did you run it?" is the first thing to check if a notebook
    commit shows unexpected diff size.
- No CI enforcement of "no outputs in committed notebooks" yet. If
  this becomes a recurring issue, a future ADR can add a CI check
  (e.g. `nbstripout --is-installed` as a guard, or a CI step that
  runs `nbstripout --check` on the committed `.ipynb` blob).

**Stage-level adjustments.**

- **Environment setup.** The declared `.pre-commit-config.yaml`
  output changes: it now lists `ruff`, `black`, `check-yaml`, and
  **does not** include `nbstripout`, which is configured as a git filter
  (`.gitattributes`), not as a hook.
- **README.md.** The "Quick setup" block adds
  `nbstripout --install` immediately after `pre-commit install`,
  with a one-line note that it registers the git clean filter
  locally.

**No methodological impact and no impact on tests.** This is a
contributor-experience change about how `.ipynb` files are
serialized at commit time. The pipeline, the cohort, the survival
models, and the test suite are untouched.


## ADR-0013 — Reference-based parametric ComBat without protective covariates

**Date:** 2026-05-17
**Status:** Accepted

### Context

The ComBat step corrects technical batch effects from plate-level processing variation
before downstream representation learning. The Cruchaga delivery distributes
the 339-subject cohort across 36 SomaScan plates (`PlateId` column, 8-character
alphanumeric, e.g. `P0029625`), located in the leading non-aptamer columns of
`CruchagaLab_CSF_SOMAscan7k_Protein_matrix_postQC_20230620.csv`. No separate
sample-information file or run-date / slide-id column ships with the delivery;
`EXAMDATE` is the clinical CSF exam date, not the assay run date, and is not
used as a batch variable.

A plate audit (`reports/logs/plate_distribution.txt`,
`reports/figures/stage2_plate_distribution.pdf`) characterized this batch
structure over the N=339 cohort:

- 36 plates; mean 9.4 samples/plate, median 10, min 5, max 14, sd 2.3.
- **14 of 36 plates carry fewer than 10 cohort subjects**, which is the regime
  in which ComBat's empirical-Bayes prior pooling becomes critical for
  stability.
- Three independence tests, with Pearson χ² confirmed by 5,000-permutation
  Monte Carlo p-values (necessary because 39–144 of the contingency cells had
  expected count < 5):
  - plate × event: p_MC = 0.625
  - plate × APOE4_carrier: p_MC = 0.901
  - plate × stratum (4-cell ADR-0006 axis): p_MC = 0.611
  All three are decisively non-significant. Plates are not confounded with the
  outcome or with the stratification axis.
- One plate (`P0029620`) carries 7 converters and 0 censored subjects. Under
  the marginal conversion rate this composition is plausible by chance
  (expected count of plates with extreme composition across 36 plates of
  average size ≈ 0.1–0.3), and the aggregate χ² confirms it does not move the
  global signal. Treated as observed tail, not structural finding.

This combination — clean separation of batch from outcome, but small per-plate
n — pins down the methodological space for the batch correction.

Two additional constraints frame the decision:

1. ADR-0001 mandates that all transformations using data statistics be fit on
   the train fold of the outer CV only and applied to test ("reference-based"
   semantics). ComBat is the first stage in the pipeline with non-trivial
   leakage risk.
2. Including the outcome `event` as a protective covariate (`mod` in ComBat
   parlance) is the standard remedy for outcome-batch confounding. With test
   folds, however, including `event` in `mod` is methodologically incoherent:
   the test set's event labels are the prediction target and must not
   influence the transformation applied to it.

### Decision

1. **Parametric reference-based ComBat without protective covariates.**
   `apply_combat` is fit on the train fold only, then applied to test using the
   train-derived parameters. No `mod` covariates are passed. The empirical-
   Bayes prior is parametric (default), not non-parametric, because the latter
   offers no methodological advantage in this setting and is one to two orders
   of magnitude slower with 36 batches.

2. **Plates are kept as-is — no merging of small plates.** Aggregating the 14
   small plates into a synthetic `small_plates` super-batch would mix plates
   processed on different days, with different reagent lots, into a single
   batch label. This introduces a new artificial batch effect to "fix" an
   inconvenience (unstable EB prior) that the EB pooling itself partially
   mitigates.

3. **Novel-test-plate policy: global location shift only.** When a test fold
   contains a sample whose plate did not appear in the corresponding train
   fold, no plate-specific γ/δ adjustment is applied. Only the global mean
   shift induced by the reference batch is applied. The rule is "if the
   per-plate bias cannot be estimated from train, it is not applied at test."
   This will happen in practice given 14 small plates and 5 outer folds; the
   probability that the smallest plate (n=5) has all subjects in some train
   fold is ≈ 0.31 per fold.

4. **Reference batch heuristic: the largest plate in the train fold.** Using a
   reference batch is what makes the location/scale parameters identifiable;
   using the largest train plate is the conventional choice and the most
   stable in this setting.

5. **Library: `inmoose.pycombat` (parametric mode).** Selected over
   `neuroCombat` because `inmoose.pycombat` is the modern actively-maintained
   fork of the original pycombat with explicit `ref_batch` support and a
   fit/transform-separable API that maps cleanly onto the train/test contract
   above. Exact version is pinned in `pyproject.toml` at implementation time.

6. **Sensitivity variant added to the ablation.** The ablation adds
   an explicit "no-ComBat" row, evaluating whether the correction materially
   affects downstream pathway stability. This is motivated by the strong
   upstream normalization already applied by SomaLogic (ANML) and the
   Cruchaga lab; it is plausible that ComBat is decorative in this dataset,
   and the sensitivity row quantifies that.

### Alternatives considered

- **`mod = event`.** Rejected on two grounds: (a) plate × event is decisively
  non-confounded (p_MC = 0.625), so no protection is needed; (b) including
  event in the transformation is incoherent at test time, where the event
  labels are the prediction target.
- **`mod = APOE4_carrier`.** Rejected on the same first ground (p_MC = 0.901).
  Adds modeling complexity without protective benefit.
- **Merging small plates into a super-batch.** Rejected; see decision #2.
- **Non-parametric ComBat.** Rejected; high computational cost, no expected
  gain on this batch structure.
- **Skipping ComBat entirely as the default.** Rejected as the default because
  it would leave any residual plate effects in the data uncorrected. Adopted
  as a sensitivity variant instead (decision #6).
- **Nearest-train-plate assignment for novel test plates.** Rejected; the
  "nearest" criterion either uses biological signal (leakage) or requires an
  arbitrary distance metric that is hard to defend.
- **Excluding novel-plate test samples from the fold.** Rejected; introduces
  non-random bias in the C-index estimator by systematically excluding
  small-plate subjects from evaluation.

### Consequences

- **The batch-correction specification is updated** to reflect the new
  prerequisite on `data/interim/batch_metadata.parquet` from the plate audit,
  the concrete
  library and contract, the novel-batch test-time policy, and the cross-
  reference to this ADR.
- **`apply_combat` function contract** is now:
  `apply_combat(X_train, batch_train, X_test, batch_test, ref_batch=None) -> (X_train_adj, X_test_adj)`.
  If `ref_batch=None`, the function picks the largest train plate as
  reference. The function never reads from test for parameter estimation;
  this is enforced by `test_combat_no_leakage`. Additional tests cover the
  novel-batch policy and reference-batch preservation.
- **NaN handling.** The 2.33% NaN cells inherited from Cruchaga's upstream IQR
  outlier replacement must survive ComBat. The implementation
  preserves the NaN mask: if the chosen `inmoose.pycombat` version does not
  natively support NaN, the wrapper imputes per-fold for parameter estimation
  only and restores NaN positions in the output. The "real" imputation for
  downstream modeling remains in the fold-aware imputation step (ADR-0016),
  as previously specified.
- **`pyproject.toml`** gains `inmoose` as a runtime dependency under the core
  dependency group. Exact pin recorded at implementation time.
- **Ablation row gained**: "Pathway-AE + DeepSurv + no-ComBat
  preprocessing" alongside the standard pipeline row, with the same metric
  protocol (C-index + bootstrap 95% CI, time-dependent AUC at 24/36/48 mo).
- **The methods write-up** documents the discovery (plate audit) and this
  decision chain explicitly. The transparent absence of plate-outcome
  confounding is a methodological strength worth surfacing; many SomaScan-
  based survival papers omit this check.

---

## ADR-0014 — In-tree parametric ComBat implementation (supersedes ADR-0013 decision #5)

**Date:** 2026-05-18
**Status:** Accepted

### Context

ADR-0013 decision #5 specified `inmoose.pycombat` (parametric mode) as the library
backing the ComBat step. First-pass implementation on the project's
Windows dev environment (`tfm-proteomics` conda env, Python 3.11) revealed:

1. `inmoose` ships **only source distributions** on PyPI across every released
   version (0.1.0 – 0.9.1 inclusive; verified against the PyPI JSON release
   index on 2026-05-18). No prebuilt wheels exist for any Python version or
   platform.
2. Building `inmoose` from source on Windows requires Microsoft Visual C++ 14.0+
   Build Tools, which are not installed on the dev machine (no `cl.exe`, no
   Visual Studio install).
3. Drop-in alternatives evaluated:
   - `neuroCombat` — also source-only on PyPI; same MSVC requirement.
   - `pycombat` 0.20 (older lineage) — pure-Python wheel available, but its
     API does not expose the modern `ref_batch` semantics ADR-0013 #4 depends
     on and would still require a wrapping layer of comparable complexity.

The cost of installing MSVC Build Tools (~6 GB, several minutes) is bearable
for a single contributor but represents a recurring per-collaborator setup tax
for what is ultimately a ~200-line numerical algorithm. More importantly,
ComBat is the most leakage-prone step in the entire pipeline — train/test
fit/transform separability is a non-negotiable correctness property — and
delegating that property to an external library trades clarity for opacity.

### Decision

Implement parametric reference-based ComBat directly in
`src/tfm/data/preprocessing.py`, following the algorithm in Johnson, Li &
Rabinovic (Biostatistics 2007) and the reference-batch extension as adopted
by the `sva` R package. No external ComBat dependency is introduced.

The function contract from ADR-0013 is preserved verbatim:

- **Signature:** `apply_combat(X_train, batch_train, X_test, batch_test,
  ref_batch=None) -> (X_train_adj, X_test_adj)`.
- **Reference batch heuristic:** largest train plate (ADR-0013 decision #4).
- **Novel-test-plate policy** (ADR-0013 decision #3): if a test plate is
  absent from `batch_train`, no plate-specific γ/δ adjustment is applied.
  In the reference-based parametrization where the reference batch is
  preserved exactly, the implied "global location shift" is **zero**, so
  novel-plate test samples pass through unchanged. This is the natural
  reading of "if the per-plate bias cannot be estimated, do not apply it"
  in a frame anchored at the reference.
- **Parametric EB shrinkage** (ADR-0013 decision #1), with ref-batch
  parameters fixed at `γ* = 0, δ²* = 1` by construction (skips EB for the
  reference batch). This is what makes train subjects on the reference batch
  exactly unchanged.
- **No `mod` covariates** (ADR-0013 decision #1) — plate × outcome is
  decisively non-confounded per the plate-audit tests.
- **NaN handling:** per-protein train-fold medians impute missing cells for
  parameter estimation; the input NaN mask is restored bit-for-bit in the
  output. Real imputation for downstream modeling remains in the fold-aware
  imputation step (ADR-0016).

Internal structure (private helpers, not part of the public contract):

- `_fit_combat_params(X, batch, ref_batch)` — fits `α̂, σ̂, γ*, δ²*` on a
  matrix-with-batch input, with no awareness of any held-out set. Returns a
  frozen `_ComBatParams` dataclass.
- `_apply_combat_params(X, batch, params)` — applies fitted parameters to
  arbitrary matched-shape input. Used twice by `apply_combat`: once to
  transform `X_train` and once to transform `X_test`.

This separation makes the leakage contract explicit at the type level: the
test-time call cannot reach `X_train` (it sees only `params`), and the fit-time
call cannot reach `X_test` (it is not in scope).

### Alternatives considered

- **Install MSVC Build Tools and keep `inmoose`.** Rejected; recurring
  per-collaborator setup cost for a single algorithm, and adds an external
  surface for the most correctness-critical step in the pipeline.
- **`pycombat` 0.20 (pure-Python wheel).** Rejected; older API lineage, no
  `ref_batch` parameter, would require a wrapping layer of comparable
  complexity to the in-tree implementation.
- **`neuroCombat`.** Rejected; also source-only on PyPI — same Windows
  compile blocker as `inmoose`.

### Consequences

- **`inmoose` is NOT added to `pyproject.toml`.** The ComBat step introduces zero
  new runtime dependencies; the implementation uses only `numpy`, `pandas`,
  and `scipy`, all of which are already declared.
- **Full control over the leakage contract.** The `_fit_combat_params` /
  `_apply_combat_params` separation is explicit in our code;
  `test_combat_no_leakage` exercises it directly against a fit on the
  concatenation of train and test as the failure scenario.
- **Numerical correctness test added** beyond the five contract tests
  specified for the ComBat step:
  `test_combat_recovers_synthetic_batch_effects` generates a synthetic
  fixture with explicit per-batch γ and δ effects, runs `apply_combat`, and
  verifies that the recovered γ̂ and δ̂ approach the truth within the
  shrinkage tolerance imposed by the EB priors. Guards the algorithm itself
  against silent numerical regressions.
- **Maintenance.** The ComBat algorithm is stable since 2007; the in-tree
  implementation is ~200 lines, fully typed and tested. Future deviations
  (non-parametric mode, with-covariates extension) are explicit code changes
  rather than library upgrades.
- **Reproducibility.** No transitive native dependencies; identical numerical
  output across Linux / macOS / Windows.
- **Remaining ADR-0013 decisions are preserved.** This ADR supersedes **only
  decision #5** (library choice). The parametric / no-`mod` / largest-train-
  plate / novel-batch-global-shift / no-ComBat sensitivity-row decisions
  (ADR-0013 #1, #2, #3, #4, #6) remain in force unchanged.
- **Methods write-up.** The "library: inmoose.pycombat" line in the
  preliminary draft is replaced with "library: in-tree implementation
  following Johnson, Li & Rabinovic (2007) with the sva-style reference-batch
  extension". The methodological narrative is otherwise unchanged.

---

## ADR-0015 — Upper-bound pathway size filter in the pathway mapping

**Date:** 2026-05-21
**Status:** Accepted

### Context

ADR-0008 §Consequences explicitly defers the upper-bound pathway-size
threshold to the pathway mapping because the impact can only be assessed once the
mapping has actually been computed against the Cruchaga manifest. The
motivation is structural: Reactome's `UniProt2Reactome_All_Levels.txt`
propagates UniProt membership up the pathway hierarchy, so general
parent categories (Immune System, Signal Transduction, Metabolism, …)
accumulate thousands of members. Without an upper-bound cap, those
parents would dilute the Pathway-AE prior into a near-dense layer and
undercut the architectural contribution that motivates the entire
thesis. The evidence is therefore surfaced first and this ADR written from
it, rather than picking a number unilaterally.

The pathway-mapping implementation was run once on the full
`aptamer_meta.parquet` (7,005 aptamers) with `min_size = 5` and
`max_size = None` (no upper-bound) to gather the evidence:

- Total kept pathways under `min_size = 5` alone: 2,191
  (994 of the 3,185 input pathways drop below the lower-bound).
- `size_in_mask` quantiles over the kept-pathway block:
  p50 = 20, p75 = 43, p90 = 87, p95 = 132, p99 = 369, max = 1,504.
- Top-10 pathways by `size_in_mask` are exclusively hierarchical
  Reactome parents:

  ```
  R-HSA-168256     Immune System                                1504
  R-HSA-162582     Signal Transduction                          1359
  R-HSA-1643685    Disease                                      1115
  R-HSA-392499     Metabolism of proteins                       1067
  R-HSA-1430728    Metabolism                                   1019
  R-HSA-168249     Innate Immune System                          792
  hsa01100         Metabolic pathways - Homo sapiens (human)     764
  R-HSA-597592     Post-translational protein modification       762
  R-HSA-1266738    Developmental Biology                         758
  R-HSA-5663205    Infectious disease                            667
  ```

- Candidate-cutoff scan (`max_size` ∈ {100, 150, 200, 250, 300,
  500, 1000, ∞}):

  ```
  max_size   n_kept  dropped_above  aptamer_coverage  Δ vs uncapped
  -------    ------  -------------  ----------------  -------------
       100    2016        175            70.61%          -6.56 pp
       150    2106         85            74.36%          -2.81 pp
       200    2146         45            75.73%          -1.44 pp
       250    2154         37            75.99%          -1.18 pp
       300    2158         33            75.99%          -1.18 pp
       500    2176         15            77.09%          -0.08 pp
      1000    2186          5            77.13%          -0.04 pp
       inf    2191          0            77.17%             0
  ```

The scan shows two distinct regimes. Below `max_size = 200` the cut
starts removing specific biological pathways at meaningful aptamer-
coverage cost; above 500 the cap fails to filter the parents (Innate
Immune System @ 792 and KEGG Metabolic pathways @ 764 still survive).
Between 200 and 500 the marginal coverage cost is small and the
ADR-0008 target pathways (the entire top-15 by size) are exactly the
set being filtered.

A second, independent observation surfaces from the evidence: the
post-explosion coverage (77.17%) is below the 80% coverage target set
when the mapping was planned. That target was qualified with "target;
investigate if below"; the investigation finds the cause is structural,
not a mapping bug — the download's coverage report records only 74.9% of
manifest gene symbols in the KEGG ∪ Reactome union (see
`reports/logs/pathway_download.txt`), and the ADR-0005 explosion plus
HGNC fallback already adds ≈ 2.3 pp on top of that ceiling. The 80%
threshold is therefore not achievable on the pinned data, and
calibrating it against the measured ceiling is part of this ADR.

### Decision

Pin **`max_size = 200`** for production runs of the pathway mapping.

Rationale:

1. **The cut coincides with the architectural risk.** The 45 pathways
   above `size_in_mask = 200` are exactly the hierarchical Reactome
   parents (and KEGG's `hsa01100` "Metabolic pathways" umbrella) that
   ADR-0008 §Consequences names as the targets of this filter. The
   first specific biology pathway (the 46th by size) sits at 200
   aptamers or fewer; no pathway with a focused mechanistic
   interpretation is sacrificed.
2. **The cut sits just above p95 = 132 of the pathway-size
   distribution.** The 95% of pathways below the cap span the entire
   range of biologically specific mechanisms; 200 is a round, defensible
   round number that respects the empirical distribution without being
   arbitrary.
3. **The cut keeps the Pathway-AE latent geometry identifiable at the
   cohort sample size.** With N = 339 subjects (ADR-0009) and the
   largest surviving pathway carrying 200 input aptamers, no single
   latent node is overdetermined to the point of becoming a soft
   replica of the input — the cap N / max_size ≈ 1.7 is a reasonable
   regularization floor, and any larger pathway would push that ratio
   below 1.
4. **The coverage cost is small.** 1.44 pp (101 additional aptamers
   routed to `unassigned`). This is the smallest cost among the cap
   values that actually filter the hierarchical parents (200, 250,
   300); 250 and 300 leave essentially the same parents in place at a
   marginally lower coverage cost and are therefore inferior under the
   architectural-risk criterion that motivates the filter in the first
   place.

The threshold lives in `configs/stage2_4.yaml` (`pathway_mask.max_size:
200`); no magic numbers in code. The script logs the cap and the count
of dropped-above pathways into `reports/logs/pathway_coverage.txt`.

### Alternatives considered

- **`max_size = 100`.** Aggressive cap (drops 175 pathways, coverage
  −6.56 pp). Starts removing specific biological pathways that would
  legitimately host signal — e.g. specific KEGG signaling cascades or
  Reactome subprocesses with ~100–200 members. Rejected as the cure
  worse than the disease.
- **`max_size = 300`.** Conservative cap (drops 33 pathways, coverage
  −1.18 pp). Filters the same 33 hierarchical parents the 200 cap
  catches plus 12 more. The 12 additional pathways between 200 and 300
  are all immune / metabolic super-categories that still behave like
  parent nodes (Cytokine Signaling, Gene expression Transcription,
  Adaptive Immune System, …). Defensible alternative, but rejected
  because the marginal coverage gain (0.26 pp) does not justify
  retaining nodes that still risk dominating the latent prior.
- **`max_size = 500`** (or higher). Cuts only the 15 most extreme
  parents; still retains Innate Immune System (792) and KEGG
  Metabolic pathways (764) which are exactly the kind of dense-layer
  prior the cap was introduced to prevent. Rejected as undercutting
  the architectural intent.
- **No upper-bound (`max_size = inf`).** Maximum coverage (77.17%) but
  the Pathway-AE prior collapses into a quasi-dense regime for the
  largest 5–10 latent nodes; defeats the central architectural
  contribution of the TFM. Rejected.
- **Re-fitting the cap per-fold on train-only statistics.** Considered
  briefly to mirror the ComBat anti-leakage pattern. Rejected: the
  mask is a deterministic property of the analyte manifest plus the
  pinned KEGG/Reactome catalog (no subject-level signal), so there is
  nothing fold-specific to fit. Re-deriving the cap per fold would add
  per-fold non-determinism for no methodological benefit. The reasoning
  is recorded in the module docstring of `src/tfm/data/pathways.py` so
  a future reader does not have to re-derive it.

### Consequences

**Pathway mask production parameters.**

- `min_size = 5` (the planned default), `max_size = 200` (this ADR).
- Final mask shape: `(7005, 2147)` — 2,146 kept pathways + 1
  `unassigned` column.
- 45 hierarchical parents dropped; 101 additional aptamers routed to
  `unassigned` relative to the uncapped run.

**Coverage calibration vs the planned 80% target.**

(a) Measured post-cap coverage: ≈ **75.73%** of aptamers in ≥ 1 kept
    pathway (the remaining ≈ 24.27% live in the `unassigned` node).
(b) The download's reported ceiling: **74.9%** manifest gene-symbol
    coverage in KEGG ∪ Reactome (per
    `reports/logs/pathway_download.txt`).
(c) ADR-0005 multi-UniProt explosion + HGNC UniProt-→-symbol fallback
    adds ≈ 2.3 pp on top of that ceiling (78 multi-UniProt aptamers
    contribute via the union semantics; 12 of the 15 ungeneable
    aptamers recover a symbol via HGNC fallback).
(d) The 80% target was an aspirational pre-measurement estimate,
    qualified with "target; investigate if below"; this ADR is that
    investigation and calibrates the realistic threshold against the
    measured ceiling. The task list is intentionally **not** edited —
    the source-of-truth hierarchy (ADRs > proposal > task list, per
    ADR-0001) means this ADR supersedes the 80% number automatically,
    and preserving the original "investigate if below" clause keeps the
    escape valve usable for future similar cases.
(e) Integration-test threshold:
    `tests/test_pathway_mask.py::test_integration_against_real_artifacts`
    asserts `coverage_pct > 73.0` (≈ 2.7 pp margin against the
    measured 75.73%). Calibrated for regression protection against
    future KEGG/Reactome release drift without becoming toothless.

**`unassigned` node load.**

- 1,700 aptamers (≈ 24.27%) route to `unassigned` under
  `max_size = 200`: 3 truly ungeneable (no symbol resolvable from any
  field) plus 1,697 aptamers whose symbols are present in the
  manifest but absent from every kept pathway (either because their
  pathways were dropped by `min_size`/`max_size`, or because their
  symbol is simply not covered by KEGG/Reactome).
- The Pathway-AE must monitor this node's activation. If
  `unassigned` dominates downstream SHAP rankings, the architectural
  prior is being undermined and a follow-up ADR is required (already
  flagged in ADR-0005 §Consequences).

**Downstream stage adjustments.**

- **The masked layer (`MaskedLinear`)** consumes the
  `(7005, 2147)` mask shape. The latent dimensionality of the encoder
  is therefore 2,147 nodes (vs. the proposal's 64 for the VAE).
  The limitations should note that this asymmetry is
  intentional: the pathway prior trades raw latent compactness for
  interpretability; comparing to the 64-dim VAE on equal-capacity
  terms is the job of a sensitivity analysis.
- **SHAP on pathway embeddings** benefits from the cap:
  with 2,146 specific pathways instead of 2,191 (45 hierarchical
  parents removed) the per-fold Jaccard stability metric
  has cleaner signal — the top-k rankings are not polluted by parent
  pathways that always come up because they contain most proteins.
- **The sensitivity analysis** adds an explicit
  "max_size = ∞" row that re-runs the Pathway-AE without the
  upper-bound cap, quantifying the architectural cost of the parent
  pathways. This complements the existing "no-ComBat" sensitivity row
  (ADR-0013 §6) at minimal additional compute.

**Reproducibility.**

- Future KEGG/Reactome snapshots may shift the size distribution. The
  `max_size = 200` choice is anchored on the measured top-10 by size
  rather than a percentile, so a release that grows or shrinks the
  long tail does not silently change the set of filtered parents. The
  coverage-report header records the pinned KEGG/Reactome versions
  verbatim, so a re-run on a future snapshot is fully traceable.
- The 73% integration-test threshold guards against unintended
  drops; a future snapshot that pushes coverage below 73% triggers a
  loud failure and forces an explicit ADR rather than silently
  shipping a degraded mask.

---

## ADR-0016 — Imputation strategy for proteomic outlier-recoded NAs

**Date:** 2026-05-24
**Status:** Accepted

### Context

After ComBat (`apply_combat`) the proteomic matrix carries **55,252 NaN
cells** (2.33% of the 339 × 7,005 cohort grid), preserved bit-for-bit
through ComBat by the NaN-mask-restoration contract pinned in ADR-0014.
These NaN originate in the Cruchaga lab's upstream 1.5×IQR
outlier-flagging QC on the log10 scale, inherited as-is per ADR-0004:
the underlying measurements were actually taken and produced numbers,
but those numbers were flagged as unreliable per-protein outliers and
recoded to NA before the matrix was delivered. They are therefore
**not** below-detection-limit, **not** assay-saturated, and **not**
structural MNAR — they are scattered, per-protein, value-direction-
agnostic technical-reliability flags. This distinguishes them
structurally from the Aβ42 Elecsys saturation case (ADR-0010), where
the missingness mechanism is one-sided (subjects above the upper
linear range of the assay) and biologically meaningful as a directional
signal.

The downstream pipeline cannot consume NaN inputs as-is:

- The VAE and Pathway-AE training loops produce
  ``loss → NaN`` and degenerate gradients when NaN reaches the
  reconstruction term.
- Per-fold z-score normalization propagates NaN through
  the subtraction/division, contaminating every column with at least
  one missing value (≈ 99% of proteins, per ADR-0004).
- LASSO on proteomics and RSF both require
  dense proteomic inputs at fit time.

The decision is therefore forced by the per-fold imputation step that
the ADR-0004 §Consequences clause anticipated.

Two additional constraints frame the decision:

1. The project's anti-leakage discipline (and ADR-0001) requires any
   statistic used for transformation to be fit on the train fold of
   the outer CV only and applied to test, mirroring the
   `_fit_combat_params` / `_apply_combat_params` separation pinned in
   ADR-0014.
2. The 2.33% rate is scattered across the matrix (no single protein
   heavily imputed), bounding the per-feature impact of the
   imputation choice and removing the practical justification for
   high-variance alternatives like MICE.

### Decision

1. **Per-protein median imputation, fit on the train fold of each
   outer CV split, applied to the matched test fold.** Re-fit
   independently per inner fold for hyperparameter tuning. The
   medians are the only statistic estimated; they are deterministic
   given the train RIDs and require no seed.

2. **Operationalized in `src/tfm/data/preprocessing.py`** as a
   `fit_median_imputer(X_train) -> pd.Series` /
   `apply_median_imputer(X, medians) -> pd.DataFrame` pair, mirroring
   the `_fit_combat_params` / `_apply_combat_params` shape pinned by
   ADR-0014. The pair is consumed per-fold by every model inside its
   own fold loop; no global imputed matrix is persisted.

3. **Sensitivity variant: KNN-imputation** with
   `k = 10`, weighted by inverse Euclidean distance, fit per-fold on
   train only. Surfaces whether the model ranking is robust to the
   imputation choice and bounds the cost of selecting the
   conservative default.

### Alternatives considered

- **Mean imputation.** Rejected. Less robust to whatever residual
  outliers survived Cruchaga's QC; median is the canonical robust
  point estimator and the empirical distribution of SomaScan log2-RFU
  is mildly skewed per the log2 audit.
- **KNN-imputation as the default.** Rejected as default; *kept* as
  the sensitivity variant. Adds a hyperparameter (`k`) and
  a non-trivial leakage surface via neighbor selection across train
  rows, for a marginal gain at the 2.33% scattered-NA rate. The
  per-fold cost (≈ O(n_train · n_proteins · k) Euclidean distances on
  the train fold) is bearable as a single sensitivity run but
  uncomfortable as the default inside a 5×3 nested CV.
- **Multiple imputation (MICE).** Rejected. Impractical with 7,005
  variables (the joint conditional model does not converge in
  reasonable time), and the downstream autoencoder pipeline does not
  combine `m` imputations cleanly — the SHAP / latent-stability
  metrics would have to be re-derived as expected
  values across imputations, multiplying the analysis surface for no
  measurable methodological gain at this NA rate.
- **Complete-case analysis.** Rejected. ≈ 99% of proteins carry at
  least one NaN cell (ADR-0004); dropping all proteins with any
  missing value would strip the input matrix to a handful of
  features and defeat the architectural research question.
- **Half-MinDet / left-tail substitution** (the canonical default for
  mass-spectrometry proteomics when missingness is
  below-detection-limit). Rejected. The Cruchaga NAs are not
  left-truncated — the upstream IQR rule flags outliers on *both*
  tails, so a half-MinDet substitution would systematically bias the
  high-outlier population downward.
- **Per-protein indicator (saturation) variables.** Rejected.
  Doubling the input width from 7,005 to 14,010 is intractable at the
  cohort size (N = 339, ADR-0009) and noise-amplifying at a 2.33%
  scattered rate; the indicator would carry almost no signal and
  would re-introduce the collinearity / identifiability problems
  documented in ADR-0010 §Alternatives Option 3, with none of that
  case's directional-information justification.

### Consequences

**Positive.**

- Deterministic, anti-leakage-compatible by construction, and trivial
  to verify against the existing `test_combat_no_leakage` template
  (mirrored by `test_median_imputer_no_leakage`).
- Conservative bias direction: per-protein medians replace flagged
  outliers with the typical value, attenuating effect sizes toward
  the null. The imputation can never introduce a false positive in
  the downstream survival models; at worst it dilutes a real signal.
- Standard practice in SomaScan / UKB-PPP literature, making the
  methods section straightforward to defend.
- Low implementation cost: ~20 lines per function, no new runtime
  dependencies.
- Mirrors the `_fit_combat_params` / `_apply_combat_params`
  separation pinned by ADR-0014, keeping the per-fold pipeline
  shape uniform across the preprocessing transformations.

**Negative.**

- Invents values where there were none. For cells whose underlying
  measurement was a *biologically* extreme outlier (rather than a
  technical artifact), the per-protein median replaces an informative
  extreme with the cohort-typical value, attenuating that protein's
  apparent effect size and slightly reducing apparent variance. The
  2.33% rate caps the cohort-level impact; the scattered distribution
  (no single protein heavily imputed) caps the per-feature impact
  further; the KNN sensitivity variant bounds the residual
  risk.

**Mitigation.** The sensitivity analysis reruns the full pipeline with
the KNN variant. If model ranking and the top-pathway Jaccard
stability are preserved across both imputation
strategies, the result is robust to the imputation choice; if they
diverge, the divergence is reported among the limitations and the
KNN-imputed run becomes the primary reference.

**Stage-level adjustments.**

- **Imputation step.** The formal specification of
  `fit_median_imputer` / `apply_median_imputer`, the per-fold audit
  log, and the six anti-leakage / contract / fallback tests already
  exist; this ADR is their methodological grounding.
- **Sensitivity analysis.** A new row is added to the sensitivity table:
  "Pathway-AE + DeepSurv + KNN-imputation (k = 10)" alongside the
  existing "no-ComBat" (ADR-0013 §6) and "max_size = ∞"
  (ADR-0015 §Consequences) rows, with the same metric protocol
  (C-index + bootstrap 95% CI, time-dependent AUC at 24/36/48 mo).
- **Limitations.** One paragraph: "*Approximately
  2.33% of proteomic measurements were flagged as outliers by the
  upstream Cruchaga lab QC and recoded as missing. These were
  imputed by per-protein median within each outer training fold, a
  choice that systematically attenuates extreme signals and slightly
  reduces apparent variance. The bias direction is conservative
  (toward null) and the rate is bounded; a KNN-imputation
  sensitivity variant confirms that model ranking [is /
  is not] preserved.*" The bracketed clause is resolved when the
  sensitivity analysis is written up.

### Reproducibility

The per-protein medians are deterministic given (a) the train-fold
RIDs of the splits (byte-reproducible per the gatekeeper
tests in `tests/test_splits.py`) and (b) the post-ComBat matrix
(deterministic given the splits per ADR-0014's NaN-mask
contract). No external randomness; no seed dependency. The imputation
script still calls `tfm.utils.seeds.set_all_seeds(cfg.seed)` for
defensive consistency with the project convention, but the call is
inert with respect to the imputed output.

Per-fold audit (`reports/logs/imputation_audit.txt`) records the
per-fold imputed-cell counts and the global sanity check that the
sum across the 5 outer test folds equals exactly 55,252 (each NaN
cell appears in exactly one outer test fold by the splits'
coverage guarantee). A divergence from 55,252 indicates a coverage
or splits bug and blocks the stage.

---

## ADR-0017 — New research question: expert versus learned prior knowledge

**Date:** 2026-11-15
**Status:** Accepted. Item 8 amended by ADR-0028 (registration under embargo).

### Context

The original proposal set out to show that a
pathway-constrained autoencoder is more interpretable and more stable than
a standard VAE, with DeepSurv heads and convergent evidence from blood,
SEA-AD and ROSMAP. ADR-0003 kept that "architectural research question"
unchanged when the input tissue moved from plasma to CSF.

That comparison cannot answer what it asks. The Pathway-AE differs from the
VAE in biology and in structure at the same time, so a difference between
them cannot be attributed to either. Two developments in the recent
literature make the problem concrete:

- In supervised pathway-informed networks, masks randomized with the same
  structure performed as well as the biological ones (Caranzano et al.
  2026), and the interpretability of such networks is in doubt. Nobody has
  run that control on autoencoders or on proteomics.
- Tabular foundation models (TabPFN) now accept thousands of features, and
  an interval reformulation lets them use censored data (Kim et al. 2026).
  They are a second, very different source of prior knowledge that the
  original plan ignored.

The cohort itself points the same way. An outcome-free diagnostic of the
dominant axis (train of fold 0) finds one: PC1 explains 18.6% of the variance and correlates
with log total tau (|r| = 0.62) and log pTau181 (|r| = 0.58). Permuted
protein groups capture that axis at least as much as the pathways do
(median node–PC1 |corr| 0.62 against 0.53) and are almost as coherent
(median 0.21 against 0.22). With n = 339 patients, p = 7,005 proteins and
170 conversions, a design that can only succeed if the biology wins would
be a design built to fail.

### Decision

This ADR formalizes the new problem formulation, research question,
hypotheses and objectives.

1. **Research question.** With few patients, which kind of prior knowledge
   helps most to learn from the CSF proteome: the expert knowledge of the
   databases (pathways), the mere structure that this knowledge imposes,
   the knowledge extracted from the data themselves, or the generic
   knowledge of a pretrained foundation model? The estimand is the
   performance of the procedure (training with about 271 patients of this
   population), not that of one fitted model.

2. **Five arms under one protocol.**

   | Prior | Model |
   |---|---|
   | None | Cox-elastic net, PCA + Cox, VAE + Cox |
   | Structure only | Pathway-AE with the expert mask permuted within degree strata (ADR-0021) |
   | Data-derived | Pathway-AE with co-expression modules built in each training fold (ADR-0021) |
   | Expert | Pathway-AE with the deduplicated KEGG/Reactome mask (ADR-0020); PC1 per pathway + Cox as deterministic reference |
   | Pretrained | TabPFN in the interval formulation (ADR-0023) |

3. **Estimands.** C is the C-index of a risk score η on test patients.
   - **Δ_bio** = C(η_M) − (1/R) Σ_r C(η_{Π_r M}): the expert mask M against
     the mean over its R control masks Π_r M. It is the mean of the
     C-indices, never the C-index of the mean prediction. R = 30 for
     autoencoders and 999 for PC1 per pathway.
   - **Δ_datos** = (1/10) Σ_v C(η_{M_datos^(v)}) − C(η_M): the 10 versions
     of the co-expression masks against the expert mask.
   - **Δ_pre** = C(η_TabPFN) − C(η_logistic), the logistic regression using
     the same interval formulation, the same rows and the same feature
     options.
   - **Δ_bio⊥** = Δ_bio after removing the first principal component,
     fitted on train.
   - **Δ_práctico** = C(η_TabPFN) − C(η_Cox-elastic net) with the whole
     follow-up (the design's "Cox-LASSO"): which tool is preferable, with
     no attribution of the cause. A gradient-boosting contrast on the
     interval table (non-linearity without pretraining) completes the
     reading of Δ_pre.

4. **Hypotheses.**

   | | Statement | Effect | Contrast | Role |
   |---|---|---|---|---|
   | H1 | The expert mask does not predict conversion better than its permutations | Δ_bio | Equivalence and superiority, margin m | Primary (OE1) |
   | H2 | Co-expression modules perform at least as well as the expert mask | Δ_datos | Non-inferiority, margin m | Secondary (OE1) |
   | H3 | TabPFN is not inferior to the comparable logistic regression | Δ_pre | Non-inferiority, margin m | Primary (OE2) |
   | H4 | Expert nodes are not more stable than control nodes after adjusting for size and coherence | Mean residual per mask | Randomization test | Secondary (OE3) |
   | H5 | The proteome explains part of the decline beyond Aβ and tau | Out-of-sample ΔR² | 95% CI above 0 | Secondary (OE4) |

   The margin, the decision rules and the multiplicity scheme are in
   ADR-0025.

5. **Objectives and priorities.**

   | | Objective | Priority | Hypotheses |
   |---|---|---|---|
   | OE1 | Do KEGG and Reactome pathways improve an autoencoder over the same architecture with random groups and with data-derived groups? | Primary | H1, H2 |
   | OE2 | Does TabPFN, adapted to survival, predict conversion better than classical methods, and how much of the difference is due to pretraining? | Primary | H3 |
   | OE3 | How stable is what each model learns, and how does that relate to group size and coherence? | Secondary (the most original piece) | H4 |
   | OE4 | The same comparisons on the rate of cognitive decline, with the YWHAG:NPTX2 ratio as reference | Secondary | H5 |
   | OE5 | Does the best proteomic model add anything to the clinical models, calibration included? | Secondary | — |

   OE1, OE2 and OE3 are the core and are never cut. If time runs short the
   cuts go in this order: OE5 and the exploratory analyses, then OE4 and
   the sensitivities, and last two of the five CV repetitions.

6. **Outcomes.** Primary: time to conversion
   to dementia, as survival with censoring. Secondary: the CDR-SB slope of
   each patient (decline cohort, 336 patients). The AUC of 3-year
   conversion is reported only as a bridge to the published 0.758.

7. **Expected result.** Δ_bio ≈ 0 is the most likely outcome and the design
   is built to measure it precisely, not to find a difference. Proteomic
   models will probably also stay below the clinical reference
   (C = 0.804). Neither invalidates the question, which compares kinds of
   knowledge among proteomic models. A precise null is a valid result.

8. **Preregistration.** Hypotheses, contrasts, margins and rules are
   registered on OSF before any main model is run (gate G0).

9. **Precedence.** This log > the technical design > the task list > the
   original proposal. This amends the hierarchy of ADR-0001: the
   technical design takes the place of the proposal as the technical
   reference below this log, and the research question, objectives and
   experimental design of the original proposal are superseded. The new
   proposal text gives context and motivation only;
   `docs/methodology.md` stays a reference for the closed stages until
   its §§5–8 are rewritten.

10. **Scope.** What leaves the project is listed in ADR-0026.

Provisional title: *Conocimiento experto frente a conocimiento aprendido:
sesgos inductivos para predecir la progresión del deterioro cognitivo leve a
partir del proteoma de LCR con pocos pacientes.*

*Note:* the final title is *¿Qué conocimiento
previo ayuda a predecir la progresión del deterioro cognitivo leve? Sesgos
inductivos para el proteoma del líquido cefalorraquídeo con pocos
pacientes.* It states the research question of item 1 and covers the five
arms (the provisional title left out the random controls and the pretrained
model). Nothing else in this ADR changes.

### Alternatives considered

- **Keep the original question (Pathway-AE against a VAE).** Rejected: the
  two models differ in biology and in structure at once, so little can be
  concluded, and a negative result would be a failure to justify instead of
  an answer.
- **Only the mask control (H1), without a foundation model.** Rejected:
  expert knowledge against a pretrained model on the same problem is the
  central comparison of the new plan, and the two pieces (the autoencoder
  arms and the foundation model) do not depend on each other, so one can
  advance if the other stalls.
- **A binary classification outcome (conversion at 730 days) as primary.**
  Rejected: at 730 days there are 79 conversions against 260
  non-conversions, with a standard error of about 0.034 against 0.016 for
  the C-index, so the non-inferiority power with margin 0.03 and ρ = 0.8
  would be about 29% instead of 77% with the corrected t.
- **Keep the convergent-evidence stage as a central piece.** Rejected, see
  ADR-0026.

### Consequences

- The existing data pipeline and the clinical baseline are
  kept. What changes is recorded in ADR-0018 to ADR-0026.
- A negative result becomes a valid, publishable answer, provided the
  preregistration is public before the main models are run.
- The realistic power of the H1 equivalence test is limited (ADR-0025), so
  the primary result of every comparison is the estimate of Δ with its
  interval, and the test is the decision rule.
- The absolute C-indices are not comparable with the literature or with
  the general MCI population, because of the follow-up filter of ADR-0007
  (ADR-0019 adds the unfiltered cohort).
- The title and the objectives change. Whether that needs formal approval
  is a question only the tutor can answer.
- ADR-0003's statement that the architectural research question "is
  preserved unchanged" no longer holds; its choice of CSF SomaScan stands.
- ADR-0001 is not edited by this draft. On acceptance, ADR-0001 gets the
  line "Amended by ADR-0017", and its hierarchy is read as amended by
  item 9 above.

---

## ADR-0018 — Aβ42 upper saturation: values reported as `>1700` are clipped to 1700

**Date:** 2026-11-15
**Status:** Accepted

### Context

ADR-0010 maps every Elecsys value outside the assay's linear range to NaN
and lets the per-fold median imputation fill it. For Aβ42 this concerns 47
of the 339 patients (≈ 13.9%), all of them upper-bound strings (`>1700`);
there are no lower-bound values in the snapshot (ADR-0010 § Context).

Low CSF Aβ42 marks amyloid pathology, so these 47 patients are the ones
with the highest Aβ42: the amyloid-negative end of the cohort. ADR-0010
accepted losing the information "at least above the upper limit" on the
expectation that the train-fold median would land "in a high-but-finite
range". It does not: the median of the fold sits in the middle of the
distribution, so the imputation moves the 47 most clearly amyloid-negative
patients to the centre of the cohort.

The new design depends on this covariate more than the old one did: the
clinical + CSF reference uses log Aβ42, and H5 asks what the proteome
explains beyond Aβ42, tau and pTau181, which enter unpenalized.

### Decision

This ADR formalizes the design's Aβ42 handling (log Aβ42 clipped at 1700).

1. Aβ42 values reported as `>1700` become **1700.0** before the log
   transform.
2. Lower-bound strings (`<X`) keep ADR-0010's handling: NaN, imputed inside
   the train fold.
3. Total tau and pTau181 keep ADR-0010 in full.
4. ADR-0010's handling (NaN + train median) and the binary saturation
   indicator remain as **exploratory** sensitivities.
5. This ADR supersedes ADR-0010 **for upper-bound Aβ42 only**. It is
   implemented as a parser option, the config key
   `covariates.abeta42_upper_saturation: clip`, and a boolean column
   `abeta42_saturated_high` next to the existing covariates; the previous
   table is kept for the ADR-0010 sensitivity.

### Alternatives considered

- **Keep ADR-0010 (NaN + train median).** Rejected as the default: it
  relocates the 47 highest values to the middle of the distribution, which
  is wrong in a known direction. Kept as an exploratory sensitivity.
- **Numeric value plus a saturation indicator as the default** (Option 3 of
  ADR-0010). Rejected for the reasons ADR-0010 gives (schema growth,
  collinearity between `abeta42 == 1700` and the indicator, identifiability
  warnings). The indicator column is still stored, for the exploratory
  sensitivity only.
- **Drop the 47 patients, or drop Aβ42.** Rejected: the first removes about
  14% of the cohort in an outcome-related way; the second makes the
  clinical + CSF reference and H5 impossible.

### Consequences

- The 47 patients share one value at the top of the Aβ42 range. This is
  what ADR-0010 called Option 1 and rejected because it "buries the issue";
  here the clipping is explicit, counted in the log and flagged by a
  column. Clipping keeps the rank information ("at least 1700"), and
  compresses whatever spread exists above the limit, so the Aβ42 effect may
  be attenuated at the top of its range. That is a limitation to report.
- Aβ42 has no saturated values left to impute, so the imputation choice no
  longer acts on these patients.
- The clinical baseline uses no CSF biomarker and must still
  reproduce C = 0.804 after the recoding.
- The ADR-0010 tests that expect NaN for `>1700` are kept and run with the
  ADR-0010 mode of the parser.
- Logs report counts only.
- On acceptance, ADR-0010's status becomes "Superseded by ADR-0018
  (upper-bound Aβ42 only)".

---

## ADR-0019 — Sensitivity cohort of 403 patients without the follow-up filter

**Date:** 2026-11-15
**Status:** Accepted

### Context

ADR-0007 requires at least 730 days of follow-up from censored patients
only, and ADR-0009 fixes the resulting cohort at N = 339 with 170
conversions. The filter depends on the outcome: it excludes the 64 patients
censored before 730 days and keeps every early converter, so the share of
conversions rises from 42% to 50%.

Comparisons between arms stay fair, because every arm uses the same cohort.
But the absolute C-indices are not comparable with the literature or with
the general MCI population, and a reader cannot tell how much of a result
depends on that selection.

ADR-0007 justified the filter with a 24-month prediction horizon. The
interval formulation of ADR-0023 uses the whole follow-up and treats
censored rows as missing labels, so it no longer needs the filter; the
filter is kept for continuity with ADR-0007, ADR-0009 and the existing
splits.

`make_nested_cv_splits` currently demands N = 339 (`EXPECTED_COHORT_N`), so
the larger cohort cannot be split without a change to that function.

### Decision

This ADR formalizes the sensitivity cohort of the design.

1. **The main cohort does not change:** 339 patients, 170 conversions
   (ADR-0007, ADR-0009). Every primary analysis uses it.
2. **Sensitivity cohort:** baseline MCI with CSF SomaScan and no follow-up
   filter, **N = 403 with the same 170 conversions**, built with
   `cohort.min_censored_followup_days=0`.
3. It has its own interim artifacts, with the suffix `_n403`. The artifacts
   of the 339 cohort are never overwritten.
4. `make_nested_cv_splits` gains an explicit `expected_n` argument. The
   edit of `src/tfm/data/splits.py` needs explicit approval when it is
   made, and `tests/test_splits.py` is not touched.
5. The 403 cohort repeats the main comparisons (H1 and H3). It is the one
   sensitivity that runs the full repeated CV instead of a single
   repetition, and it is
   one of the four preregistered sensitivities (ADR-0025).
6. **Discrepancy rule.** If the 403 cohort lands in a different category of
   the decision table than the 339 cohort, both results are reported side
   by side and the conclusion is stated as dependent on the follow-up
   filter. The 339 result is not overridden.

This ADR complements ADR-0007 and ADR-0009; it supersedes neither.

### Alternatives considered

- **Make the 403 cohort the main one.** Rejected: the splits, the clinical
  baseline and every cohort and preprocessing artifact are built on the 339
  cohort, and
  the design keeps it as primary for continuity with ADR-0007 and ADR-0009.
- **Do not run it.** Rejected: an inclusion rule that depends on the
  outcome is exactly the kind of choice whose effect has to be shown.
- **Remove the N check from `make_nested_cv_splits`.** Rejected: the check
  protects the main cohort against silent changes. An explicit argument
  keeps the loud failure.
- **Require 730 days from everyone** (filter C of ADR-0007). Already
  rejected there: it discards real early conversions.

### Consequences

- The 64 added patients are all censored before 730 days. They contribute
  rows to the interval table only for the boundaries before their
  censoring, and to Cox models as early-censored observations.
- Every fold statistic (ComBat, imputation, z-score, co-expression,
  preselection, interval boundaries) is refitted on the 403 cohort's own
  train folds. The masks are built from metadata only and do not change.
- The splits of the 403 cohort are new files; they do not touch
  `cv_splits.pkl` or its hash.
- The cost is roughly a second run of H1 and H3; the cost of the
  sensitivities is left to be measured.
- The sensitivity analysis records the fold sizes and stratum counts of the
  403 cohort when it builds its splits.

---

## ADR-0020 — Deduplicated expert mask (τ = 1, K = 576) and dense block for unassigned proteins

**Date:** 2026-11-15
**Status:** Accepted

### Context

The mask built under ADR-0005 and ADR-0015 has 7,005 rows and 2,147 columns:
2,146 pathways of KEGG release 118 and Reactome release 96 with 5 to 200
proteins, plus one `unassigned` column. The pathways hold 70,271
connections over 5,305 proteins (75.7%), with a median size of 19, and each
assigned protein belongs to 13.2 pathways on average.

That mask is very redundant: many pathways are duplicates of another one or
are contained in a larger one. A latent layer of 2,146 nodes, many of them
copies, is a poor basis for a model trained on about 271 patients and for
an analysis of node stability.

Separately, ADR-0005 routes the proteins without a pathway to a single
`unassigned` node. ADR-0015 measured its load: 1,700 proteins (24.3%), far
above the ~15–80 that ADR-0005 anticipated. One neuron compresses a quarter
of the proteome.

### Decision

This ADR formalizes the design's expert mask and its block for unassigned
proteins.

1. **Overlap coefficient** between two pathways:

   O(P_a, P_b) = |P_a ∩ P_b| / min(|P_a|, |P_b|)

2. **Dedup procedure.** Sort the pathways from largest to smallest; walk
   the list and drop a pathway if its overlap with any pathway already kept
   is O ≥ τ; store each dropped pathway as an alias of the one that absorbs
   it, for interpretation.

3. **Primary analysis: τ = 1.** It removes duplicates and pathways
   contained in another one, without losing any protein:

   | Threshold τ | Nodes K | Proteins covered | Median size | Pathways per protein (mean) |
   |---|---|---|---|---|
   | No dedup | 2,146 | 5,305 (75.7%) | 19 | 13.2 |
   | **1.0** | **576 (332 KEGG, 244 Reactome)** | **5,305 (75.7%)** | **50** | **6.7** |
   | 0.9 | 559 | 5,304 | 51 | 6.6 |
   | 0.8 | 502 | 5,287 | 56 | 6.3 |

   The deduplicated mask has K = 576 nodes and 35,434 connections.

4. **Dense block.** The 1,700 proteins without a pathway (24.3%) connect to
   a dense block of d_u nodes, d_u ∈ {8, 16, 32}, chosen in the inner
   validation with the other autoencoder hyperparameters. It replaces the
   single `unassigned` node of ADR-0005 and the `unassigned` column of
   `pathway_mask.npz`. The block is the same in every variant of the
   autoencoder (expert, permuted, co-expression) and stays outside the
   interpretation (ADR-0022).

5. **Exploratory:** τ = 0.8, and the reverse order (smallest first, without
   losing coverage).

6. The control masks of ADR-0021 are generated from the deduplicated mask.
   Like the mask of ADR-0015, it is built from metadata only (databases and
   aptamer manifest), once, with no patient data.

This ADR complements ADR-0005 and ADR-0015: the union rule for
multi-UniProt aptamers and the 5–200 size filter stand. Implemented in
`scripts/05_build_masks.py`.

### Alternatives considered

- **No dedup (2,146 nodes).** Rejected: 13.2 pathways per protein and many
  identical or nested nodes; the redundancy inflates the latent layer
  without adding groups.
- **τ = 0.9 or τ = 0.8.** They merge near-duplicates too, but lose proteins
  (5,304 and 5,287 covered) and need a threshold to defend. τ = 1 only
  removes exact duplicates and nested pathways. τ = 0.8 stays as an
  exploratory sensitivity.
- **Smallest-first order.** It would keep the specific pathways and drop
  the general ones. Kept as an exploratory sensitivity; the primary order
  follows the design.
- **Keep the single `unassigned` node.** Rejected: it compresses 1,700
  proteins into one neuron.
- **Drop the unassigned proteins.** Already rejected in ADR-0005: it breaks
  the symmetry with the models that see every protein.

### Consequences

- **Interpretive cost.** Largest-first keeps the general pathways and drops
  the specific ones: the median node size goes from 19 to 50. The nodes
  that matter will be more generic, which is why the aliases are stored.
  The validity of Δ_bio is not affected, because the controls are generated
  from the same deduplicated mask.
- The latent layer has 576 pathway nodes plus d_u dense nodes, instead of
  the 2,147 nodes that ADR-0015 § Consequences describes. Each autoencoder
  has about 35,500 weights per masked layer and about 130,000 parameters
  with K = 576 and d_u = 16.
- The monitoring of the `unassigned` node through SHAP rankings that
  ADR-0005 and ADR-0015 ask for no longer applies (ADR-0026 drops SHAP;
  the dense block is excluded from importances).
- Expert knowledge also assumes that each aptamer measures its annotated
  protein. The preregistered sensitivity with reliable aptamers only
  (ADR-0025) addresses that.
- The numbers above are the checks the mask build must reproduce. A
  mismatch is a bug to explain, not a number to update.

---

## ADR-0021 — Control masks: permutation within degree strata, Curveball and co-expression modules

**Date:** 2026-11-15
**Status:** Accepted

### Context

Δ_bio can be attributed to biology only if the control differs from the
expert mask in nothing but which proteins go together. A control that
changes the node sizes, the overlaps between nodes or the degree of the
proteins confounds biology with structure, and the interpretation of these
networks is known to be biased by node degree (Esser-Skala and Fortelny
2023). The control of the Caranzano et al. preprint keeps the size of each
pathway and the total number of connections, but not the degree of each
gene.

The opposite risk is contamination: a control that keeps many expert
connections biases Δ_bio towards 0.

A second control is needed for interpretation. Proteins of one pathway tend
to correlate, and that coherence is part of Δ_bio. A Δ_bio > 0 that
disappears against data-derived groups indicates coherence, not curated
knowledge that the data lack.

### Decision

This ADR formalizes the design's structure-preserving control and its
data-derived control.

1. **Primary control: permutation of proteins (mask rows) within degree
   strata.** The degree of a protein is its number of nodes in the
   deduplicated mask of ADR-0020.
   1. Walk the degrees in ascending order and merge consecutive degrees
      until each stratum holds **at least 200 proteins**; leftovers join
      the last stratum. This gives **11 strata**.
   2. Shuffle the rows inside each stratum with a fixed seed.
   3. A test checks that M′ᵀM′ = MᵀM and that every protein moves only
      inside its stratum.

   A row permutation Π satisfies (ΠM)ᵀ(ΠM) = MᵀM, so every node size, every
   pairwise overlap between nodes and the degree distribution are identical
   to the expert mask. It is the same protein–node graph with the proteins
   relabelled. About **7.5%** of the expert connections are kept, and the
   mean change of degree per protein is 1.75.

2. **Bounds of the control** (sensitivity):
   - **strict:** identical degree, 85 strata, 24% of the expert connections
     kept, no change of degree;
   - **uniform:** a single stratum, 1.8% kept, mean change of degree 7.97.

   If Δ_bio does not change between them, the choice of stratum is not
   decisive.

3. **Secondary control: Curveball** (Strona et al. 2014) with 30,000 swaps,
   counting failed swaps as well, the condition under which Carstens (2015)
   proved uniform sampling. It keeps node sizes and degrees exactly but
   breaks the overlaps (none of the 1,692 node pairs with Jaccard > 0.2
   survives) and keeps 7.2% of the expert connections.

4. **Data-derived control: co-expression modules**, built inside every
   outer and inner fold with the train patients only.
   1. Spearman correlation among the 5,305 assigned proteins.
   2. For each expert node j of size c_j, a seed protein g_j drawn at
      random and its c_j − 1 most correlated proteins by |ρ|.
   3. Module sizes equal the expert node sizes; memberships per protein are
      not forced and are reported.
   4. The dense block holds the same 1,700 proteins. Assigned proteins that
      fall in no module leave this variant, and the coverage is reported.
   5. **10 versions** with different seeds; hyperparameter search uses
      version 1.

5. **Number of control masks.** 999 permuted masks are generated with
   **seeds 1 to 999**. The first **30** are used for prediction with
   autoencoders, the first **99** for stability and all **999** for PC1 per
   pathway, so the first masks are shared between analyses.
   - 99 for stability: H4 is corrected with Holm together with H2 and H5,
     so its first threshold is 0.05/3 ≈ 0.017, and with 30 masks the
     smallest possible p would be 1/31 ≈ 0.032.
   - 999 for PC1 per pathway: the model needs no seeds, and the smallest p
     is 0.001.
   - The strict, uniform and Curveball controls use **30 masks each**.
     The design does not state this number; it is fixed here.

6. **Tuning of the permuted arm.** Its hyperparameters are tuned on the
   mean objective over 3 masks and reused for all 30, and it is checked
   that those 3 do not perform better than the other 27.

The permuted and Curveball masks use metadata only and are generated once.
The co-expression masks use patient data and therefore live inside the fold
(anti-leakage contract).

### Alternatives considered

Measured on the deduplicated mask (K = 576, 35,434 connections):

| Control | Strata | Expert connections kept | Mean degree change per protein | Role |
|---|---|---|---|---|
| Strict (same degree) | 85 | 24% | 0 | Sensitivity bound |
| At least 10 proteins | 43 | 17.3% | 0.09 | Rejected |
| At least 50 proteins | 23 | 11.8% | 0.42 | Rejected |
| **At least 200 proteins** | **11** | **7.5%** | **1.75** | **Primary** |
| Uniform | 1 | 1.8% | 7.97 | Sensitivity bound |
| Curveball (30,000 swaps) | — | 7.2% | 0 | Secondary |

- **Strict permutation as primary.** Rejected: it contaminates the control.
  There are 85 distinct degrees; 16 proteins with a unique degree cannot
  move and hold 4.1% of the connections, and strata with fewer than 5
  proteins hold 16.8%. Keeping 24% of the expert connections would bias
  Δ_bio towards 0.
- **Strata of at least 10 or 50 proteins.** Rejected: they still keep 17.3%
  and 11.8% of the expert connections.
- **Uniform permutation as primary.** Rejected: it lets a heavily annotated
  protein take the place of one with a single pathway (mean degree change
  7.97). Kept as a bound.
- **Curveball as primary.** Rejected: it keeps sizes and degrees but not
  the overlaps, so the graph is no longer the same. Kept as secondary.
- **A control that keeps only pathway sizes and the number of connections**
  (as in the Caranzano et al. preprint). Rejected: it does not keep the
  degree of each protein or the overlaps.
- **Co-expression by hierarchical clustering without overlap** (average
  linkage on 1 − |ρ|, cut at K groups), or modules built on the residuals
  after removing the first component. Not the primary data-derived
  control; both stay as exploratory sensitivities.

### Consequences

- Δ_bio is attributable to the identity of the proteins: the expert and
  control autoencoders share parameters, node sizes, overlaps and training.
- The primary control still keeps about 7.5% of the expert connections.
  The strict and uniform bounds (a preregistered sensitivity, ADR-0025)
  show whether that matters.
- Control C-indices are never averaged at the prediction level: Δ_bio uses
  the mean of the control masks' C-indices (ADR-0017).
- With a dominant axis, different seed proteins can end up with the same
  neighbours. The Jaccard between modules and the coverage are reported.
- Co-expression masks are a per-fold artifact with their own hashes and an
  anti-leakage test (`test_coexpression_mask_uses_train_only`).
- Implemented in `scripts/05_build_masks.py` (permuted and Curveball
  masks) and `scripts/05d_coexpression_masks.py` (co-expression).

---

## ADR-0022 — Pathway-AE architecture: identity activation and reparametrized decoder

**Date:** 2026-11-15
**Status:** Accepted

### Context

`configs/model/pathway_ae.yaml` still describes the autoencoder of the
previous plan: ReLU activation, a single `unassigned` node, an L1 penalty
on the encoder and generic weight decay and dropout.

Three problems follow for the new design:

- With only about 271 training patients, ReLU risks dead nodes, which
  would bias both the prediction and the stability analysis.
- Encoder and decoder weights can be rescaled against each other without
  changing the loss. The stability analysis (H4) compares weights and
  activations between seeds, so that ambiguity has to be removed by the
  model, not after the fact.
- The expert, permuted and co-expression variants must be the same network
  in everything but the mask, or Δ_bio and Δ_datos lose their meaning.

### Decision

This ADR formalizes the design's architecture: the masked layer, the
pathway autoencoder, the survival head and what the model really is.

1. **One network, three masks.** With 𝒜 the 5,305 proteins with a pathway
   and 𝒰 the other 1,700:
   - encoder: z = φ((W_e ⊙ M)ᵀ x_𝒜 + b_e) ∈ ℝᴷ and
     u = φ(U_eᵀ x_𝒰 + c_e) ∈ ℝ^{d_u};
   - decoder: x̂_𝒜 = (W_d ⊙ M) z + b_𝒜 and x̂_𝒰 = U_d u + b_𝒰.

   Only M changes between the expert, permuted and co-expression variants
   (ADR-0020, ADR-0021).

2. **Activation φ = identity** in the primary model. ReLU, the option of
   the current configuration, is an exploratory sensitivity.

3. **Decoder columns of norm 1 by weight reparametrization.** Each column
   of W_d ⊙ M is a free parameter V_d ⊙ M divided by its norm. This removes
   the scale ambiguity; the sign ambiguity is handled by the stability
   analysis.

4. **Loss.** Squared reconstruction error averaged over patients and
   proteins, plus λ₁‖W_e ⊙ M‖₁ + λ₂‖W_e ⊙ M‖²_F. **λ₂ applies to W_e
   only**: with unit-norm columns the same term on the decoder would always
   equal K.

5. **Optional non-negative encoder:** W_e = softplus(V) ⊙ M, so W_e ≥ 0.
   Exploratory.

6. **The dense block is outside the interpretation.** Its nodes can be
   rotated without changing the loss, so they enter neither the stability
   analysis nor the importances.

7. **Initialization:** zero outside the mask; inside, Xavier scaled by node
   size. Weights outside the mask stay at zero because the gradient is
   masked too. *(Wording amended by ADR-0029, 2026-11-30: weights outside
   the mask are not parameters, so they are 0 and cannot move; the model and
   its initial values are unchanged.)*

8. **Optimization:** Adam, batches of 32 or 64, at most 200 epochs, early
   stopping with patience 20 on 15% of the train fold, fixed per fold and
   never per seed. Stability is trained separately, to convergence.

9. **Search space:** learning
   rate ∈ [10⁻⁴, 10⁻²] log; λ₁ ∈ [10⁻⁶, 10⁻³] log; λ₂ ∈ [10⁻⁸, 10⁻³] log;
   batch ∈ {32, 64}; d_u ∈ {8, 16, 32}. Optuna (TPE), 20 trials per outer
   fold, selected by the validation reconstruction error, without looking
   at the outcome.

10. **Survival head.** The latents [z, u], standardized on train, enter a
    Cox ridge with 12 values of α between 0.01 and 3,000, the same model
    and grid as the clinical baseline; α is chosen by the validation
    C-index.

11. **Size:** about 130,000 parameters with K = 576 and d_u = 16.

12. **What the model is.** With the identity activation the autoencoder is
    linear end to end: a linear reduction structured by pathways, and the
    risk is a linear Cox whose coefficients are restricted to combinations
    of per-pathway directions. It is reported as such. PC1 per pathway +
    Cox is added as its deterministic reference.

13. **Configuration clean-up.** `dropout`, `weight_decay`, the batch size
    of 128 and the learning-rate lower bound of 10⁻⁵ leave
    `configs/model/pathway_ae.yaml`. The search space of
    item 9 rules, and λ₂ on W_e takes the role of weight decay. The VAE
    keeps its dropout and weight decay in `configs/model/vae.yaml`.

`configs/model/pathway_ae.yaml` changes accordingly:
`activation: identity`, the dense block with d_u in place of
`use_unassigned_node`, the decoder normalization, λ₂, the search space of
item 9 and the removals of item 13.

### Alternatives considered

- **ReLU as primary.** Rejected: dead nodes with about 271 patients. Kept
  as an exploratory sensitivity.
- **Projecting the decoder columns to norm 1 after each step.** Rejected:
  the reparametrization interacts better with Adam's moments.
- **λ₂ on encoder and decoder.** Rejected: on a unit-norm decoder the term
  is the constant K.
- **Non-negative encoder as primary.** Rejected: it explores the sign
  restrictions that "Illusion" recommends, but that work does not test
  this variant. Optional.
- **A supervised pathway network trained end to end on the outcome.**
  Rejected: the design isolates the representation (reconstruction only,
  the same Cox ridge head for every representation). The model is closer
  to VEGA and expiMap, whose masked linear decoder anchors each latent to
  its protein set.

### Consequences

- Without overlap, the optimum of each node is the first principal
  component of its group; with overlap the nodes interact. PC1 per pathway
  measures how much the autoencoder adds over that classical summary.
- Because the decoder already anchors each node to its proteins, the
  predictions of "Illusion", obtained on supervised networks with dense
  layers after the pathways, do not transfer directly.
- A check before the comparisons verifies that weights outside the mask
  are 0, that the overlaps of the permuted masks are identical and that the
  reconstruction error is at most 1.2 times the VAE's.
- Nodes with near-zero variance are monitored in every fit.
- Tests: `test_masked_linear_zeros_stay_zero`,
  `test_decoder_columns_unit_norm`, `test_nonnegative_encoder`,
  `test_unassigned_block_semantics`.

---

## ADR-0023 — TabPFN and Optuna as dependencies; local-only execution; interval formulation

**Date:** 2026-11-15
**Status:** Accepted

### Context

The pretrained arm needs a tabular foundation model. Four constraints frame
how it enters the project:

- **A new dependency needs an ADR** (rules of this file). `tabpfn` is not in
  `pyproject.toml`; Optuna is (`optuna>=4.0`), without an exact pin.
- **The ADNI Data Use Agreement** (Appendix A) forbids third-party AI tools
  that may retain participant data. A cloud API is excluded.
- **The package changes its default model between releases**, and the
  newest model is not necessarily the best: TabPFN-3 performed worse than
  2.5 in survival (Kim et al. 2026, appendix D.6) and scored 87 Elo points
  lower on biomedical tables (TabBench-Bio).
- **TabPFN does not handle censored data.** Adapting it to survival is part
  of the work.

### Decision

This ADR formalizes the design's TabPFN arm (version and execution,
protein preselection, interval formulation of survival) and its
reproducibility. The facts about the package are those stated in the
design; a feasibility test (`scripts/03f_tabpfn_feasibility.py`) checks
each of them against the installed package.

1. **Dependencies.** `tabpfn` and Optuna are pinned to exact versions in
   `environment.yml` and `pyproject.toml`. Those two files are the record
   of the versions; this ADR does not repeat the numbers.

2. **Two pinned models.**
   - **TabPFN-3.5** on the 7,005 proteins without preselection (it accepts
     up to 20,000 features), selected with
     `create_default_for_version(ModelVersion.V3_5)`.
   - **RealTabPFN-2.5** (up to 2,000 features) on k preselected proteins,
     loaded from its pinned checkpoint with `model_path`.

   The name and sha256 of each weight file are recorded as in item 12.
   The version and k are chosen in the inner validation.

3. **Preselection.** For each protein, a univariate Cox on the train fold;
   the k proteins with the largest |Wald z| are kept, with
   k ∈ {250, 500, 1,000, 2,000}. It is a supervised step, repeated inside
   every fold.

4. **Local only.** The weights are downloaded beforehand
   (`scripts/download_all_models.py`), `TABPFN_MODEL_CACHE_DIR` points to
   them and `TABPFN_DISABLE_TELEMETRY=1` switches telemetry off. No cloud
   API and no remote client: the data never leave the computer. The Prior
   Labs licence and token are handled manually, outside the code.

5. **Determinism.** The seed is the global one (42, `configs/base.yaml`)
   and the number of ensemble estimators is fixed by the feasibility test.
   Both are
   recorded as in item 12.

6. **Survival: interval formulation of Kim et al. (2026), K = 5** (four
   boundaries). The boundaries t_k are quantiles of the train event times.
   A single classifier receives the proteome and t_k as inputs, with label
   Y_ik = 1(T_i ≤ t_k); censored patients are missing labels, never
   negatives (a row exists only when t_k < C_i). The survival curve is made
   monotone by clipping, Ŝ(t_k | x) = 1 − max_{l ≤ k} p̂(x, t_l), and the
   risk is the mean probability of having converted over the boundaries.
   The risk is scored with the C-index like every other model, and the
   share of clipped predictions is reported.

7. **Censoring time of converters.** The rule needs C_i for converters
   too, and `cohort.parquet` stops their follow-up at the conversion. C_i
   comes from their last ADNIMERGE visit. Before the preregistration their
   follow-up after conversion is compared with that of non-converters: if
   it is clearly shorter, C_i becomes the administrative end of follow-up.
   The rule is fixed by that comparison (`scripts/04c_build_outcomes.py`).

8. **Comparators on the same table** (same rows, same feature options).
   - **H3 comparator:** logistic regression with an L2 penalty (12 values)
     and one intercept per boundary, logit p̂(x, t_k) = α_k + βᵀx, on the
     7,005 proteins or on k ∈ {250, 500, 1,000, 2,000}.
   - **Secondary:** `HistGradientBoostingClassifier` (learning rate
     ∈ [0.01, 0.3] log, leaves ∈ {7, 15, 31}, L2 ∈ [10⁻³, 10] log; Optuna,
     20 trials).

9. **Feature subsampling.** Since version 8.0.0 the package can split the
   features among the ensemble members, and a member might not see the
   time column. The feasibility test checks it with
   `get_inference_config()`. If it happens and cannot be avoided, **TabPFN and its comparators use one
   classifier per boundary** instead of the pooled table. The formulation
   chosen is recorded as in item 12 and in the preregistration.

10. **Decline (OE4).** `TabPFNRegressor` with the same pinned versions
    predicts the CDR-SB slope, against a penalized regression.

11. **Exploratory:** K = 10, C_i = ∞ for converters, and classification at
    730 days.

12. **Record of the values fixed by the feasibility test.** The `tabpfn`
    version, the name and sha256 of each weight file, the seed (42), the
    number of estimators and the formulation chosen (pooled table or one
    classifier per boundary) are written to `configs/model/tabpfn.yaml`,
    which is versioned. `reports/logs/tabpfn_feasibility.txt` keeps the
    detail (`reports/logs/` is not versioned), and the reproducibility
    record summarizes it in `docs/reproducibility.md`.

### Alternatives considered

- **Only the newest TabPFN.** Rejected: see Context. Both versions are
  pinned and the choice is made in the inner validation.
- **The package's default model, without an explicit version.** Rejected: a
  package update would change the model silently.
- **The TabPFN cloud API or a remote client.** Rejected: ADNI Data Use
  Agreement.
- **Classification at 730 days as the primary formulation.** Rejected: it
  discards the follow-up beyond 730 days and has far less precision
  (ADR-0017). Kept as exploratory.
- **Cox-elastic net as the H3 comparator.** Rejected as the primary one: it
  differs from TabPFN in the formulation and in the pretraining at once.
  It stays as Δ_práctico, without attribution of the cause.
- **Other adaptations** (an MTLR head on TabPFN embeddings, AFT with
  Buckley–James imputation, SurvPFN, Survival In-Context, TabPFN-Wide).
  Not adopted as primary; they are stretch alternatives if the pinned
  versions fail or their code becomes available.

### Consequences

- A check before the TabPFN arm runs: TabPFN runs without network or
  telemetry, with pinned version and weights, deterministically.
- The theoretical guarantee of Kim et al. (theorem 4.2) requires
  T ⟂ C | X and positivity. Informative censoring is outside it and is
  treated as a risk.
- CPU row limits are 5,000 for TabPFN-3.5 and 1,000 for earlier versions,
  and the interval table has about 1,000 rows, so RealTabPFN-2.5 may need
  a GPU or `TABPFN_ALLOW_CPU_LARGE_DATASET`. TabPFN-3.5 with 7,005 features
  may also need a GPU. The feasibility test decides.
- If t_k is diluted among 7,006 columns the classifier ignores time: the
  clipped fraction measures it, and the per-boundary formulation is the
  way out.
- Weight files and credentials never enter git.
- The feasibility test writes the values of item 12 to
  `configs/model/tabpfn.yaml` without a new ADR, and the TabPFN arm reads
  them from there. A new ADR is written only if the feasibility test
  contradicts something in this one.

---

## ADR-0024 — Repeated nested CV (5 × 5), within-fold C and corrected-t inference

**Date:** 2026-11-15
**Status:** Accepted

### Context

ADR-0006 fixed a single nested CV (5 outer folds, 3 inner) stratified by
`event × APOE4_carrier`, and rejected repeating it because it multiplied
the compute by 5. The previous plan reported bootstrap confidence intervals
over pooled out-of-fold predictions.

Both choices are too weak for the new question, which rests on small paired
differences between arms:

- A bootstrap over test patients measures the uncertainty of evaluating
  fixed models. It does not capture the variability of training, and naive
  CV intervals can cover far below their nominal level (Bates et al. 2024).
- Each fold has its own model, so risk scores from different folds are not
  on the same scale. Pooling predictions by rank creates comparisons
  between patients ordered by different models.

The file also carried a placeholder comment, "ADR-00XX — Nested CV fallback
if compute budget insufficient", from the previous plan.

### Decision

This ADR formalizes the design's evaluation protocol (repeated nested
cross-validation, aggregation across partitions) and its main interval
(the corrected t).

1. **Repeated nested CV, 5 × 5.** 5 outer folds (about 271 train and 68
   test patients) and 3 inner folds inside each train fold, stratified by
   event × APOE4 carrier (4 strata, as in ADR-0006), **repeated 5 times**
   with different partitions.
   - Repetition 1 is the existing `data/processed/cv_splits.pkl` (seed 42,
     sha256 `2bed7003…db67ed`).
   - Repetitions 2 to 5 are `cv_splits_rep{2..5}.pkl`, generated by
     `make_nested_cv_splits` with seeds 43 to 46.
   - This gives **J = 25** outer evaluations. In each repetition every
     patient receives exactly one test prediction.

2. **Everything is refitted in every repetition, hyperparameters
   included.** Reusing them would make the variation between repetitions
   understate the uncertainty.

3. **Primary aggregate: the within-fold C-index, C_w.** Harrell's C in
   which only pairs of patients of the same test fold are compared:

   C_w = Σ_k (concordant pairs in fold k) / Σ_k (comparable pairs in fold k)

   with ties in risk counting one half. It equals the mean of the per-fold
   C-indices weighted by their number of comparable pairs. The rank-pooled
   C-index stays as an exploratory sensitivity. The clinical reference
   (C = 0.804, rank-pooled, repetition 1) is recomputed with C_w.

4. **Primary interval: the corrected resampled t.** Comparisons are paired:
   every model predicts the same patients in the same folds. For each
   outer evaluation j, d_j is the difference in C-index (for H1,
   d_j = C_j(M) − (1/R) Σ_r C_j(Π_r M)). With J = 25 and
   n_te/n_tr ≈ 0.25:

   d̄ = (1/J) Σ_j d_j,   Var(d̄) = (1/J + n_te/n_tr) · s_d²,
   CI = d̄ ± t_{J−1} · √Var(d̄)

   where s_d² is the sample variance of the d_j. This is the corrected
   variance of Nadeau and Bengio (2003) in its form for repeated k-fold CV
   (Bouckaert and Frank 2004); the term n_te/n_tr compensates for the
   overlap between training sets. d̄ is the estimate of Δ, and C_w is
   reported as the performance of each arm.

5. **Comparison only: paired bootstrap** with B = 2,000 replicates,
   stratified by fold, recomputing and averaging the C of the R control
   masks in each replicate.

6. **Secondary metrics** are those of the design: Uno's C,
   time-dependent AUC at 24 and 36 months, integrated Brier between 0 and
   48 months, calibration at 36 months; R² and MAE for decline. Every IPCW
   weight uses the censoring Kaplan–Meier of the train fold.

7. **Fallback** (this resolves the placeholder). If the calendar slips, the
   design's order of cuts ends with repetitions 4 and 5. The decision to
   drop them is taken on compute time alone and before any Δ is computed,
   and the preregistration states this
   rule. Dropping them is a deviation from the preregistration and is
   recorded in an ADR.

This ADR **amends ADR-0006**: it keeps its stratification scheme and
reverses its rejection of repeated CV. The placeholder comment "ADR-00XX —
Nested CV fallback" is removed from this file in the same change.

### Alternatives considered

- **A single 5-fold CV with a bootstrap interval** (ADR-0006 and the
  previous plan). Rejected: the bootstrap ignores training variability.
  Kept as a comparison.
- **A naive t-test over the 25 fold differences.** Rejected: the training
  sets share patients, so the folds are not independent. That is what the
  n_te/n_tr term corrects.
- **More than 5 repetitions.** Rejected: with infinitely many, the standard
  error would fall by only 7%, because the n_te/n_tr term dominates. The
  limit is the 170 events, not the number of repetitions.
- **Rank-pooled C-index as the primary aggregate.** Rejected: see Context.
  Kept as an exploratory sensitivity.
- **Reusing the hyperparameters of repetition 1.** Rejected: see item 2.

### Consequences

- Repeating improves the coverage of the intervals, not the power: it adds
  no patients. The corrected-t standard error is about 1.2 times the
  bootstrap's, because it includes the variability of training. Expected
  power is in ADR-0025.
- Compute grows about fivefold relative to ADR-0006. The design puts the
  total at a few hundred CPU hours, which fit in a personal computer when
  parallelized over (repetition, outer fold).
- Seed 42 must reproduce `cv_splits.pkl` exactly
  (`scripts/03e_make_repeated_splits.py` checks it).
  `make_nested_cv_splits` already takes a seed, so neither
  `src/tfm/data/splits.py` nor `tests/test_splits.py` is modified for this.
- Sensitivities other than the 403 cohort run on a single repetition and
  are compared with that same repetition of the main analysis (ADR-0025).
- Inner and outer folds are never mixed, and risk scores are never pooled
  across folds for the primary metric.
- On acceptance, ADR-0006 gets an "Amended by ADR-0024" line.

---

## ADR-0025 — Margin m = 0.03, decision rules and preregistered sensitivities

**Date:** 2026-11-15
**Status:** Accepted

### Context

H1, H2 and H3 are equivalence or non-inferiority hypotheses (ADR-0017).
They mean nothing without a margin fixed in advance, and the expected
result (Δ_bio ≈ 0) is only credible if the margin, the decision rules, the
multiplicity scheme and the list of sensitivity analyses are public before
any result is seen.

These are choices of the author. They need no approval, but the tutor is
told before the preregistration is posted.

### Decision

This ADR formalizes the design's statistical inference (contrasts, margin,
reading of H1, randomization test of the mask, multiplicity, expected
power) and its preregistered sensitivities. All intervals are those of
ADR-0024.

1. **Margin: m = 0.03** in C-index, for equivalence and for
   non-inferiority. The results for **±0.02** are also reported. 0.03 is
   about the half-width of the 95% CI of a single C-index
   (0.016 × 1.96 ≈ 0.031) and 10% of what the clinical reference gains over
   chance (0.804 − 0.5). Smaller differences could not be told apart
   reliably in this cohort.

2. **Contrasts.**

   | Contrast | Null hypothesis | Concluded if… |
   |---|---|---|
   | H1: expert vs permuted (equivalence, TOST) | \|Δ_bio\| ≥ m | The 90% CI lies inside (−m, m) |
   | H1: expert vs permuted (superiority) | Δ_bio ≤ 0 | The 95% CI lies above 0 |
   | H3: TabPFN vs logistic (non-inferiority) | Δ_pre ≤ −m | The lower limit of the 90% CI (one-sided 95%) is above −m |
   | H2: co-expression vs expert (non-inferiority) | Δ_datos ≤ −m | As H3 |
   | H4: stability per mask | The expert residual does not exceed that of the permuted masks | p ≤ 0.05 in the randomization test |
   | H5: decline | ΔR² ≤ 0 | The 95% CI lies above 0 |

   In the TOST the p-value is the larger of the two one-sided ones.

3. **Reading of H1.** The table covers every possible result, checked from
   top to bottom; "inconclusive" is preregistered too.

   | Result | Reading |
   |---|---|
   | 95% CI entirely above +m | Biology helps, and relevantly |
   | 95% CI above 0 and 90% CI inside ±m | It helps, but less than the margin: no practical relevance |
   | 95% CI above 0 in the other cases | It helps; relevance uncertain |
   | 90% CI inside ±m and 95% CI includes 0 | Equivalent |
   | 95% CI entirely below 0 | The expert mask performs worse than its permutations |
   | Any other case | Inconclusive |

   A Δ_bio > 0 is read together with the other effects: if it holds
   against co-expression it indicates curated knowledge that the data do
   not contain; if it disappears against co-expression, coherence between
   proteins; if it disappears with Δ_bio⊥, an effect of the dominant axis.

4. **Upper bound.** H1 also reports the one-sided 95% upper bound of
   Δ_bio: how much biology adds at most, even if equivalence is not shown.

5. **Randomization test of the mask**, in addition to the corrected t:

   p = (1 + #{r : C(η_{Π_r M}) ≥ C(η_M)}) / (R + 1)

   With autoencoders, C is the mean of C_w over repetitions, R = 30 and
   the smallest p is 1/31 ≈ 0.032. With PC1 per pathway, C is the C_w of
   repetition 1, R = 999 and the smallest p is 0.001. The test conditions
   on the data: it says whether the expert mask is extreme among masks,
   not whether the result generalizes to other patients.

6. **Multiplicity.**
   - **H1 and H3 are distinct questions**, one about expert knowledge and
     one about pretraining. Each is tested at α = 0.05, their conclusions
     are not combined, and the preregistration says so. As a check, it is
     reported whether they also survive Holm.
   - Testing equivalence and superiority within H1 does not inflate the
     type I error, so there is no adjustment between them.
   - **Holm within {H2, H4, H5}**, and Holm within the contrasts against
     the clinical models as a separate family. The rule applies to the
     Holm-adjusted p-value; intervals are reported unadjusted.

7. **Four preregistered sensitivity analyses:**
   1. the 403-patient cohort without the follow-up filter (ADR-0019);
   2. the strict and the uniform permutation controls (ADR-0021);
   3. H1 after removing the dominant axis (Δ_bio⊥);
   4. only the aptamers on the list of Puerta et al. (2025) of aptamers
      measured reliably in CSF. The exact list and its reliability
      criterion are fixed in the preregistration
      (`scripts/05b_reliable_aptamers.py` builds the list).

   Every other sensitivity is exploratory, the restriction to aptamers
   with cis-pQTL included. Except for the 403 cohort, each
   sensitivity runs on a single CV repetition and is compared with that
   same repetition of the main analysis.

8. **Disagreement between cohorts.** If the 403 cohort lands in a different
   category of the decision table, both results are reported and the
   conclusion is stated as dependent on the follow-up filter (ADR-0019).

9. **Expected power**, corrected t, true difference Δ = 0
   (orientative, ρ is the correlation between the two arms' C-indices and
   will be measured and reported):

   | ρ | TOST ±0.03 | Non-inferiority 0.03 |
   |---|---|---|
   | 0.6 | 2% | 51% |
   | 0.7 | 24% | 62% |
   | 0.8 | 55% | 77% |
   | 0.9 | 92% | 96% |

   With ±0.02, equivalence is only reachable with ρ ≈ 0.9 (46%), and
   non-inferiority falls to 29–73%.

### Alternatives considered

- **m = 0.02 as the primary margin.** Rejected: with 170 events it is
  almost never demonstrable (see item 9). Reported as a secondary reading.
- **A larger margin.** Rejected: it would not be credible as a negligible
  difference; 0.03 is already 10% of the clinical reference's gain over
  chance.
- **Superiority test only.** Rejected: a non-significant result would say
  nothing, and the expected result is a null.
- **One family with Holm over H1 and H3.** Rejected as the primary rule:
  they are different questions whose conclusions are not combined. It is
  reported as a check.
- **Bootstrap intervals for the decisions.** Rejected: they would give
  more power (81% against 55% for the TOST at ρ = 0.8) only because they
  ignore the variability of training (ADR-0024).
- **Preregistering every sensitivity.** Rejected: four address the main
  threats (cohort selection, control contamination, the dominant axis,
  annotation noise); the rest are labelled exploratory.

### Consequences

- The realistic power of the H1 equivalence test is about 55% with
  ρ = 0.8 and almost nil with ρ = 0.6. "Inconclusive" is therefore a
  preregistered outcome, the primary result is Δ with its interval, and
  the one-sided upper bound says how much biology can add at most.
- TabPFN and the logistic regression are different models, so H3 will
  probably have a low ρ.
- The preregistration copies the margin, the tables and the list of
  sensitivities from this ADR. Any later deviation is recorded in an ADR
  and reported.
- `classify_h1` implements the table of item 3, and a test checks that
  every pair of intervals maps to exactly one label.
- The tutor is told these decisions before the preregistration is posted.

---

## ADR-0026 — Out of scope: DeepSurv, RSF, SHAP and the convergent-evidence stage

**Date:** 2026-11-15
**Status:** Accepted

### Context

The original proposal and the previous plan included pieces that the new
question (ADR-0017) does not need and that the calendar cannot carry:
DeepSurv heads and a Random Survival Forest baseline, a SHAP-based
interpretability stage, a convergent-evidence stage on external datasets
(GSE282742, AddNeuroMed, SEA-AD, ROSMAP) and R scripts for it.

Their leftovers are still in the repository: dependencies in
`pyproject.toml` (`shap`, `scanpy`, `anndata`, `pydeseq2`, `rpy2`), the
empty packages `src/tfm/convergent/` and `src/tfm/interpretability/`, the
empty folder `r_scripts/`, environment variables and paths for GEO, SEA-AD
and ROSMAP, and sections of `docs/data_dictionary.md`. Several accepted
ADRs also refer to them.

### Decision

This ADR formalizes the design's out-of-scope decision and the changes from
the original proposal.

The following are out of the scope of the thesis:

1. **DeepSurv.** Every learned representation (PCA, VAE, autoencoders)
   gets the same Cox ridge head, so the comparison isolates the
   representation.
2. **Random Survival Forest.**
3. **SHAP and the interpretability stage.** Their place is taken by the
   stability analysis (H4), the Cox-head coefficients of the pathway nodes
   and permutation importance.
4. **The convergent-evidence datasets:** GSE282742, AddNeuroMed, SEA-AD
   and ROSMAP. They become future work.
5. **The R scripts.**

The leftovers listed in Context are removed from the repository.

### Alternatives considered

- **Keep DeepSurv as a second head.** Rejected: a non-linear head trained
  on the outcome would mix the effect of the representation with that of
  the head, and add a tuning dimension to every arm.
- **Keep RSF as a baseline.** Rejected: the arms without prior are already
  covered by Cox-elastic net, PCA + Cox and VAE + Cox, and the non-linear
  reference without pretraining is the gradient boosting on the interval
  table (ADR-0023).
- **Keep SHAP on the pathway nodes.** Rejected: importances are only worth
  interpreting if the nodes are stable, which is what H4 measures first.
- **Keep convergent evidence as a central piece.** Rejected: it does not
  answer the new question and depends on external data and tooling
  outside the 17-week plan.

### Consequences

- `shap`, `scanpy`, `anndata`, `pydeseq2` and `rpy2` leave the
  dependencies; the environment gets smaller and no longer needs R.
- References in accepted ADRs are read as follows; none of those ADRs is
  edited:
  - ADR-0002: the `auton-survival` dependency deferred there is no longer
    needed, since no neural survival head remains.
  - ADR-0003: the convergent chain CSF → SEA-AD → ROSMAP is out of scope.
  - ADR-0005 and ADR-0015: monitoring the `unassigned` node through SHAP
    rankings no longer applies (ADR-0020).
  - ADR-0013, ADR-0015 and ADR-0016: the sensitivity rows defined there as
    "Pathway-AE + DeepSurv + …" (no ComBat, `max_size = ∞`, KNN
    imputation) survive as exploratory sensitivities of the new pipeline,
    with the Cox ridge head.
- The thesis has internal validation only. A single cohort is a limitation
  to state.
- `docs/methodology.md` §§5–8 still describe the previous plan until they
  are rewritten.

---

## ADR-0027 — joblib declared as a direct dependency (nested-CV runner)

**Date:** 2026-11-28
**Status:** Accepted (2026-11-28)

### Context

The plan for the nested-CV runner asks it to parallelize over (repetition,
outer fold) "with joblib", with one torch/BLAS thread per worker. `joblib`
is installed in the environment, but only as a dependency of scikit-learn:
`pyproject.toml` did not declare it. The fold-pipeline audit
(`scripts/03g_fold_pipeline_audit.py`) noticed this, used
`concurrent.futures` and left the decision to the runner.

The runner (`src/tfm/training/nested_cv.py`) is the piece every arm runs
through, for days in the autoencoder and TabPFN arms, on Windows and on
macOS.

### Decision

1. `joblib>=1.4` becomes a direct dependency in `pyproject.toml`
   (`environment.yml` installs from it, so it needs no change). Version 1.4
   is the first with `return_as="generator_unordered"`, which the runner
   uses to log every finished unit as it arrives; 1.5.3 is the version
   installed on 2026-11-28.
2. The runner uses `joblib.Parallel` with the `loky` backend,
   `inner_max_num_threads = nested_cv.threads_per_worker` (BLAS and OpenMP)
   and `torch.set_num_threads` inside each worker. `max_nbytes=None`
   disables joblib's memory mapping of large arrays, so workers get ordinary
   writable copies.
3. `n_jobs = 1` runs in the calling process, without joblib. The results do
   not depend on `n_jobs` (`tests/test_nested_cv.py::test_parallel_equals_serial`).

No package is installed or upgraded by this ADR.

### Alternatives considered

- **`concurrent.futures.ProcessPoolExecutor`** (standard library, as in
  `scripts/03g_fold_pipeline_audit.py`). Works, and avoids the declaration.
  Not chosen: it pickles the arm by reference only, needs hand-written
  thread caps through environment variables set before the pool starts, and
  has no reusable worker pool across calls. If the author prefers no new
  declared dependency, `_execute` in `nested_cv.py` is the only function to
  change.
- **Leaving joblib undeclared.** Rejected: an import that works only because
  another package happens to depend on it breaks silently when that package
  changes its dependencies.
- **Threads instead of processes.** Rejected: ComBat and most of the
  per-fold work are pure Python and hold the GIL.

### Consequences

- One more line in `pyproject.toml` and `joblib.*` in the mypy overrides
  (it ships no type stubs).
- Each worker process writes its own `reports/logs/<timestamp>_<module>.log`
  files, as already happened in the fold-pipeline audit.
- Gate G0 is defined by ADR-0017 to ADR-0026 and is not affected by this
  ADR.

---

## ADR-0028 — Preregistration registered on OSF under embargo (G0 redefined)

**Date:** 2026-11-28
**Status:** Accepted (2026-11-28). Amends ADR-0017 item 8 and its
consequence "provided the preregistration is public", and the reading of G0
as "preregistration public on OSF" in `configs/base.yaml`.

### Context

ADR-0017 item 8 asks for the plan to be "registered on OSF before any main
model is run (gate G0)", and the rest of the repository read G0 as a
**public** registration. While filling in the OSF form (template "Secondary
Data Preregistration"), the author chose not to make it public. OSF offers
an embargo (OSF help, "Welcome to Registrations & Preregistrations!", read
on 2026-11-28): the registration is frozen at
submission and its creation date is the submission date, whenever it is
approved; it stays private until the embargo ends, at most four years
later; the embargo can be ended early; view-only links can be shared; a DOI
is assigned only when the registration becomes public.

### Decision

1. **G0** = ADR-0017 to ADR-0026 Accepted **and** the preregistration
   submitted to OSF as a registration, public or under embargo. What counts
   is the submission: it fixes the date and freezes the content.
2. The preregistration is registered under the **longest embargo OSF
   allows**, four years from submission (for a submission on 2026-11-28,
   until 2030-11-27). The author may end it early, for example when the
   thesis is deposited; that needs no ADR.
3. **The registration is a private backup and the thesis does not mention
   it**: no OSF link, embargo or acronym in the thesis text. If anyone ever
   needs to check the plan's date, a view-only link can be created then.
4. The gate opens as before: the author sets `preregistration.g0_passed:
   true` and `preregistration.osf_url` (the registration's OSF URL, which
   only contributors can open during the embargo) in `configs/base.yaml`.
   The runner checks only that key and the URL prefix, so no code changes
   beyond the wording of one error message.
5. The registration's submission date and embargo end date are added at the
   end of this ADR once known.

### Alternatives considered

- **Public registration** (the previous plan). The strongest guarantee, since
  anyone can check it at once. Rejected by the author.
- **No OSF registration, only the git commit.** Rejected: the date of a
  commit in a private repository cannot be verified by third parties.
- **An OSF draft that is never submitted.** Rejected: a draft can be edited
  and has no registration date.

### Consequences

- Until the embargo ends, nobody outside the project can verify the
  registration, and it has no DOI; since the thesis does not mention it,
  the thesis presents the preregistration as the analysis plan closed in
  writing before G0.
- The wording of G0 was aligned in `configs/base.yaml`, `README.md`,
  `src/tfm/training/nested_cv.py` (error message) and the preregistration;
  every mention of OSF was removed from the thesis text.

### Registration record

- **Submitted:** 2026-11-28, with the template "Secondary Data
  Preregistration" (no attachment; contributors: the author only; license
  CC-By 4.0).
- **Embargo end:** 2030-11-27 (the longest OSF allows).
- **Gate:** `preregistration.g0_passed: true` and `osf_url` were set in
  `configs/base.yaml` on 2026-11-28.
- **Approval:** OSF approves a registration when every admin approves it or
  48 hours after submission; the author is the only admin.

---

## ADR-0029 — Sparse parametrization of the Pathway-AE's masked layers

**Date:** 2026-11-30
**Status:** Accepted (2026-11-30). Amends the wording of ADR-0022 item 7
(and its consequence on the check that weights outside the mask are 0); the
model does not change.

### Context

The first implementation stored the masked encoder and decoder of the
Pathway-AE as dense `(n_assigned, K)` matrices (5,305 × 576 with the expert mask) whose
entries outside the mask are zeros that never move, because the gradient is
masked too (ADR-0022 item 7). Only 35,434 of the 3,055,680 entries of each
matrix are connections, but Adam and the products read and write all of
them at every step, 6.2 million entries in all.

Whole fits were timed: about 870 wall hours for the autoencoder and VAE
arms and the stability analysis on a Windows laptop (Intel i5-1235U). The
heavy runs were therefore moved to a MacBook Pro M5. Measured there on
2026-11-30 (synthetic data, the real expert mask):

- `scripts/05c_representation_timing.py` on the Mac's CPU with 4 workers
  × 1 thread: Pathway-AE fits 7.5–8× faster than on the laptop, so the
  autoencoder and VAE arms ≈ 35 h and the stability analysis ≈ 82 h
  (`reports/logs/representation_timing_mac_cpu.txt`).
- A throughput benchmark of the repository's training step (a benchmark
  script that is not versioned; `reports/logs/mac_throughput_bench.txt`):
  the Mac reaches a ceiling of about 110 steps per second whatever the setup (CPU 4 × 1: 98.5;
  best, 5 workers × 2 threads: 109.6; GPU alone: 83–86; CPU and GPU
  together: 107.5). The dense step is limited by memory bandwidth, as on
  the laptop, so no setup gains more than about 11%. On the GPU,
  deterministic mode also refuses the `index_add` of the decoder norms.
- A prototype that keeps only the connections as parameters
  (`reports/logs/mac_sparse_prototype_bench.txt`) followed the dense model
  within 1.2e-6 (relative loss) over 200 Adam steps in float32 and reached
  317 / 586 steps per second (batches 64 / 32) with 8 workers × 1 thread:
  2.9× and 5.3× the dense ceiling.

### Decision

1. **Only the connections are parameters.** In `MaskedEncoder`,
   `NonNegativeMaskedEncoder` and `UnitNormMaskedDecoder`
   (`src/tfm/models/pathway_ae.py`, common base `SparseMaskedLayer`),
   `weight` is a vector with one entry per connection, in the row-major
   order of the mask (the order of `matrix[mask]`). The masked products are a
   gather of the inputs of each connection and an `index_add` into the nodes
   (encoder) or the proteins (decoder), computed with the connections in the
   first dimension. The dense block keeps `MaskedLinear` with a full mask,
   which also stays as the reference implementation of the masked product.
2. **Same model.** The function, the unit-norm decoder (ADR-0022 item 3), the
   penalties on the encoder's connections (item 4), the non-negative variant
   (item 5) and the optimizer are unchanged. The initial values are the same
   numbers: the dense uniform draw of `masked_xavier_uniform`, kept at the
   connections, with the same draws from the generator. The Adam updates are
   the same, since the dense gradient is 0 outside the mask and Adam works
   entry by entry. Only the floating-point order of the sums changes, so
   float32 results differ from the dense layers at rounding level, as they do
   with another thread count or machine.
3. **ADR-0022 item 7 now reads:** "Initialization: inside the mask, Xavier
   scaled by node size. Weights outside the mask are not parameters
   (ADR-0029), so they are 0 and cannot move." The first check before the
   comparisons ("weights outside the mask stay 0") holds by construction.
   `max_abs_outside_mask()` keeps its name and meaning: it places the stored
   weights at their positions and reads them where the current mask is
   False, so it is 0.0 unless the mask buffer is changed in place (then
   positive) or the weights no longer match the mask (then infinite).
4. **Every Pathway-AE run on real data uses it.** No result was produced
   with the dense layers on real data (they had only been run on synthetic
   data), so nothing is rerun.

### Alternatives considered

- **Keep the dense layers**, with the best setup of the benchmark (5 × 2):
  the autoencoder and VAE arms ≈ 31 h and the stability analysis ≈ 74 h on
  the Mac, no ADR. Rejected: about three more days of the Mac for the same
  model.
- **The GPU with masked dense sums** (deterministic, checked on 2026-11-30):
  slower than the CPU (83–86 steps per second) and it would take the GPU
  that the TabPFN arm needs. Rejected.
- **`torch.sparse` tensors** (COO or CSR products). Not measured; the
  gather + `index_add` form was measured, is deterministic on the CPU and
  needs no sparse-tensor autograd. Not pursued.
- **Fewer masks or seeds.** Would change the preregistered analysis (99
  masks for H4's Holm threshold, ADR-0021). Rejected.

### Consequences

- The `state_dict` of a masked layer holds the connection vector, not a
  matrix; loading a state with another mask resizes it. `parameter_matrix()`
  returns the free parameter as a matrix with zeros outside the mask, and
  `masked_weight()` the matrix the layer applies, as before.
- `sum(p.numel() for p in model.parameters())` now equals the effective
  parameter count (132,865 with the expert mask and d_u = 16, against
  6,173,357 stored entries before).
- Tests: `tests/test_pathway_ae.py` adapted to the vectors, plus
  `test_sparse_parametrization_trains_as_the_dense_layers` (a dense reference
  trained side by side for 60 Adam steps in float64: equal within 1e-12).
  Checked once against the previous dense module on the real expert mask:
  identical initial weights, loss within 2e-16, gradients within 3e-19 and
  weights within 2e-15 after 50 Adam steps (float64); one step on the
  laptop 120 → 38 ms (batch 64, one thread).
- The `index_add` is still refused by deterministic mode on the GPU, so the
  autoencoder arms run on the CPU.
- Confirmed on the Mac on 2026-11-30
  (`reports/logs/representation_timing_mac_cpu_sparse.txt`): the 26 fits of
  `scripts/05c_representation_timing.py` took 1.5 min (4.3 with the dense
  layers); Pathway-AE fits 2.7–3.8× faster, less than the step benchmark
  because per-epoch work now weighs more. Projection: the autoencoder and
  VAE arms ≈ 11 h, the stability analysis ≈ 19 h.
- Setup chosen with it: the autoencoder and VAE arms on the Mac's CPU with
  5 workers × 1 thread (25 units in 5 even rounds), the stability analysis
  with 8 × 1 (its fits are independent); 2 threads per worker no longer
  help.
- The preregistration is not edited: its text (the initialization, and the
  check of the weights outside the mask) describes the model, which is the
  same.

## ADR-0030 — Integrated Brier on the boundary grid only for the interval arms

**Date:** 2026-12-02
**Status:** Accepted (2026-12-02). A deviation from the preregistered plan,
recorded here as the preregistration requires for any deviation.

### Context

The preregistered plan lists, among the secondary metrics with no decision
rule, the "integrated Brier over 0–48 months (Cox models, with Breslow
survival) and on the boundary grid (every arm)". The boundary grid is each
outer fold's four interval boundaries t_1…t_4, the only times at
which the interval arms (`logit_interval`, `hgb_interval`,
`tabpfn_interval`) give a survival curve; computing the Cox arms on it too
would put both families on one grid.

What the stores hold (the nested-CV runner's `surv_<days>` columns):

- the Cox arms (`clinical_*`, `coxnet`, `pca_cox`, `pc1_cox`, `pae_cox`,
  `vae_cox`) keep Ŝ(t | x) only at the 16 quarterly horizons of
  `nested_cv.survival_times_days`, 91…1,461 days;
- the interval arms keep it at their fold's four boundaries and at 730 and
  1,095 days.

The boundaries differ by fold (medians 362, 700, 796 and 1,471 days); t_4
exceeds 1,461 days in 23 of the 25 outer folds (up to 1,690), and t_1–t_3
fall up to 13, 44 and 45 days from the nearest quarterly horizon
(`reports/logs/secondary_metrics.txt`). Neither the Breslow baseline nor the
train linear predictors are stored, so Ŝ of a Cox arm at a boundary cannot
be computed exactly without refitting the arm; `pc1_cox`, `pae_cox` and
`vae_cox` ran on the Mac.

### Decision

1. The integrated Brier on the boundary grid is computed for the three
   interval arms only, over each fold's own t_1…t_4.
2. The Cox arms get the integrated Brier over the stored quarterly horizons
   that every outer fold can weight (inside [min, max) of its test times and
   below its largest train time): 14 horizons, 274–1,461 days.
3. Every arm gets the Brier score at 730 and 1,095 days, exact from the
   stores: the common comparison between the two families.
4. The deviation is reported with the design changes and in the method of
   the secondary metrics (`docs/methodology.md`).

### Alternatives considered

- **Rerun the cheap Cox arms on the laptop** with the boundaries as extra
  survival horizons (clinical arms, `coxnet`, `pca_cox`; about 20 minutes,
  risks checked bit for bit). `pc1_cox` ran on the Mac (another BLAS) and
  `pae_cox` and `vae_cox` need the Mac, so the metric would still be missing
  for them. Not taken.
- **Interpolate the cumulative hazard −log Ŝ** linearly between the two
  neighbouring quarterly horizons, at t_1–t_3 only, and set every arm on
  {t_1, t_2, t_3}. Approximate, and t_4 is lost in every arm. Not taken.
- **Rerun every Cox arm with the boundaries**, on the laptop and on the Mac:
  several hours of the Mac for a descriptive secondary metric. Not taken.

### Consequences

- No integrated Brier compares a Cox arm with an interval arm over the same
  interval; across families only the Brier at 730 and 1,095 days compares
  them. No hypothesis, contrast or decision rule uses any Brier score.
- Related detail: the "0–48 months" grid of the Cox
  arms starts at 274 days, the first stored horizon inside the test times of
  every fold (183 days would be admissible in 22 folds only), so their
  integrated Brier is the mean Brier score over 274–1,461 days.
- Code: `src/tfm/evaluation/secondary_metrics.py`,
  `scripts/08c_secondary_metrics.py`, `configs/experiment/metrics.yaml`.
