"""Entry point of the reference models (``baseline.model=<name>``).

Reads the composition config ``configs/train_baselines.yaml`` (base + ADNI
data) and runs the requested model.

``baseline.model=clinical`` (the original clinical baseline, kept as it was)
fits a ridge-penalized
Cox model over the nine clinical covariates on repetition 1
(``data/processed/cv_splits.pkl``) with its own nested loop, and reports the
C-index and time-dependent AUC at 24 / 36 / 48 months per outer fold plus an
aggregate row that pools the out-of-fold predictions by rank, with a bootstrap
95% CI. Outputs:

* ``reports/tables/baseline_clinical.csv`` — per-fold + aggregate metrics.
* ``reports/logs/baseline_clinical.txt``   — inner-CV alpha trace + audit.

``baseline.model=clinical_light | clinical_full | clinical_csf``
runs one clinical arm through the shared runner
(:func:`tfm.training.nested_cv.run_nested_cv`) over the repeated nested CV
(5 × 5 outer folds, ``baseline.reps``), scored with the within-fold C-index
C_w (ADR-0024). No proteomics, so it is allowed before Gate G0. Outputs:

* the arm's prediction store: ``data/processed/predictions/<arm>.parquet``,
  ``…/inner/<arm>.parquet``, ``…/artifacts/<arm>__coef.parquet`` and
  ``reports/tables/folds/<arm>.csv``;
* ``reports/logs/baseline_<arm>.txt`` — covariates, alpha selection, per
  repetition metrics, and for ``clinical_full`` the check against the
  original clinical baseline;
* ``reports/tables/baseline_clinical_cw.csv`` (+ a LaTeX ``.tex``) and
  ``reports/logs/baseline_clinical_cw.txt`` — rebuilt after every run from
  the stores of the three clinical arms that exist: C_w per repetition and
  over all the folds, Uno's C, time-dependent AUC at 24 and 36 months, and
  the rank-pooled C next to C_w with the explanation of their difference.

``baseline.model=coxnet`` runs the Cox elastic net on the 7,005
proteins of the fold pipeline (:class:`tfm.models.baselines.CoxnetArm`) through
the same runner. It uses the proteome, so it needs Gate G0 (ADR-0017, ADR-0028:
the runner and :func:`load_cohort_data` refuse otherwise). Outputs:

* the arm's prediction store (``coxnet``), with the artifacts
  ``coxnet__coef`` (non-zero coefficients per fold) and ``coxnet__fit`` (the
  chosen ρ and α, the number of non-zero coefficients and the warnings of the
  fit, per fold), and ``reports/tables/folds/coxnet.csv``;
* ``reports/logs/baseline_coxnet.txt`` — per-fold choice and non-zero
  coefficients, the warnings of every fit and what they were, how often each
  protein was selected, and C_w per repetition and over the 25 folds.

``baseline.model=pca_cox`` runs PCA + Cox ridge on the same
proteome (:class:`tfm.models.baselines.PcaCoxArm`): the first k principal
components of each train fold, standardized on train, in a Cox ridge, with
(k, α) chosen by the mean inner C. It also needs Gate G0. Outputs:

* the arm's prediction store (``pca_cox``), with the artifacts
  ``pca_cox__coef`` (Cox coefficient of each component per fold) and
  ``pca_cox__fit`` (chosen k and α, variance explained, share of the linear
  predictor carried by PC1, warnings), and ``reports/tables/folds/pca_cox.csv``;
* ``reports/logs/baseline_pca_cox.txt`` — per-fold choice, how (k, α) was
  chosen, the weight of PC1 in the fitted models and, as an exploratory
  description, the univariate C of PC1 to PC5 and of log tau on each train
  fold, the warnings of every fit, the variance of PC1 checked against the
  dominant-axis table (``04b_dominant_axis.py``), and C_w per repetition and
  over the 25 folds.

``baseline.model=pc1_cox`` runs PC1 per pathway + Cox ridge on
the expert mask and its permutations. With ``baseline.variant=nopc1``
(Δ_bio⊥, ADR-0025) it runs the same arm on the proteome with the train-fold PC1
removed, repetition 1 only, into the store ``pc1_cox__nopc1`` with its own log
(``baseline_pc1_cox__nopc1.txt``) and H1 table (``pc1_cox__nopc1_h1.csv``);
the variant is declared in ``configs/train_baselines.yaml``
(:mod:`tfm.training.variants`) and no other model accepts one.

Logs and tables hold counts and aggregates only (no participant-level
values).
"""

from __future__ import annotations

import json
import pickle
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.data.fold_pipeline import FoldSpec, fold_matrices
from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.fold_summary import (
    ALL_REPS,
    pooled_vs_within,
    summarize_fold_table,
)
from tfm.evaluation.metrics import concordance, make_structured_target
from tfm.evaluation.statistical import corrected_resampled_t, randomization_p
from tfm.models.baselines import (
    CLINICAL_ARMS,
    WARNING_KINDS,
    ClinicalBaselineResult,
    ClinicalCoxArm,
    CoxnetArm,
    CoxnetSettings,
    PathwayPC1CoxArm,
    Pc1CoxSettings,
    PcaCoxArm,
    PcaCoxSettings,
    fit_pca,
    make_clinical_arm,
    ratio_key,
    run_clinical_baseline_cv,
)
from tfm.training.nested_cv import (
    SEED_AVERAGE,
    CohortData,
    PredictionStore,
    RunnerOptions,
    RunSummary,
    format_run_summary,
    load_cohort_data,
    read_fold_table,
    read_predictions,
    run_nested_cv,
    runner_options_from_config,
    store_from_config,
)
from tfm.training.variants import (
    apply_variant,
    read_variant,
    store_name,
    variant_lines,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

#: The models of this script that accept ``baseline.variant``.
VARIANT_MODELS: frozenset[str] = frozenset({"pc1_cox"})
_EXPECTED_COHORT_N: int = 339
#: Tolerance of the check against the original clinical baseline (same model,
#: same folds).
_BASELINE_TOL: float = 1e-9
#: Spanish row labels of the LaTeX table, in the order of its rows.
_ARM_LABELS_ES: dict[str, str] = {
    "clinical_light": "Ligero",
    "clinical_full": "Completo",
    "clinical_csf": "Completo + LCR",
}
#: Columns of ``baseline_clinical_cw.csv``.
CW_TABLE_COLUMNS: tuple[str, ...] = (
    "arm",
    "n_covariates",
    "rep",
    "n_folds",
    "n_comparable",
    "c_w",
    "c_fold_mean",
    "c_fold_min",
    "c_fold_max",
    "uno_c",
    "auc_24",
    "auc_36",
    "n_not_estimable",
    "n_comparable_pooled",
    "share_within",
    "c_between",
    "c_pooled",
    "risk_sd_ratio",
    "c_pooled_scaled",
)
#: Columns of :func:`tfm.evaluation.fold_summary.pooled_vs_within` joined to it.
_POOLED_JOIN: tuple[str, ...] = (
    "rep",
    "n_comparable_pooled",
    "share_within",
    "c_between",
    "c_pooled",
    "risk_sd_ratio",
    "c_pooled_scaled",
)


def _format_log(
    *,
    model: str,
    seed: int,
    input_paths: dict[str, Path],
    result: ClinicalBaselineResult,
    ridge_alphas: list[float],
    n_boot: int,
    boot_seed: int,
) -> str:
    """Render the human-readable audit log of the original clinical baseline."""
    table = result.table
    auc_cols = [c for c in table.columns if c.startswith("td_auc_")]

    lines: list[str] = [
        f"Clinical baseline (Cox ridge), model={model!r}",
        "=" * 64,
        "",
        "Methodology:",
        "  Cox proportional hazards with ridge (L2) penalty over the nine",
        "  baseline clinical covariates (age, sex, education, APOE4, MMSE,",
        "  CDRSB, ADAS13, FAQ, RAVLT-immediate). Ridge, not LASSO: at nine",
        "  covariates there is no selection problem and we want a stable",
        "  full-information reference (no feature selection).",
        "  Imputation (median continuous / mode categorical) and z-score",
        "  standardization are fit on the outer-train fold only and applied",
        "  to the matched outer-test fold; the ridge strength is selected on",
        "  the inner 3-fold by mean validation C-index. Discrimination:",
        "  Harrell C-index (primary) and Uno IPCW time-dependent AUC at",
        "  24 / 36 / 48 months (secondary). The aggregate row pools the",
        "  out-of-fold predictions; its C-index CI is a subject-level",
        f"  bootstrap (n_boot={n_boot}, seed={boot_seed}).",
        "",
        f"Seed (set_all_seeds): {seed}",
        f"Ridge alpha grid: {ridge_alphas}",
        "",
        "Input artifacts:",
    ]
    for name, path in input_paths.items():
        size = path.stat().st_size if path.exists() else -1
        lines.append(f"  - {name}: {path} ({size:,} bytes)")

    lines += ["", "Inner-CV ridge selection (mean validation C-index per alpha):", ""]
    for fold_idx, selection in enumerate(result.alpha_selections):
        lines.append(f"  outer fold {fold_idx} — best alpha = {selection.best_alpha:g}")
        for score in selection.scores:
            marker = " *" if score.alpha == selection.best_alpha else "  "
            lines.append(
                f"     {marker} alpha={score.alpha:>8g}  "
                f"mean C-index={score.mean_cindex:.4f}"
            )

    lines += ["", "Per-fold + aggregate metrics:", ""]
    header = (
        f"{'fold':>10}{'n_train':>9}{'n_test':>8}{'events':>8}"
        f"{'alpha':>9}{'c_index':>9}{'ci_low':>9}{'ci_high':>9}"
    )
    for col in auc_cols:
        header += f"{col:>12}"
    lines.append(header)
    lines.append("-" * len(header))
    for _, row in table.iterrows():
        alpha_repr = "" if pd.isna(row["best_alpha"]) else f"{row['best_alpha']:g}"
        lo = "" if pd.isna(row["c_index_ci_low"]) else f"{row['c_index_ci_low']:.4f}"
        hi = "" if pd.isna(row["c_index_ci_high"]) else f"{row['c_index_ci_high']:.4f}"
        line = (
            f"{str(row['fold']):>10}{int(row['n_train']):>9}{int(row['n_test']):>8}"
            f"{int(row['n_events_test']):>8}{alpha_repr:>9}{row['c_index']:>9.4f}"
            f"{lo:>9}{hi:>9}"
        )
        for col in auc_cols:
            val = row[col]
            line += f"{('nan' if pd.isna(val) else f'{val:.4f}'):>12}"
        lines.append(line)

    nan_horizons = [c for c in auc_cols if bool(pd.isna(table.iloc[-1][c]))]
    lines += [
        "",
        "Notes:",
        "  - Time-dependent AUC horizons outside a fold's follow-up support",
        "    are reported as NaN (Uno IPCW cannot estimate beyond the data);",
        "    this is expected for the longest horizon in shorter folds.",
    ]
    if nan_horizons:
        lines.append(
            f"  - Aggregate horizons not estimable: {', '.join(nan_horizons)}."
        )
    lines += [
        "  - Anti-leakage: imputer + scaler are fit on outer-train only;",
        "    predict_risk consumes only the fitted state (gated by",
        "    tests/test_baselines.py::test_scaler_fit_on_train_only).",
    ]
    return "\n".join(lines) + "\n"


def _run_clinical(cfg: DictConfig, seed: int) -> None:
    """The original clinical baseline (repetition 1, rank-pooled aggregate)."""
    data_cfg = cfg.data
    cohort_path = Path(str(data_cfg.outputs.cohort_parquet))
    covariates_path = Path(str(data_cfg.outputs.covariates_parquet))
    splits_path = Path(str(data_cfg.outputs.cv_splits_pkl))
    table_path = Path(str(cfg.baseline.outputs.clinical_table))
    log_path = Path(str(cfg.baseline.outputs.clinical_log))

    for name, path in (
        ("cohort", cohort_path),
        ("covariates", covariates_path),
        ("cv_splits", splits_path),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Clinical baseline input {name!r} not found at {path}. Run "
                "01_build_cohort.py, 01b_extract_covariates.py and "
                "03b_make_splits.py first."
            )

    logger.info("Reading inputs:")
    logger.info("  cohort:     %s", cohort_path)
    logger.info("  covariates: %s", covariates_path)
    logger.info("  cv_splits:  %s", splits_path)

    cohort = pd.read_parquet(cohort_path)
    covariates = pd.read_parquet(covariates_path)
    with splits_path.open("rb") as fh:
        splits = pickle.load(fh)

    if abs(len(cohort) - _EXPECTED_COHORT_N) > 2:
        logger.warning(
            "Cohort N=%d deviates from expected %d ± 2 (ADR-0009).",
            len(cohort),
            _EXPECTED_COHORT_N,
        )
    n_outer = int(cfg.splits.n_outer)
    if len(splits) != n_outer:
        raise ValueError(
            f"cv_splits.pkl has {len(splits)} outer folds; expected {n_outer} "
            "per configs/base.yaml `splits.n_outer`."
        )

    ridge_alphas = [float(a) for a in cfg.baseline.ridge_alphas]
    eval_times_months = [int(m) for m in cfg.baseline.eval_times_months]
    n_boot = int(cfg.baseline.bootstrap.n_boot)
    boot_seed = int(cfg.baseline.bootstrap.seed)

    logger.info(
        "Running clinical baseline: %d outer folds, alpha grid of %d, "
        "horizons %s months, n_boot=%d",
        n_outer,
        len(ridge_alphas),
        eval_times_months,
        n_boot,
    )

    result = run_clinical_baseline_cv(
        covariates,
        cohort,
        splits,
        alphas=ridge_alphas,
        eval_times_months=eval_times_months,
        n_boot=n_boot,
        boot_seed=boot_seed,
    )

    ensure_dir(table_path.parent)
    result.table.to_csv(table_path, index=False)
    logger.info("Wrote metrics table to %s", table_path)

    ensure_dir(log_path.parent)
    log_path.write_text(
        _format_log(
            model="clinical",
            seed=seed,
            input_paths={
                "cohort": cohort_path,
                "covariates": covariates_path,
                "cv_splits": splits_path,
            },
            result=result,
            ridge_alphas=ridge_alphas,
            n_boot=n_boot,
            boot_seed=boot_seed,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote audit log to %s", log_path)

    agg = result.table[result.table["fold"] == "aggregate"].iloc[0]
    print(
        "Clinical baseline done — aggregate C-index "
        f"{agg['c_index']:.3f} "
        f"[{agg['c_index_ci_low']:.3f}, {agg['c_index_ci_high']:.3f}]; "
        f"table at {table_path}."
    )


# -----------------------------------------------------------------------------
# The clinical arms through the shared runner.
# -----------------------------------------------------------------------------


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _write_text(path: Path, text: str) -> None:
    """Write UTF-8 text with LF line endings (identical on every platform)."""
    ensure_dir(path.parent)
    path.write_bytes(text.encode("utf-8"))


def covariate_missingness(
    clinical: pd.DataFrame, arm: ClinicalCoxArm, max_missing: dict[str, int]
) -> dict[str, int]:
    """Missing values of each covariate of the arm over the cohort (counts).

    Args:
        clinical: ``CohortData.clinical``.
        arm: The arm; its covariates are checked.
        max_missing: Covariate → largest number of missing values accepted
            (``baseline.max_missing``). Aβ42 has none after the clipping of
            ADR-0018, so a missing Aβ42 means the wrong covariate table.

    Returns:
        Covariate → number of missing values, for the arm's covariates.

    Raises:
        ValueError: If a covariate is absent or exceeds its limit.
    """
    absent = [c for c in arm.spec.features if c not in clinical.columns]
    if absent:
        raise ValueError(f"Arm {arm.name!r}: covariates not in the table: {absent}.")
    counts = {c: int(clinical[c].isna().sum()) for c in arm.spec.features}
    over = {
        c: (counts[c], int(limit))
        for c, limit in max_missing.items()
        if c in counts and counts[c] > int(limit)
    }
    if over:
        raise ValueError(
            f"Arm {arm.name!r}: missing values above the limit of "
            f"`baseline.max_missing` (found, limit): {over}. For abeta42 this "
            "means the table is not the clipped one of ADR-0018."
        )
    return counts


def _store_is_current(
    store: PredictionStore, name: str, data: CohortData, options: RunnerOptions
) -> bool:
    """Whether a store was written with the data and metric settings in use."""
    path = store.meta_path(name)
    if not (path.exists() and store.fold_table_path(name).exists()):
        return False
    identity = json.loads(path.read_text(encoding="utf-8")).get("identity", {})
    expected = {**options.identity(), "data_fingerprint": data.fingerprint}
    return all(identity.get(key) == value for key, value in expected.items())


def build_cw_table(
    store: PredictionStore, data: CohortData, options: RunnerOptions
) -> tuple[pd.DataFrame, list[str]]:
    """C_w summary of every clinical arm whose store is current.

    Args:
        store: The prediction store.
        data: The cohort the stores must have been written with.
        options: The runner options they must have been written with.

    Returns:
        The table (:data:`CW_TABLE_COLUMNS`; one row per arm and repetition
        plus ``rep == "all"``; the pooled columns are empty on the ``all``
        row, where pooling is undefined because every patient is predicted
        once per repetition), and the arms left out because their store is
        missing or was written with other data or settings.
    """
    frames: list[pd.DataFrame] = []
    skipped: list[str] = []
    for name, spec in CLINICAL_ARMS.items():
        if not _store_is_current(store, name, data, options):
            skipped.append(name)
            continue
        summary = summarize_fold_table(read_fold_table(store, name))
        predictions = read_predictions(store, name)
        pooled = pooled_vs_within(
            predictions[predictions["seed"] == SEED_AVERAGE], data.labels
        )
        pooled["rep"] = pooled["rep"].astype(str)
        merged = summary.merge(pooled[list(_POOLED_JOIN)], on="rep", how="left")
        merged["n_comparable_pooled"] = merged["n_comparable_pooled"].astype("Int64")
        merged.insert(0, "n_covariates", len(spec.features))
        merged.insert(0, "arm", name)
        frames.append(merged)
    if not frames:
        return pd.DataFrame(columns=list(CW_TABLE_COLUMNS)), skipped
    table = pd.concat(frames, ignore_index=True)[list(CW_TABLE_COLUMNS)]
    return table, skipped


def _es(value: float, digits: int = 3) -> str:
    """A number with a decimal comma, for the Spanish LaTeX table."""
    return f"{value:.{digits}f}".replace(".", ",")


def cw_table_tex(table: pd.DataFrame) -> str:
    """The LaTeX table (a ``tabular``, Spanish, decimal comma) from the CSV.

    One row per arm: C_w over all the folds, the range of C_w across
    repetitions, the range of the per-fold C, and the fold means of Uno's C
    and of the AUC at 24 and 36 months.
    """
    lines = [
        "% Generado por scripts/04_train_baselines.py a partir de",
        "% reports/tables/baseline_clinical_cw.csv. No editar a mano.",
        "\\begin{tabular}{l r r r r r r r}",
        "\\hline",
        "Modelo clínico & Cov. & $C_w$ & $C_w$ por rep. & C por part. & C de Uno & "
        "AUC 24 & AUC 36 \\\\",
        "\\hline",
    ]
    for name in CLINICAL_ARMS:
        rows = table[table["arm"] == name]
        if rows.empty:
            continue
        overall = rows[rows["rep"] == ALL_REPS].iloc[0]
        by_rep = rows[rows["rep"] != ALL_REPS]
        lines.append(
            f"{_ARM_LABELS_ES[name]} & {int(overall['n_covariates'])} & "
            f"{_es(overall['c_w'])} & "
            f"{_es(by_rep['c_w'].min())}--{_es(by_rep['c_w'].max())} & "
            f"{_es(overall['c_fold_min'])}--{_es(overall['c_fold_max'])} & "
            f"{_es(overall['uno_c'])} & {_es(overall['auc_24'])} & "
            f"{_es(overall['auc_36'])} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _alpha_trace(table: pd.DataFrame, alphas: tuple[float, ...]) -> list[str]:
    """Log lines on the ridge strengths chosen in the folds of a fold table."""
    params = [json.loads(p) for p in table["params"]]
    chosen = pd.Series([float(p["alpha"]) for p in params])
    counts = chosen.value_counts().sort_index()
    spans: list[float] = []
    inner_best: list[float] = []
    for p in params:
        inner = [c for c in p["inner_c"] if c is not None]
        if inner:
            spans.append(max(inner) - min(inner))
            inner_best.append(max(inner))
    n_edge = int(chosen.isin([alphas[0], alphas[-1]]).sum())
    lines = [
        f"Ridge strength chosen by mean inner C ({len(params)} outer folds; grid of "
        f"{len(alphas)} from {alphas[0]:g} to {alphas[-1]:g}):",
    ]
    lines += [f"  alpha {a:>8g}: {int(n):>3} folds" for a, n in counts.items()]
    lines += [
        f"  folds at an end of the grid          : {n_edge}",
        "  inner fits or scores that failed     : "
        f"{sum(int(p['n_inner_failed']) for p in params)}",
    ]
    if spans:
        lines += [
            "  mean inner C of the chosen alpha     : "
            f"mean over folds {np.mean(inner_best):.4f}",
            "  spread of the mean inner C over the grid (max - min), per fold: "
            f"median {np.median(spans):.4f}, max {np.max(spans):.4f}",
        ]
    return lines


def _summary_lines(summary: pd.DataFrame) -> list[str]:
    """A fixed-width block for a :func:`summarize_fold_table` result."""
    header = (
        f"{'rep':>5}{'folds':>7}{'pairs':>9}{'C_w':>9}{'C mean':>9}{'C min':>9}"
        f"{'C max':>9}{'Uno C':>9}{'AUC 24':>9}{'AUC 36':>9}{'NaN':>5}"
    )
    lines = [header, "-" * len(header)]
    for row in summary.itertuples(index=False):
        lines.append(
            f"{row.rep:>5}{row.n_folds:>7}{row.n_comparable:>9}{row.c_w:>9.4f}"
            f"{row.c_fold_mean:>9.4f}{row.c_fold_min:>9.4f}{row.c_fold_max:>9.4f}"
            f"{row.uno_c:>9.4f}{row.auc_24:>9.4f}{row.auc_36:>9.4f}"
            f"{row.n_not_estimable:>5}"
        )
    return lines


def _pooled_lines(pooled: pd.DataFrame) -> list[str]:
    """A fixed-width block for a :func:`pooled_vs_within` result."""
    header = (
        f"{'rep':>5}{'pairs within':>14}{'pairs pooled':>14}{'share':>8}"
        f"{'C_w':>9}{'C between':>11}{'C pooled':>10}{'sd ratio':>10}"
        f"{'C pooled scaled':>17}"
    )
    lines = [header, "-" * len(header)]
    for row in pooled.itertuples(index=False):
        lines.append(
            f"{row.rep:>5}{int(row.n_comparable_within):>14}"
            f"{int(row.n_comparable_pooled):>14}{row.share_within:>8.3f}"
            f"{row.c_w:>9.4f}{row.c_between:>11.4f}{row.c_pooled:>10.4f}"
            f"{row.risk_sd_ratio:>10.2f}{row.c_pooled_scaled:>17.4f}"
        )
    gap_raw = (pooled["c_pooled"] - pooled["c_w"]).to_numpy(dtype=float)
    gap_scaled = (pooled["c_pooled_scaled"] - pooled["c_w"]).to_numpy(dtype=float)
    lines += [
        "",
        f"C pooled - C_w over the {len(pooled)} repetitions: "
        f"{gap_raw.min():+.4f} to {gap_raw.max():+.4f} (mean {gap_raw.mean():+.4f}); "
        f"below C_w in {int((gap_raw < 0).sum())}.",
        "C pooled scaled - C_w: "
        f"{gap_scaled.min():+.4f} to {gap_scaled.max():+.4f} "
        f"(mean {gap_scaled.mean():+.4f}).",
    ]
    return lines


def _original_baseline_check(
    table: pd.DataFrame, pooled: pd.DataFrame, baseline_path: Path
) -> list[str]:
    """Compare ``clinical_full`` in repetition 1 with the original baseline table."""
    if not baseline_path.exists():
        return [
            f"Original baseline table not found ({baseline_path.name}): check skipped."
        ]
    rep1 = table[table["rep"] == 1].sort_values("outer_fold")
    if rep1.empty or 1 not in set(pooled["rep"]):
        return ["Repetition 1 is not in the store: original-baseline check skipped."]
    original = pd.read_csv(baseline_path)
    is_aggregate = original["fold"].astype(str) == "aggregate"
    per_fold = original[~is_aggregate]
    aggregate = float(original.loc[is_aggregate, "c_index"].iloc[0])
    if len(per_fold) != len(rep1):
        return [
            f"DIFF: the original baseline has {len(per_fold)} folds, repetition 1 has "
            f"{len(rep1)}."
        ]
    gap_fold = float(
        np.abs(
            rep1["c_harrell"].to_numpy() - per_fold["c_index"].to_numpy(dtype=float)
        ).max()
    )
    same_alpha = [json.loads(p)["alpha"] for p in rep1["params"]] == per_fold[
        "best_alpha"
    ].astype(float).tolist()
    pooled_rep1 = float(pooled.loc[pooled["rep"] == 1, "c_pooled"].iloc[0])
    gap_pooled = abs(pooled_rep1 - aggregate)

    def verdict(ok: bool) -> str:
        return "MATCH" if ok else "DIFF"

    return [
        f"Against the original clinical baseline ({baseline_path.name}), "
        "repetition 1, same alpha grid:",
        f"  per-fold Harrell C, max |difference| : {gap_fold:.2e} "
        f"{verdict(gap_fold <= _BASELINE_TOL)}",
        f"  alpha chosen in each fold            : {verdict(same_alpha)}",
        f"  rank-pooled C {pooled_rep1:.6f} vs original aggregate {aggregate:.6f}"
        f"       : {verdict(gap_pooled <= _BASELINE_TOL)}",
    ]


_POOLING_NOTE: tuple[str, ...] = (
    "Rank pooling against C_w",
    "------------------------",
    "The original baseline reported one Harrell C over the out-of-fold risks of the",
    "5 outer folds of repetition 1 put together (rank pooling): C = 0.804. Since",
    "ADR-0024 the performance of an arm is C_w, which counts a pair of patients",
    "only when both are in the same outer test fold, i.e. were ranked by the",
    "same fitted model:",
    "",
    "    C_w = sum_k concordant_k / sum_k comparable_k",
    "",
    "In one repetition every patient is predicted once, so the comparable pairs",
    "of the pooled C split exactly into within-fold pairs (those of C_w) and",
    "between-fold pairs, whose two risks come from two different models:",
    "",
    "    C_pooled = share * C_w + (1 - share) * C_between",
    "",
    "With five folds only about a fifth of the pairs are within a fold, so the",
    "pooled C is mostly C_between. A between-fold pair is meaningful only if",
    "the two models put risk on the same scale, and they need not: each outer",
    "fold chooses its own ridge strength, and a stronger penalty shrinks every",
    "coefficient, so the risks of a strongly penalized fold are compressed",
    "towards the middle of the pooled ranking whatever their order inside the",
    "fold. Two columns of the tables below measure it:",
    "",
    "  sd ratio        largest / smallest standard deviation of the risk among",
    "                  the folds of the repetition (1 = same spread everywhere);",
    "  C pooled scaled the pooled C after standardizing the risk inside each",
    "                  fold (mean 0, sd 1; predictions only, no outcome). It is",
    "                  a diagnostic, not a performance estimate.",
    "",
    "If the gap between the pooled C and C_w is the scale of each fold's model,",
    "C pooled scaled comes back to about C_w; each arm's block says by how much.",
    "C_w does not change under any increasing transformation of one fold's",
    "risks, which is why it is the primary metric and the pooled C is kept only",
    "as an exploratory sensitivity. C_w rests on about five times fewer pairs",
    "than the pooled C.",
    "",
)


def _store_mode(block: DictConfig) -> Literal["merge", "replace"]:
    """``baseline.store_mode``, checked."""
    if str(block.store_mode) not in ("merge", "replace"):
        raise ValueError(
            f"baseline.store_mode must be merge or replace, got {block.store_mode!r}."
        )
    return "replace" if str(block.store_mode) == "replace" else "merge"


def run_clinical_arm(cfg: DictConfig, name: str) -> RunSummary:
    """Run one clinical arm over the repeated nested CV and write its outputs.

    Args:
        cfg: The composed config (``configs/train_baselines.yaml``).
        name: A key of :data:`tfm.models.baselines.CLINICAL_ARMS`.

    Returns:
        The runner's summary (aggregates only).
    """
    block = cfg.baseline
    alphas = tuple(float(a) for a in block.ridge_alphas)
    reps = [int(r) for r in block.reps]
    mode = _store_mode(block)
    arm = make_clinical_arm(name, alphas)
    data = load_cohort_data(cfg, with_proteomics=False)
    missing = covariate_missingness(
        data.clinical, arm, {str(k): int(v) for k, v in block.max_missing.items()}
    )
    splits = load_repeated_splits(cfg)
    store = store_from_config(cfg)
    options = runner_options_from_config(cfg)
    summary = run_nested_cv(
        arm,
        splits,
        reps,
        data=data,
        store=store,
        options=options,
        n_jobs=int(cfg.nested_cv.n_jobs),
        mode=mode,
    )

    table = read_fold_table(store, name)
    predictions = read_predictions(store, name)
    pooled = pooled_vs_within(
        predictions[predictions["seed"] == SEED_AVERAGE], data.labels
    )
    fold_summary = summarize_fold_table(table)
    surv_columns = [c for c in predictions.columns if c.startswith("surv_")]
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    lines = [
        f"Clinical arm {name!r} (Cox ridge) over the repeated nested CV",
        "=" * 72,
        f"Run (UTC)        : {stamp}",
        f"Git SHA (HEAD)   : {_resolve_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Repetitions run  : {reps} (store mode {mode!r}); in the store: "
        f"{sorted(int(r) for r in table['rep'].unique())}",
        f"Cohort           : {data.n} patients, "
        f"{int(data.labels['event'].sum())} events; no proteomics (pre-G0 allowed)",
        f"Data fingerprint : {data.fingerprint}",
        f"Metric settings  : Uno's C truncated at {options.eval.uno_tau_days:g} days;"
        f" AUC at {options.eval.auc_days['auc_24']:g} and "
        f"{options.eval.auc_days['auc_36']:g} days; IPCW from each train fold",
        "",
        "Model",
        "-----",
        "Cox proportional hazards with a ridge penalty (scikit-survival). In each",
        "outer train fold: continuous covariates imputed by the train median and",
        "categorical ones by the train mode, all z-scored with the train fold;",
        "alpha chosen by the mean validation C of the 3 inner folds (first alpha",
        "of the grid on ties); refit on the outer train fold; Breslow baseline for",
        f"the stored survival ({len(surv_columns)} horizons). Everything is refitted",
        "in every repetition (ADR-0024).",
        f"Continuous  : {list(arm.spec.continuous)}",
        f"Categorical : {list(arm.spec.categorical)}",
        f"Natural log : {list(arm.spec.log) or 'none'}",
        "",
        "Missing values over the cohort (count per covariate; imputed in the fold):",
    ]
    lines += [f"  {column:<16}: {count}" for column, count in missing.items()]
    flag = "abeta42_saturated_high"
    if "abeta42" in arm.spec.features and flag in data.clinical.columns:
        lines.append(
            f"  abeta42 at the clipping bound of ADR-0018 (flagged): "
            f"{int(data.clinical[flag].astype(bool).sum())}; the flag is not a "
            "covariate"
        )
    lines += ["", *_alpha_trace(table, alphas), ""]
    lines += [
        "Per repetition and over every fold (Uno's C and AUC: mean over folds;",
        "NaN = fold metrics that could not be estimated):",
        "",
        *_summary_lines(fold_summary),
        "",
        "Outer test folds: "
        f"{int(table['n_test'].min())}-{int(table['n_test'].max())} patients, "
        f"{int(table['n_events'].min())}-{int(table['n_events'].max())} events; "
        f"train {int(table['n_train'].min())}-{int(table['n_train'].max())}.",
        "",
        "Rank-pooled C next to C_w (columns explained in baseline_clinical_cw.txt):",
        "",
        *_pooled_lines(pooled),
        "",
    ]
    if name == "clinical_full":
        lines += [
            *_original_baseline_check(
                table, pooled, Path(str(block.outputs.clinical_table))
            ),
            "",
        ]
    lines += ["Runner", "------", format_run_summary(summary).rstrip("\n")]
    log_path = Path(str(block.outputs.arm_log).format(arm=name))
    _write_text(log_path, "\n".join(lines) + "\n")
    logger.info("Wrote the arm log to %s", log_path)

    _write_cw_outputs(cfg, store, data, options, stamp)
    return summary


def _write_cw_outputs(
    cfg: DictConfig,
    store: PredictionStore,
    data: CohortData,
    options: RunnerOptions,
    stamp: str,
) -> None:
    """Rebuild the C_w table, its LaTeX version and its log from the stores."""
    outputs = cfg.baseline.outputs
    table, skipped = build_cw_table(store, data, options)
    csv_path = Path(str(outputs.cw_table))
    _write_text(csv_path, table.to_csv(index=False, lineterminator="\n"))
    tex_path = Path(str(outputs.cw_tex))
    _write_text(tex_path, cw_table_tex(table))

    lines = [
        "Clinical arms: C_w over the repeated nested CV",
        "=" * 58,
        f"Run (UTC)      : {stamp}",
        f"Git SHA (HEAD) : {_resolve_git_sha()}",
        f"Arms in the table: {sorted(table['arm'].unique())}",
    ]
    if skipped:
        lines.append(
            f"Arms left out (no store, or written with other data or metric "
            f"settings; rerun them): {skipped}"
        )
    lines += ["", *_POOLING_NOTE]
    for name in CLINICAL_ARMS:
        rows = table[table["arm"] == name]
        if rows.empty:
            continue
        by_rep = rows[rows["rep"] != ALL_REPS]
        overall = rows[rows["rep"] == ALL_REPS].iloc[0]
        lines += [
            f"{name} ({int(overall['n_covariates'])} covariates)",
            "-" * 40,
            *_summary_lines(rows.drop(columns=["arm", "n_covariates"])),
            "",
            *_pooled_lines(by_rep.assign(n_comparable_within=by_rep["n_comparable"])),
            "",
            f"C_w over {int(overall['n_folds'])} folds: {overall['c_w']:.4f}; across "
            f"repetitions {by_rep['c_w'].min():.4f} to {by_rep['c_w'].max():.4f} "
            f"(sd {by_rep['c_w'].std(ddof=1):.4f}); rank-pooled C "
            f"{by_rep['c_pooled'].min():.4f} to {by_rep['c_pooled'].max():.4f}.",
            "",
        ]
    lines += [
        f"Table : {csv_path.name} (one row per arm and repetition, plus 'all')",
        f"LaTeX : {tex_path.name}",
    ]
    log_path = Path(str(outputs.cw_log))
    _write_text(log_path, "\n".join(lines) + "\n")
    logger.info("Wrote %s, %s and %s", csv_path, tex_path, log_path)


# -----------------------------------------------------------------------------
# The Cox elastic net on the proteome.
# -----------------------------------------------------------------------------

#: Proteins listed by selection frequency in the coxnet log.
_TOP_PROTEINS: int = 15


def _gene_symbols(cfg: DictConfig) -> dict[str, str]:
    """SeqId → gene symbol from the aptamer metadata (empty if absent)."""
    path_value = cfg.data.outputs.get("aptamer_meta_parquet")
    if path_value is None or not Path(str(path_value)).exists():
        return {}
    meta = pd.read_parquet(Path(str(path_value)))
    if "EntrezGeneSymbol" not in meta.columns:
        return {}
    return {str(k): str(v) for k, v in meta["EntrezGeneSymbol"].items()}


def _params(table: pd.DataFrame) -> list[dict[str, Any]]:
    return [json.loads(p) for p in table["params"]]


def coxnet_fold_lines(table: pd.DataFrame, fits: pd.DataFrame) -> list[str]:
    """Per-fold choice, non-zero coefficients and scores (one line per fold)."""
    merged = table.merge(fits, on=["rep", "outer_fold", "mask_id"], how="left")
    header = (
        f"{'rep':>4}{'fold':>5}{'rho':>6}{'a_idx':>6}{'alpha':>10}{'nonzero':>8}"
        f"{'dev':>7}{'lp_sd':>7}{'inner C':>9}{'test C':>8}{'Uno C':>8}"
        f"{'warn p/i/f':>12}"
    )
    lines = [header, "-" * len(header)]
    for row in merged.itertuples(index=False):
        params = json.loads(str(row.params))
        key = ratio_key(float(params["l1_ratio"]))
        inner_c = params["inner_c"][key][int(params["alpha_index"])]
        warn = params["warnings"]
        n_path = sum(int(warn["path"][k]) for k in WARNING_KINDS)
        n_inner = sum(int(warn["inner"][k]) for k in WARNING_KINDS)
        n_fit = sum(int(getattr(row, f"warn_{k}")) for k in WARNING_KINDS)
        lines.append(
            f"{int(row.rep):>4}{int(row.outer_fold):>5}{float(row.l1_ratio):>6.1f}"
            f"{int(row.alpha_index):>6}{float(row.alpha):>10.4g}{int(row.n_nonzero):>8}"
            f"{float(row.deviance_ratio):>7.3f}{float(row.train_lp_sd):>7.2f}"
            f"{('nan' if inner_c is None else f'{inner_c:.4f}'):>9}"
            f"{float(row.c_harrell):>8.4f}{float(row.uno_c):>8.4f}"
            f"{f'{n_path}/{n_inner}/{n_fit}':>12}"
        )
    return lines


def coxnet_selection_lines(table: pd.DataFrame, settings: CoxnetSettings) -> list[str]:
    """How (ρ, α) was chosen across the folds."""
    params = _params(table)
    ratios = pd.Series([float(p["l1_ratio"]) for p in params])
    index = np.array([int(p["alpha_index"]) for p in params])
    n_path = [len(p["alphas"][ratio_key(float(p["l1_ratio"]))]) for p in params]
    at_end = int(sum(int(k) == n - 1 for k, n in zip(index, n_path, strict=True)))
    spans: list[float] = []
    chosen_c: list[float] = []
    for p in params:
        values = [c for grid in p["inner_c"].values() for c in grid if c is not None]
        if values:
            spans.append(max(values) - min(values))
        key = ratio_key(float(p["l1_ratio"]))
        value = p["inner_c"][key][int(p["alpha_index"])]
        if value is not None:
            chosen_c.append(float(value))
    lines = [
        f"(rho, alpha) chosen by mean inner C ({len(params)} outer folds; rho in "
        f"{list(settings.l1_ratios)}, paths of {settings.n_alphas} alpha from the "
        "outer train fold, index 0 = largest alpha = null model):",
    ]
    for ratio in settings.l1_ratios:
        lines.append(f"  rho {ratio:>4}: {int((ratios == ratio).sum()):>3} folds")
    lines += [
        f"  alpha index: min {int(index.min())}, median {float(np.median(index)):g}, "
        f"max {int(index.max())}",
        f"  folds at index 0 (null model chosen)  : {int((index == 0).sum())}",
        f"  folds at the end of the path          : {at_end}",
        "  inner grid cells not scored (NaN)     : "
        f"{sum(int(p['n_inner_failed']) for p in params)}",
    ]
    if chosen_c:
        lines.append(
            f"  mean inner C of the chosen point      : mean over folds "
            f"{np.mean(chosen_c):.4f} (min {min(chosen_c):.4f}, "
            f"max {max(chosen_c):.4f})"
        )
    if spans:
        lines.append(
            "  spread of the mean inner C over the grid (max - min), per fold: "
            f"median {np.median(spans):.4f}, max {np.max(spans):.4f}"
        )
    return lines


def coxnet_warning_lines(table: pd.DataFrame, fits: pd.DataFrame) -> list[str]:
    """Every warning of every fit, by kind and by fold (never filtered out)."""
    params = _params(table)
    totals = {
        stage: {k: 0 for k in WARNING_KINDS} for stage in ("path", "inner", "final")
    }
    messages: set[str] = set()
    where: list[str] = []
    for row, p in zip(table.itertuples(index=False), params, strict=True):
        warn = p["warnings"]
        for stage in ("path", "inner"):
            for kind in WARNING_KINDS:
                count = int(warn[stage][kind])
                totals[stage][kind] += count
                if count:
                    where.append(
                        f"    rep {int(row.rep)} outer {int(row.outer_fold)}: "
                        f"{count} {kind} in the {stage} fits"
                    )
            messages.update(warn[stage]["other_messages"])
    for row in fits.itertuples(index=False):
        for kind in WARNING_KINDS:
            count = int(getattr(row, f"warn_{kind}"))
            totals["final"][kind] += count
            if count:
                where.append(
                    f"    rep {int(row.rep)} outer {int(row.outer_fold)}: {count} "
                    f"{kind} in the final fit (rho {float(row.l1_ratio):g}, alpha "
                    f"index {int(row.alpha_index)})"
                )
    n_folds = len(params)
    n_ratios = len(p["alphas"]) if params else 0
    lines = [
        "Warnings raised by scikit-survival, recorded (not filtered) in every fit:",
        f"  path fits on the outer train ({n_ratios} per fold, {n_folds * n_ratios} "
        "in all): " + ", ".join(f"{k} {v}" for k, v in totals["path"].items()),
        "  inner fits (one per rho and inner fold): "
        + ", ".join(f"{k} {v}" for k, v in totals["inner"].items()),
        f"  final fits on the outer train ({len(fits)}): "
        + ", ".join(f"{k} {v}" for k, v in totals["final"].items()),
        "  (the inner-prediction fits repeat a prefix of an inner fit on the same",
        "  data, so their warnings are a subset of those counted above)",
    ]
    if where:
        lines += ["  where:", *where]
    if messages:
        lines += [
            "  texts of the 'other' warnings:",
            *(f"    {m}" for m in sorted(messages)),
        ]
    if not any(v for stage in totals.values() for v in stage.values()):
        lines.append("  none: no ConvergenceWarning, no all-zero path, nothing else.")
    return lines


def coxnet_protein_lines(
    coef: pd.DataFrame, n_folds: int, symbols: dict[str, str]
) -> list[str]:
    """How often each protein got a non-zero coefficient (descriptive)."""
    if coef.empty:
        return [
            "No protein was selected in any fold (every fold chose the null model)."
        ]
    per_fold = coef.groupby(["rep", "outer_fold"])["protein"].nunique()
    freq = coef.groupby("protein").agg(
        folds=("coef", "size"),
        positive=("coef", lambda c: float((c > 0).mean())),
        mean_coef=("coef", "mean"),
    )
    freq = freq.sort_values(["folds", "mean_coef"], ascending=[False, False])
    lines = [
        f"Proteins with a non-zero coefficient: {len(freq)} distinct over {n_folds} "
        f"folds; per fold median {float(per_fold.median()):g} "
        f"(min {int(per_fold.min())}, max {int(per_fold.max())}, folds with none "
        f"{n_folds - len(per_fold)}).",
        f"  selected in every fold: {int((freq['folds'] == n_folds).sum())}; in at "
        f"least half: {int((freq['folds'] >= n_folds / 2).sum())}; in one fold only: "
        f"{int((freq['folds'] == 1).sum())}",
        f"  the {min(_TOP_PROTEINS, len(freq))} most often selected (folds, share of "
        "positive coefficients, mean coefficient per train sd):",
    ]
    for seq_id, row in freq.head(_TOP_PROTEINS).iterrows():
        symbol = symbols.get(str(seq_id), "?")
        lines.append(
            f"    {str(seq_id):<10} {symbol:<12} {int(row['folds']):>3} folds, "
            f"positive {float(row['positive']):.2f}, "
            f"mean {float(row['mean_coef']):+.4f}"
        )
    return lines


def run_coxnet_arm(cfg: DictConfig, *, base_yaml: Path | None = None) -> RunSummary:
    """Run the Cox elastic net over the repeated nested CV.

    Args:
        cfg: The composed config (``configs/train_baselines.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only; default the
            project's ``configs/base.yaml``).

    Returns:
        The runner's summary (aggregates only).

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
    """
    block = cfg.baseline
    reps = [int(r) for r in block.reps]
    mode = _store_mode(block)
    settings = CoxnetSettings.from_config(block.coxnet)
    arm = CoxnetArm(settings)
    data = load_cohort_data(cfg, with_proteomics=True, base_yaml=base_yaml)
    assert data.proteome is not None
    splits = load_repeated_splits(cfg)
    store = store_from_config(cfg)
    options = runner_options_from_config(cfg)
    summary = run_nested_cv(
        arm,
        splits,
        reps,
        data=data,
        store=store,
        options=options,
        n_jobs=int(cfg.nested_cv.n_jobs),
        mode=mode,
    )

    name = arm.name
    table = read_fold_table(store, name)
    fits = pd.read_parquet(store.artifact_path(name, "fit"))
    coef_path = store.artifact_path(name, "coef")
    coef = (
        pd.read_parquet(coef_path)
        if coef_path.exists()
        else pd.DataFrame(columns=["rep", "outer_fold", "protein", "coef"])
    )
    predictions = read_predictions(store, name)
    pooled = pooled_vs_within(
        predictions[predictions["seed"] == SEED_AVERAGE], data.labels
    )
    fold_summary = summarize_fold_table(table)
    surv_columns = [c for c in predictions.columns if c.startswith("surv_")]
    nonzero = fits["n_nonzero"].astype(int)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    lines = [
        "Cox elastic net on the proteome (arm 'coxnet') over the " "repeated nested CV",
        "=" * 72,
        f"Run (UTC)        : {stamp}",
        f"Git SHA (HEAD)   : {_resolve_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Gate G0          : {data.gate.reason if data.gate else 'not read'}",
        f"Repetitions run  : {reps} (store mode {mode!r}); in the store: "
        f"{sorted(int(r) for r in table['rep'].unique())}",
        f"Cohort           : {data.n} patients, "
        f"{int(data.labels['event'].sum())} events; proteome "
        f"{data.proteome.X_log2.shape[1]} aptamers",
        f"Data fingerprint : {data.fingerprint}",
        f"Metric settings  : Uno's C truncated at {options.eval.uno_tau_days:g} days;"
        f" AUC at {options.eval.auc_days['auc_24']:g} and "
        f"{options.eval.auc_days['auc_36']:g} days; IPCW from each train fold",
        "",
        "Model",
        "-----",
        "Cox proportional hazards with an elastic-net penalty (scikit-survival "
        f"{arm.config['sksurv_version']},",
        "CoxnetSurvivalAnalysis) on every protein of the fold pipeline (ComBat,",
        "train-median imputation, train z-score; inner folds refit the whole chain",
        "on inner train). In each outer fold, for each rho, a path of alpha is",
        "computed on the outer train fold and reused in its three inner folds;",
        "(rho, alpha) is chosen by the mean validation C of the inner folds (first",
        "point of the grid on ties: smaller rho, larger alpha); the model is refitted",
        "on the outer train fold along the path down to the chosen alpha (the",
        "coefficients there equal those of the full path). Breslow baseline of the",
        f"train fold for the stored survival ({len(surv_columns)} horizons), computed",
        "with reverse cumulative sums (tfm.models.baselines.breslow_baseline). No",
        "clinical covariate. Everything is refitted in every repetition.",
        f"Settings: {json.dumps(settings.as_config())}",
        "",
        "Per fold (rho, alpha index in the path, alpha, non-zero coefficients,",
        "deviance ratio and sd of the linear predictor on the train fold, mean",
        "inner C of the chosen point, Harrell and Uno C on the test fold, warnings",
        "of the path / inner / final fits):",
        "",
        *coxnet_fold_lines(table, fits),
        "",
        f"Non-zero coefficients per fold: median {float(nonzero.median()):g}, "
        f"min {int(nonzero.min())}, max {int(nonzero.max())}.",
        "",
        *coxnet_selection_lines(table, settings),
        "",
        *coxnet_warning_lines(table, fits),
        "",
        *coxnet_protein_lines(coef, len(table), _gene_symbols(cfg)),
        "",
        "Per repetition and over every fold (Uno's C and AUC: mean over folds;",
        "NaN = fold metrics that could not be estimated):",
        "",
        *_summary_lines(fold_summary),
        "",
        "Outer test folds: "
        f"{int(table['n_test'].min())}-{int(table['n_test'].max())} patients, "
        f"{int(table['n_events'].min())}-{int(table['n_events'].max())} events; "
        f"train {int(table['n_train'].min())}-{int(table['n_train'].max())}.",
        "",
        "Rank-pooled C next to C_w (exploratory; columns explained in",
        "baseline_clinical_cw.txt):",
        "",
        *_pooled_lines(pooled),
        "",
        "Runner",
        "------",
        format_run_summary(summary).rstrip("\n"),
    ]
    log_path = Path(str(block.outputs.arm_log).format(arm=name))
    _write_text(log_path, "\n".join(lines) + "\n")
    logger.info("Wrote the arm log to %s", log_path)
    return summary


# -----------------------------------------------------------------------------
# PCA + Cox ridge on the proteome.
# -----------------------------------------------------------------------------

#: Largest |difference| accepted between the variance share of PC1 here and
#: in the dominant-axis table (same fold matrices; both in
#: float64 from float32 inputs).
_PC1_TOL: float = 1e-6


def _inner_c_at(params: dict[str, Any]) -> float | None:
    value = params["inner_c"][str(int(params["k"]))][int(params["alpha_index"])]
    return None if value is None else float(value)


def pca_cox_fold_lines(table: pd.DataFrame, fits: pd.DataFrame) -> list[str]:
    """Per-fold choice, variance explained and scores (one line per fold)."""
    merged = table.merge(fits, on=["rep", "outer_fold", "mask_id"], how="left")
    header = (
        f"{'rep':>4}{'fold':>5}{'k':>4}{'alpha':>8}{'var k':>7}{'var PC1':>8}"
        f"{'PC1 lp':>8}{'lp_sd':>7}{'inner C':>9}{'test C':>8}{'Uno C':>8}"
        f"{'warn i/f':>10}"
    )
    lines = [header, "-" * len(header)]
    for row in merged.itertuples(index=False):
        params = json.loads(str(row.params))
        inner_c = _inner_c_at(params)
        n_inner = sum(int(params["warnings"][k]) for k in WARNING_KINDS)
        n_fit = sum(int(getattr(row, f"warn_{k}")) for k in WARNING_KINDS)
        lines.append(
            f"{int(row.rep):>4}{int(row.outer_fold):>5}{int(row.k):>4}"
            f"{float(row.alpha):>8g}{float(row.var_k):>7.3f}"
            f"{float(row.var_pc1):>8.4f}{float(row.lp_share_pc1):>8.3f}"
            f"{float(row.train_lp_sd):>7.2f}"
            f"{('nan' if inner_c is None else f'{inner_c:.4f}'):>9}"
            f"{float(row.c_harrell):>8.4f}{float(row.uno_c):>8.4f}"
            f"{f'{n_inner}/{n_fit}':>10}"
        )
    return lines


def pca_cox_selection_lines(table: pd.DataFrame, settings: PcaCoxSettings) -> list[str]:
    """How (k, α) was chosen across the folds."""
    params = _params(table)
    ks = pd.Series([int(p["k"]) for p in params])
    alphas = pd.Series([float(p["alpha"]) for p in params])
    grid = settings.alphas
    lines = [
        f"(k, alpha) chosen by mean inner C ({len(params)} outer folds; k in "
        f"{list(settings.n_components)} x {len(grid)} alpha from {grid[0]:g} to "
        f"{grid[-1]:g}; ties go to the smaller k, then the smaller alpha):",
    ]
    lines += [
        f"  k {k:>3}: {int((ks == k).sum()):>3} folds" for k in settings.n_components
    ]
    counts = alphas.value_counts().sort_index()
    lines += [f"  alpha {a:>7g}: {int(n):>3} folds" for a, n in counts.items()]
    lines += [
        "  folds at an end of the alpha grid    : "
        f"{int(alphas.isin([grid[0], grid[-1]]).sum())}",
        "  folds at the largest k               : "
        f"{int((ks == max(settings.n_components)).sum())}",
        "  inner grid cells not scored (NaN)    : "
        f"{sum(int(p['n_inner_failed']) for p in params)}",
    ]
    chosen = [c for c in (_inner_c_at(p) for p in params) if c is not None]
    if chosen:
        lines.append(
            "  mean inner C of the chosen point     : mean over folds "
            f"{np.mean(chosen):.4f} (min {min(chosen):.4f}, max {max(chosen):.4f})"
        )
    spans: list[float] = []
    best_by_k: dict[int, list[float]] = {k: [] for k in settings.n_components}
    for p in params:
        values = [c for g in p["inner_c"].values() for c in g if c is not None]
        if values:
            spans.append(max(values) - min(values))
        for k in settings.n_components:
            finite = [c for c in p["inner_c"][str(k)] if c is not None]
            if finite:
                best_by_k[k].append(max(finite))
    if spans:
        lines.append(
            "  spread of the mean inner C over the grid (max - min), per fold: "
            f"median {np.median(spans):.4f}, max {np.max(spans):.4f}"
        )
    lines.append("  best mean inner C of each k (over its alpha), mean over folds:")
    lines += [
        f"    k {k:>3}: {np.mean(v):.4f}" if v else f"    k {k:>3}: not scored"
        for k, v in best_by_k.items()
    ]
    return lines


def pca_cox_warning_lines(table: pd.DataFrame, fits: pd.DataFrame) -> list[str]:
    """Every warning of every fit, by kind (never filtered out)."""
    params = _params(table)
    inner = {k: sum(int(p["warnings"][k]) for p in params) for k in WARNING_KINDS}
    final = {k: int(fits[f"warn_{k}"].sum()) for k in WARNING_KINDS}
    messages = sorted({m for p in params for m in p["warnings"]["other_messages"]})
    n_cells = sum(
        len(g) for g in json.loads(table["params"].iloc[0])["inner_c"].values()
    )
    lines = [
        "Warnings raised by the Cox ridge fits, recorded (not filtered) in every fit:",
        f"  inner fits ({n_cells} per inner fold, 3 inner folds per outer fold): "
        + ", ".join(f"{k} {v}" for k, v in inner.items()),
        f"  final fits on the outer train ({len(fits)}): "
        + ", ".join(f"{k} {v}" for k, v in final.items()),
        "  (the inner-prediction fits repeat one inner fit of the grid on the same",
        "  data, so their warnings are among those counted above)",
    ]
    if messages:
        lines += ["  texts of the 'other' warnings:", *(f"    {m}" for m in messages)]
    if not any(inner.values()) and not any(final.values()):
        lines.append("  none: no ConvergenceWarning and nothing else.")
    return lines


def pca_cox_pc1_check(fits: pd.DataFrame, dominant_axis: Path) -> list[str]:
    """Variance share of PC1 per outer fold against the dominant-axis table."""
    if not dominant_axis.exists():
        return [f"Dominant-axis table not found ({dominant_axis.name}): check skipped."]
    reference = pd.read_csv(dominant_axis)
    reference = (
        reference.groupby(["rep", "outer_fold"], as_index=False)["var_pc1"]
        .first()
        .rename(columns={"var_pc1": "var_pc1_ref"})
    )
    merged = fits.merge(reference, on=["rep", "outer_fold"], how="inner")
    if merged.empty:
        return ["No fold in common with the dominant-axis table: check skipped."]
    gap = float((merged["var_pc1"] - merged["var_pc1_ref"]).abs().max())
    verdict = "MATCH" if gap <= _PC1_TOL else "DIFF"
    return [
        f"Variance share of PC1 against {dominant_axis.name} (dominant axis, same fold "
        f"matrices), {len(merged)} outer folds: max |difference| {gap:.2e} {verdict}; "
        f"PC1 explains {merged['var_pc1'].min():.4f}-{merged['var_pc1'].max():.4f} "
        "of the train variance.",
    ]


#: Leading components whose univariate association with conversion is logged.
_ASSOCIATION_COMPONENTS: int = 5


def pca_cox_share_lines(coef: pd.DataFrame, settings: PcaCoxSettings) -> list[str]:
    """Share of the train variance of the linear predictor by block of
    components, the blocks being the steps of the k grid (1-8, 9-16, ...)."""
    edges = [0, *settings.n_components]
    labels = [f"{lo + 1}-{hi}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    blocks = pd.cut(coef["component"], edges, labels=labels)
    shares = (
        coef.groupby([coef["rep"], coef["outer_fold"], blocks], observed=False)[
            "lp_share"
        ]
        .sum()
        .unstack()
    )
    lines = [
        "  share carried by each block of components (median over folds, min-max;",
        "  a block beyond the chosen k counts 0):",
    ]
    for label in labels:
        values = shares[label]
        lines.append(
            f"    components {label:<6}: {float(values.median()):.3f} "
            f"({float(values.min()):.3f}-{float(values.max()):.3f})"
        )
    return lines


def _sign_free_c(y: np.ndarray, score: np.ndarray) -> float:
    """Harrell's C of a score taken in its more favourable direction."""
    c = concordance(y, score)
    return max(c, 1.0 - c)


def pca_cox_component_association(
    data: CohortData,
    splits: dict[int, list[dict[str, Any]]],
    reps: list[int],
    cache_root: Path | None,
) -> list[str]:
    """Univariate association of the leading components with conversion.

    Exploratory and descriptive: on each outer train fold, Harrell's C of the
    score of PC1 to PC5 alone (the PCA of that train fold, as the arm fits
    it), and of log total tau when the covariates have it, taken in the more
    favourable direction, plus |r| between PC1 and log tau. Train patients
    only; the test folds are not read. Aggregates only.
    """
    assert data.proteome is not None
    n_pc = _ASSOCIATION_COMPONENTS
    tau = (
        np.log(pd.to_numeric(data.clinical["ttau"], errors="coerce"))
        if "ttau" in data.clinical.columns
        else None
    )
    rows: list[dict[str, float]] = []
    for rep in reps:
        for fold in splits[rep]:
            train = tuple(int(r) for r in fold["train_rids"])
            test = tuple(int(r) for r in fold["test_rids"])
            spec = FoldSpec(rep, int(fold["outer_fold"]), None, train, test)
            matrices = fold_matrices(data.proteome, spec, cache_root=cache_root)
            pca = fit_pca(matrices.X_train, n_pc)
            scores = pca.scores(matrices.X_train)
            labels = data.labels.loc[list(train)]
            y = make_structured_target(
                labels["event"].to_numpy(), labels["time"].to_numpy()
            )
            row = {f"PC{j + 1}": _sign_free_c(y, scores[:, j]) for j in range(n_pc)}
            if tau is not None:
                values = tau.loc[list(train)].to_numpy(dtype=np.float64)
                ok = np.isfinite(values)
                row["log tau"] = _sign_free_c(y[ok], values[ok])
                row["|r| PC1-log tau"] = abs(
                    float(np.corrcoef(scores[ok, 0], values[ok])[0, 1])
                )
            rows.append(row)
    table = pd.DataFrame(rows)
    lines = [
        "Univariate association with conversion on each outer train fold",
        f"(exploratory; {len(table)} folds; Harrell C of each score alone, in its",
        "more favourable direction; train patients only):",
    ]
    for column in table.columns:
        values = table[column]
        lines.append(
            f"  {column:<16}: median {float(values.median()):.3f} "
            f"(min {float(values.min()):.3f}, max {float(values.max()):.3f})"
        )
    if tau is None:
        lines.append("  log tau         : not in the covariates")
    return lines


def run_pca_cox_arm(cfg: DictConfig, *, base_yaml: Path | None = None) -> RunSummary:
    """Run PCA + Cox ridge over the repeated nested CV.

    Args:
        cfg: The composed config (``configs/train_baselines.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only; default the
            project's ``configs/base.yaml``).

    Returns:
        The runner's summary (aggregates only).

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
    """
    block = cfg.baseline
    reps = [int(r) for r in block.reps]
    mode = _store_mode(block)
    settings = PcaCoxSettings.from_config(block.pca_cox, block.ridge_alphas)
    arm = PcaCoxArm(settings)
    data = load_cohort_data(cfg, with_proteomics=True, base_yaml=base_yaml)
    assert data.proteome is not None
    splits = load_repeated_splits(cfg)
    store = store_from_config(cfg)
    options = runner_options_from_config(cfg)
    summary = run_nested_cv(
        arm,
        splits,
        reps,
        data=data,
        store=store,
        options=options,
        n_jobs=int(cfg.nested_cv.n_jobs),
        mode=mode,
    )

    name = arm.name
    table = read_fold_table(store, name)
    fits = pd.read_parquet(store.artifact_path(name, "fit"))
    coef = pd.read_parquet(store.artifact_path(name, "coef"))
    predictions = read_predictions(store, name)
    pooled = pooled_vs_within(
        predictions[predictions["seed"] == SEED_AVERAGE], data.labels
    )
    fold_summary = summarize_fold_table(table)
    surv_columns = [c for c in predictions.columns if c.startswith("surv_")]
    pc1 = coef[coef["component"] == 1]
    top_share = (
        coef.sort_values("lp_share", ascending=False)
        .groupby(["rep", "outer_fold"])["component"]
        .first()
    )
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    lines = [
        "PCA + Cox ridge on the proteome (arm 'pca_cox') over the "
        "repeated nested CV",
        "=" * 72,
        f"Run (UTC)        : {stamp}",
        f"Git SHA (HEAD)   : {_resolve_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Gate G0          : {data.gate.reason if data.gate else 'not read'}",
        f"Repetitions run  : {reps} (store mode {mode!r}); in the store: "
        f"{sorted(int(r) for r in table['rep'].unique())}",
        f"Cohort           : {data.n} patients, "
        f"{int(data.labels['event'].sum())} events; proteome "
        f"{data.proteome.X_log2.shape[1]} aptamers",
        f"Data fingerprint : {data.fingerprint}",
        f"Metric settings  : Uno's C truncated at {options.eval.uno_tau_days:g} days;"
        f" AUC at {options.eval.auc_days['auc_24']:g} and "
        f"{options.eval.auc_days['auc_36']:g} days; IPCW from each train fold",
        "",
        "Model",
        "-----",
        "Principal components of the proteome of the fold pipeline (ComBat,",
        "train-median imputation, train z-score; inner folds refit the whole chain",
        "on inner train), fitted on the train fold only by scikit-learn's PCA",
        f"(svd_solver='full', float64; scikit-learn {arm.config['sklearn_version']}).",
        "The scores of the first k components are standardized with the train",
        "mean and sd and enter a Cox ridge (Breslow ties; scikit-survival's",
        "CoxPHSurvivalAnalysis optimum, found by the project's exact Newton solver",
        f"{arm.config['cox_solver']!r}). In each outer fold every",
        "inner fold fits its own PCA on inner train and scores every (k, alpha) on its",
        "validation fold; (k, alpha) is chosen by the mean inner C; PCA and Cox are",
        "refitted on the outer train fold. Breslow baseline of the train fold for",
        f"the stored survival ({len(surv_columns)} horizons), computed with reverse",
        "cumulative sums (tfm.models.baselines.breslow_baseline). No clinical",
        "covariate. Everything is refitted in every repetition.",
        f"Settings: {json.dumps(settings.as_config())}",
        "",
        "Per fold (k, alpha, share of the train variance of the first k components",
        "and of PC1, share of the train variance of the linear predictor carried by",
        "PC1, sd of the train linear predictor, mean inner C of the chosen point,",
        "Harrell and Uno C on the test fold, warnings of the inner / final fits):",
        "",
        *pca_cox_fold_lines(table, fits),
        "",
        *pca_cox_selection_lines(table, settings),
        "",
        "Weight of PC1 (the dominant axis) in the fitted models:",
        "  share of the linear predictor's train variance carried by PC1: median "
        f"{float(pc1['lp_share'].median()):.3f} "
        f"(min {float(pc1['lp_share'].min()):.3f}, "
        f"max {float(pc1['lp_share'].max()):.3f})",
        "  PC1 is the component with the largest share in "
        f"{int((top_share == 1).sum())} of {len(top_share)} folds; |coefficient| of "
        f"PC1 per train sd: median {float(pc1['coef'].abs().median()):.3f}",
        *pca_cox_share_lines(coef, settings),
        "",
        *pca_cox_component_association(
            data,
            splits,
            sorted(int(r) for r in table["rep"].unique()),
            options.fold_cache_root,
        ),
        "",
        *pca_cox_pc1_check(fits, Path(str(block.outputs.dominant_axis_table))),
        "",
        *pca_cox_warning_lines(table, fits),
        "",
        "Per repetition and over every fold (Uno's C and AUC: mean over folds;",
        "NaN = fold metrics that could not be estimated):",
        "",
        *_summary_lines(fold_summary),
        "",
        "Outer test folds: "
        f"{int(table['n_test'].min())}-{int(table['n_test'].max())} patients, "
        f"{int(table['n_events'].min())}-{int(table['n_events'].max())} events; "
        f"train {int(table['n_train'].min())}-{int(table['n_train'].max())}.",
        "",
        "Rank-pooled C next to C_w (exploratory; columns explained in",
        "baseline_clinical_cw.txt):",
        "",
        *_pooled_lines(pooled),
        "",
        "Runner",
        "------",
        format_run_summary(summary).rstrip("\n"),
    ]
    log_path = Path(str(block.outputs.arm_log).format(arm=name))
    _write_text(log_path, "\n".join(lines) + "\n")
    logger.info("Wrote the arm log to %s", log_path)
    return summary


# -----------------------------------------------------------------------------
# PC1 per pathway + Cox ridge (arm ``pc1_cox``).
# -----------------------------------------------------------------------------

#: Columns of ``pc1_cox_h1.csv`` (the H1 quantities of ``pc1_cox``).
PC1_H1_COLUMNS: tuple[str, ...] = (
    "arm",
    "expert_mask",
    "n_folds",
    "n_contrast_masks",
    "n_train_mean",
    "n_test_mean",
    "d_bar",
    "se",
    "df",
    "ci90_low",
    "ci90_high",
    "ci95_low",
    "ci95_high",
    "p_two_sided",
    "randomization_rep",
    "n_randomization_masks",
    "cw_expert",
    "cw_controls_mean",
    "cw_controls_q025",
    "cw_controls_q975",
    "n_controls_ge_expert",
    "p_randomization",
)


def permuted_mask_ids(n: int) -> list[str]:
    """``perm_s0001`` … ``perm_s{n:04d}`` (mask-file names, seeds 1…n)."""
    return [f"perm_s{k:04d}" for k in range(1, int(n) + 1)]


def pc1_cox_mask_ids(
    expert: str, n_rep1: int, n_other: int, reps: list[int]
) -> dict[int, list[str]]:
    """The masks of each repetition: the expert mask and the first permuted
    masks (``n_rep1`` in repetition 1, ``n_other`` in the others)."""
    return {
        rep: [expert, *permuted_mask_ids(n_rep1 if rep == 1 else n_other)]
        for rep in reps
    }


def pc1_cox_h1(
    table: pd.DataFrame,
    expert: str,
    n_contrast: int,
    randomization_rep: int = 1,
) -> dict[str, Any]:
    """The H1 quantities of ``pc1_cox``, computed and stored here.

    * d̄: over every (repetition, outer fold) of the table, d_j = C_j(expert)
      − the mean over ``perm_s0001`` … ``perm_s{n_contrast}`` of C_j (the
      mean of the controls' C-indices, never of their predictions), with the
      corrected resampled t (its se, df, CIs and two-sided p).
    * The randomization p of ``randomization_rep``: C_w of the expert mask
      over that repetition's folds against the C_w of every permuted mask of
      that repetition (:func:`tfm.evaluation.statistical.randomization_p`).

    The contrast analysis interprets them (TOST, the H1 classification,
    Holm); nothing is decided here.

    Raises:
        ValueError: If a fold lacks the expert mask or a contrast mask.
    """
    contrast = permuted_mask_ids(n_contrast)
    keys = ["rep", "outer_fold"]
    expert_rows = table[table["mask_id"] == expert].set_index(keys)
    controls = table[table["mask_id"].isin(contrast)]
    counts = controls.groupby(keys)["mask_id"].nunique()
    if expert_rows.empty or not counts.index.equals(expert_rows.index.sort_values()):
        raise ValueError("Every fold needs the expert mask and the contrast masks.")
    if int(counts.min()) != len(contrast):
        raise ValueError(f"Some fold lacks one of the {len(contrast)} contrast masks.")
    mean_controls = controls.groupby(keys)["c_harrell"].mean()
    folds = expert_rows.sort_index()
    d = folds["c_harrell"] - mean_controls.loc[folds.index]
    ct = corrected_resampled_t(
        d.to_numpy(dtype=np.float64),
        float(folds["n_train"].mean()),
        float(folds["n_test"].mean()),
    )
    rep_table = table[table["rep"] == randomization_rep]
    sums = rep_table.groupby("mask_id")[["n_concordant", "n_comparable"]].sum()
    cw = sums["n_concordant"] / sums["n_comparable"]
    cw_controls = cw.drop(index=expert).to_numpy(dtype=np.float64)
    cw_expert = float(cw.loc[expert])
    return {
        "arm": "pc1_cox",
        "expert_mask": expert,
        "n_folds": int(len(d)),
        "n_contrast_masks": len(contrast),
        "n_train_mean": float(folds["n_train"].mean()),
        "n_test_mean": float(folds["n_test"].mean()),
        "d_bar": float(ct.estimate),
        "se": float(ct.se),
        "df": int(ct.df),
        "ci90_low": float(ct.ci90[0]),
        "ci90_high": float(ct.ci90[1]),
        "ci95_low": float(ct.ci95[0]),
        "ci95_high": float(ct.ci95[1]),
        "p_two_sided": float(ct.p_two_sided),
        "randomization_rep": int(randomization_rep),
        "n_randomization_masks": int(cw_controls.size),
        "cw_expert": cw_expert,
        "cw_controls_mean": float(cw_controls.mean()),
        "cw_controls_q025": float(np.quantile(cw_controls, 0.025)),
        "cw_controls_q975": float(np.quantile(cw_controls, 0.975)),
        "n_controls_ge_expert": int(np.sum(cw_controls >= cw_expert)),
        "p_randomization": float(randomization_p(cw_expert, cw_controls)),
    }


def pc1_cox_lines(
    table: pd.DataFrame, fits: pd.DataFrame, expert: str, alphas: list[float]
) -> list[str]:
    """Choice, Newton iterations, warnings and node coherence (aggregates)."""
    params = _params(table)
    chosen = pd.Series([p["alpha"] for p in params], dtype=float)
    is_expert = (table["mask_id"] == expert).to_numpy()
    counts = chosen.value_counts().reindex(alphas, fill_value=0)
    expert_counts = chosen[is_expert].value_counts().reindex(alphas, fill_value=0)
    inner = {k: sum(int(p["warnings"][k]) for p in params) for k in WARNING_KINDS}
    final = {k: int(fits[f"warn_{k}"].sum()) for k in WARNING_KINDS}
    failed = sum(int(p["n_inner_failed"]) for p in params)
    newton_inner = max(int(p["newton_iter_max"]) for p in params)
    fit_expert = fits[fits["mask_id"] == expert]
    fit_controls = fits[fits["mask_id"] != expert]
    lines = [
        "Alpha chosen by mean inner C (ties: the smaller alpha), over every mask "
        f"and fold ({len(table)} mask-folds):",
        "  " + ", ".join(f"{a:g}: {int(n)}" for a, n in counts.items()),
        f"  expert mask only ({int(is_expert.sum())} folds): "
        + ", ".join(f"{a:g}: {int(n)}" for a, n in expert_counts.items() if n),
        f"  at an end of the grid: {int(counts.iloc[0] + counts.iloc[-1])} mask-folds",
        "",
        "Newton solver of the Cox head:",
        f"  largest number of iterations in an inner fit: {newton_inner}; in a final "
        f"fit: {int(fits['newton_iter'].max())} "
        f"(median {fits['newton_iter'].median():g})",
        f"  NaN cells of the inner alpha grids: {failed}",
        "Warnings recorded (not filtered): inner fits "
        + ", ".join(f"{k} {v}" for k, v in inner.items())
        + "; final fits "
        + ", ".join(f"{k} {v}" for k, v in final.items()),
        "",
        "Node coherence (share of each node's train variance on its PC1; median",
        "over the nodes of a fit, then quartiles over the fits; outcome-free):",
        f"  expert mask: {fit_expert['coherence_median'].quantile(0.25):.3f} / "
        f"{fit_expert['coherence_median'].median():.3f} / "
        f"{fit_expert['coherence_median'].quantile(0.75):.3f}",
    ]
    if not fit_controls.empty:
        lines.append(
            f"  permuted masks: {fit_controls['coherence_median'].quantile(0.25):.3f}"
            f" / {fit_controls['coherence_median'].median():.3f} / "
            f"{fit_controls['coherence_median'].quantile(0.75):.3f}"
        )
    share = fit_expert["lp_var_nodes"] / (
        fit_expert["lp_var_nodes"] + fit_expert["lp_var_dense"]
    )
    lines += [
        "  expert mask, train variance of the node part of the linear predictor",
        "  over node + dense parts: median "
        f"{share.median():.3f} (min {share.min():.3f}, max {share.max():.3f})",
    ]
    return lines


def pc1_cox_h1_lines(h1: Mapping[str, Any]) -> list[str]:
    """The H1 quantities, written for the contrast analysis (no decision)."""
    return [
        "H1 quantities (computed and stored; the contrast analysis interprets them):",
        f"  d-bar = C_j(expert) - mean C_j of the first {h1['n_contrast_masks']} "
        f"permuted masks over {h1['n_folds']} folds: {h1['d_bar']:+.4f}; corrected t "
        f"se {h1['se']:.4f}, df {h1['df']}; 90% CI [{h1['ci90_low']:+.4f}, "
        f"{h1['ci90_high']:+.4f}], 95% CI [{h1['ci95_low']:+.4f}, "
        f"{h1['ci95_high']:+.4f}]; p (two-sided) {h1['p_two_sided']:.4f}",
        f"  randomization, repetition {h1['randomization_rep']}: C_w expert "
        f"{h1['cw_expert']:.4f}; {h1['n_randomization_masks']} permuted masks mean "
        f"{h1['cw_controls_mean']:.4f} (2.5-97.5%: {h1['cw_controls_q025']:.4f}-"
        f"{h1['cw_controls_q975']:.4f}); {h1['n_controls_ge_expert']} at or above "
        f"the expert; p = {h1['p_randomization']:.4f}",
    ]


def run_pc1_cox_arm(cfg: DictConfig, *, base_yaml: Path | None = None) -> RunSummary:
    """Run PC1 per pathway + Cox ridge over the repeated nested CV.

    With ``baseline.variant`` set, the variant's overrides are
    merged into the config first, the fold pipeline removes the train-fold
    PC1 if the variant says so, and the store, the log and the H1 table are
    named after the variant's store (``pc1_cox__<variant>``), so the main
    analysis's files are never touched.

    Args:
        cfg: The composed config (``configs/train_baselines.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only; default the
            project's ``configs/base.yaml``).

    Returns:
        The runner's summary (aggregates only).

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
    """
    variant = read_variant(cfg.baseline, "pc1_cox")
    cfg = apply_variant(cfg, variant)
    block = cfg.baseline
    pc1 = block.pc1_cox
    reps = [int(r) for r in block.reps]
    mode = _store_mode(block)
    settings = Pc1CoxSettings.from_config(pc1, block.ridge_alphas)
    expert = str(pc1.expert)
    n_rep1 = int(pc1.n_permutations_rep1)
    n_other = int(pc1.n_permutations)
    # Gate G0 first (load_cohort_data refuses before reading the proteome),
    # then the masks.
    data = load_cohort_data(cfg, with_proteomics=True, base_yaml=base_yaml)
    assert data.proteome is not None
    arm = PathwayPC1CoxArm(Path(str(pc1.masks_dir)), settings, expert=expert)
    splits = load_repeated_splits(cfg)
    store = store_from_config(cfg)
    remove_pc1 = variant is not None and variant.remove_pc1
    options = runner_options_from_config(cfg, remove_pc1=remove_pc1)
    mask_ids = pc1_cox_mask_ids(expert, n_rep1, n_other, reps)
    name = store_name(arm.name, variant)
    summary = run_nested_cv(
        arm,
        splits,
        reps,
        data=data,
        store=store,
        options=options,
        mask_ids=mask_ids,
        n_jobs=int(cfg.nested_cv.n_jobs),
        store_name=name,
        mode=mode,
        resume=bool(pc1.get("resume", False)),
    )

    table = read_fold_table(store, name)
    fits = pd.read_parquet(store.artifact_path(name, "fit"))
    expert_table = table[table["mask_id"] == expert]
    predictions = read_predictions(store, name)
    expert_predictions = predictions[
        (predictions["mask_id"] == expert) & (predictions["seed"] == SEED_AVERAGE)
    ]
    pooled = pooled_vs_within(expert_predictions, data.labels)
    fold_summary = summarize_fold_table(expert_table)
    contrast_ok = n_other <= n_rep1 and all(
        len(mask_ids[r]) - 1 >= min(n_other, n_rep1) for r in reps
    )
    h1 = (
        pc1_cox_h1(table, expert, min(n_other, n_rep1), randomization_rep=1)
        if contrast_ok and 1 in reps
        else None
    )
    h1_path = Path(str(block.outputs.pc1_cox_h1_table))
    if variant is not None:
        h1_path = h1_path.with_name(f"{name}_h1.csv")
    if h1 is not None:
        ensure_dir(h1_path.parent)
        frame = pd.DataFrame([h1], columns=list(PC1_H1_COLUMNS))
        _write_text(h1_path, frame.to_csv(index=False, lineterminator="\n"))
    surv_columns = [c for c in predictions.columns if c.startswith("surv_")]
    runner_lines = [
        line
        for line in format_run_summary(summary).rstrip("\n").split("\n")
        if not line.startswith("    mask ") or f"mask {expert} " in line
    ]
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    title = (
        "PC1 per pathway + Cox ridge (arm 'pc1_cox') over the repeated " "nested CV"
        if variant is None
        else f"PC1 per pathway + Cox ridge (arm 'pc1_cox'), variant "
        f"{variant.name!r} (store {name!r})"
    )
    lines = [
        title,
        "=" * 72,
        f"Run (UTC)        : {stamp}",
        f"Git SHA (HEAD)   : {_resolve_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Gate G0          : {data.gate.reason if data.gate else 'not read'}",
        *variant_lines(variant, arm.name),
        f"Repetitions run  : {reps} (store mode {mode!r}); in the store: "
        f"{sorted(int(r) for r in table['rep'].unique())}",
        f"Cohort           : {data.n} patients, "
        f"{int(data.labels['event'].sum())} events; proteome "
        f"{data.proteome.X_log2.shape[1]} aptamers",
        f"Data fingerprint : {data.fingerprint}",
        f"Masks            : {expert} + perm_s0001..perm_s{n_rep1:04d} in repetition "
        f"1, + perm_s0001..perm_s{n_other:04d} in the others (sha256-checked against "
        f"manifest.csv {arm.config['masks_manifest_sha256'][:12]}...)",
        f"Metric settings  : Uno's C truncated at {options.eval.uno_tau_days:g} days;"
        f" AUC at {options.eval.auc_days['auc_24']:g} and "
        f"{options.eval.auc_days['auc_36']:g} days; IPCW from each train fold",
        "",
        "Model",
        "-----",
        "On each train fold of the fold pipeline (ComBat, train-median imputation,",
        "train z-score"
        + (
            ", then the train-fold PC1 removed and not re-standardized"
            if remove_pc1
            else ""
        )
        + "; inner folds refit the whole chain on inner train): the first",
        "right singular vector of every node's train block (loadings summing",
        "positive) and the first "
        f"{settings.n_dense} principal components of the dense block",
        f"({arm.dense_rows.size} proteins without a pathway; scikit-learn "
        f"{arm.config['sklearn_version']}); the node and dense scores, standardized",
        "on train, enter a Cox ridge (Breslow ties) solved by the project's exact",
        f"Newton solver ({arm.config['cox_solver']!r}); alpha chosen per mask by",
        "the mean inner C over the ridge grid; refit on the outer train fold.",
        f"Breslow survival at {len(surv_columns)} horizons. No clinical covariate.",
        f"Settings: {json.dumps(settings.as_config())}",
        "",
        "Expert mask, per fold (alpha, mean inner C at that alpha, Harrell and Uno C",
        "on the test fold):",
        "",
        f"{'rep':>4}{'fold':>5}{'alpha':>9}{'inner C':>9}{'test C':>9}{'Uno C':>8}",
    ]
    for row in expert_table.sort_values(["rep", "outer_fold"]).itertuples(index=False):
        params = json.loads(str(row.params))
        inner_c = params["inner_c"][int(params["alpha_index"])]
        lines.append(
            f"{int(row.rep):>4}{int(row.outer_fold):>5}{float(params['alpha']):>9g}"
            f"{(float(inner_c) if inner_c is not None else float('nan')):>9.4f}"
            f"{float(row.c_harrell):>9.4f}{float(row.uno_c):>8.4f}"
        )
    lines += [
        "",
        *pc1_cox_lines(table, fits, expert, [float(a) for a in settings.alphas]),
        "",
        "Expert mask, per repetition and over every fold (Uno's C and AUC: mean",
        "over folds; NaN = fold metrics that could not be estimated):",
        "",
        *_summary_lines(fold_summary),
        "",
        "Expert mask, rank-pooled C next to C_w (exploratory):",
        "",
        *_pooled_lines(pooled),
        "",
        *(
            pc1_cox_h1_lines(h1) + [f"  stored in {h1_path.name}"]
            if h1 is not None
            else ["H1 quantities: not computed (repetition 1 or masks missing)."]
        ),
        "",
        "Runner (C_w lines of the expert mask only; every mask is in the fold",
        "table)",
        "------",
        *runner_lines,
    ]
    log_path = Path(str(block.outputs.arm_log).format(arm=name))
    _write_text(log_path, "\n".join(lines) + "\n")
    logger.info("Wrote the arm log to %s", log_path)
    return summary


@hydra.main(version_base=None, config_path="../configs", config_name="train_baselines")
def main(cfg: DictConfig) -> None:
    """Run the requested baseline arm."""
    seed = int(cfg.seed)
    set_all_seeds(seed)
    model = str(cfg.baseline.model)
    logger.info("Training baseline model=%r (seed=%d)", model, seed)
    variant = cfg.baseline.get("variant")
    if variant is not None and model not in VARIANT_MODELS:
        # A model without variant support would silently run the main analysis
        # and overwrite its store.
        raise ValueError(
            f"baseline.variant={variant!r} is defined only for "
            f"{sorted(VARIANT_MODELS)}, not for baseline.model={model!r}."
        )

    if model == "clinical":
        _run_clinical(cfg, seed)
    elif model in CLINICAL_ARMS:
        run_clinical_arm(cfg, model)
    elif model == "coxnet":
        run_coxnet_arm(cfg)
    elif model == "pca_cox":
        run_pca_cox_arm(cfg)
    elif model == "pc1_cox":
        run_pc1_cox_arm(cfg)
    else:
        raise NotImplementedError(
            f"baseline.model={model!r} is not implemented yet. Available: "
            f"'clinical', {sorted(CLINICAL_ARMS)}, 'coxnet', 'pca_cox' and "
            "'pc1_cox'."
        )


if __name__ == "__main__":
    main()
