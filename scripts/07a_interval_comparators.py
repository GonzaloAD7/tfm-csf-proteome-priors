"""Comparators of TabPFN on the interval table.

Reads ``configs/interval_comparators.yaml`` (base + ADNI data) and runs one
arm (``interval.model``) through the shared runner
(:func:`tfm.training.nested_cv.run_nested_cv`) over the repeated nested CV:

* ``logit_interval`` (the H3 comparator,
  :class:`tfm.models.interval_arms.LogitIntervalArm`): L2 logistic regression
  with one unpenalized intercept per boundary on the 7,005 proteins of the
  fold pipeline or on the k ∈ {250, 500, 1,000, 2,000} preselected by a
  univariate Cox on the train fold; (option, C) by the mean inner C;
* ``hgb_interval`` (secondary, :class:`tfm.models.interval_arms.HgbIntervalArm`):
  ``HistGradientBoostingClassifier`` on the pooled table with t_k monotone,
  20 Optuna trials per outer fold.

Both use the proteome, so they need Gate G0 (ADR-0017, ADR-0028: the runner
and :func:`load_cohort_data` refuse otherwise). Outputs:

* the arm's prediction store (``data/processed/predictions/<arm>.parquet``,
  ``…/inner/<arm>.parquet``, the artifacts ``<arm>__fit`` (choice, boundaries
  and fitted state per fold), ``<arm>__preselection`` (univariate Cox β, SE,
  |z| rank of every protein per fold, reused by the TabPFN arm and later
  analyses) and, for
  the logistic arm, ``<arm>__coef``), and ``reports/tables/folds/<arm>.csv``;
  survival is stored at each fold's boundaries and at 730 and 1,095 days;
* ``reports/logs/interval_<arm>.txt``: per-fold choice and scores, how the
  choice spread over the grid, the boundaries, the monotone clip, the
  convergence of every fit, the proteins most often preselected, and C_w per
  repetition and over the 25 folds.

Logs and tables hold counts and aggregates only.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.fold_summary import pooled_vs_within, summarize_fold_table
from tfm.models.baselines import WARNING_KINDS
from tfm.models.interval_arms import (
    HgbIntervalArm,
    HgbIntervalSettings,
    LogitIntervalArm,
    LogitIntervalSettings,
)
from tfm.models.tabpfn_survival import boundary_horizons
from tfm.training.nested_cv import (
    SEED_AVERAGE,
    RunSummary,
    format_run_summary,
    load_cohort_data,
    read_fold_table,
    read_predictions,
    run_nested_cv,
    runner_options_from_config,
    store_from_config,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

INTERVAL_ARMS: tuple[str, ...] = ("logit_interval", "hgb_interval")
#: Proteins listed in the log's preselection summary.
_TOP_PROTEINS: int = 15


# -----------------------------------------------------------------------------
# Small helpers.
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


def _store_mode(block: DictConfig) -> Literal["merge", "replace"]:
    """``interval.store_mode``, checked."""
    if str(block.store_mode) not in ("merge", "replace"):
        raise ValueError(
            f"interval.store_mode must be merge or replace, got {block.store_mode!r}."
        )
    return "replace" if str(block.store_mode) == "replace" else "merge"


def _gene_symbols(cfg: DictConfig) -> dict[str, str]:
    """SeqId → gene symbol from the aptamer metadata (empty if absent)."""
    path_value = cfg.data.outputs.get("aptamer_meta_parquet")
    if path_value is None or not Path(str(path_value)).exists():
        return {}
    meta = pd.read_parquet(Path(str(path_value)))
    if "EntrezGeneSymbol" not in meta.columns:
        return {}
    return {str(k): str(v) for k, v in meta["EntrezGeneSymbol"].items()}


def _fmt(value: Any, spec: str = ".4f") -> str:
    if value is None:
        return "nan"
    number = float(value)
    return "nan" if np.isnan(number) else format(number, spec)


def make_interval_arm(cfg: DictConfig) -> LogitIntervalArm | HgbIntervalArm:
    """The arm named by ``interval.model``, with the config's settings."""
    block = cfg.interval
    name = str(block.model)
    if name == "logit_interval":
        return LogitIntervalArm(
            LogitIntervalSettings.from_config(block.logit, list(block.feature_options))
        )
    if name == "hgb_interval":
        return HgbIntervalArm(
            HgbIntervalSettings.from_config(
                block.hgb, list(block.feature_options), int(cfg.seed)
            )
        )
    raise ValueError(f"interval.model must be one of {INTERVAL_ARMS}, got {name!r}.")


# -----------------------------------------------------------------------------
# Log blocks (aggregates only).
# -----------------------------------------------------------------------------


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
    return lines


def _merged(table: pd.DataFrame, fits: pd.DataFrame) -> pd.DataFrame:
    return table.merge(
        fits, on=["rep", "outer_fold", "mask_id"], how="left", suffixes=("", "_fit")
    )


def logit_fold_lines(table: pd.DataFrame, fits: pd.DataFrame) -> list[str]:
    """Per-fold choice, fitted state and scores of ``logit_interval``."""
    header = (
        f"{'rep':>4}{'fold':>5}{'features':>9}{'C':>10}{'rows':>6}{'iter':>6}"
        f"{'lp_sd':>7}{'a1':>7}{'a4':>7}{'incr':>5}{'clip':>6}{'inner C':>9}"
        f"{'test C':>8}{'Uno C':>8}{'nc in/fit':>10}"
    )
    lines = [header, "-" * len(header)]
    for row in _merged(table, fits).itertuples(index=False):
        params = json.loads(str(row.params))
        inner_c = params["inner_c"][params["features"]][int(params["c_index"])]
        increasing = "yes" if row.intercepts_increasing else "no"
        not_converged = f"{int(params['not_converged'])}/{int(row.path_not_converged)}"
        lines.append(
            f"{int(row.rep):>4}{int(row.outer_fold):>5}{str(row.features):>9}"
            f"{float(row.C):>10.3g}{int(row.n_rows):>6}{int(row.n_iter):>6}"
            f"{float(row.train_lp_sd):>7.2f}{float(row.alpha1):>7.2f}"
            f"{float(row.alpha4):>7.2f}{increasing:>5}"
            f"{float(row.train_clip_fraction):>6.3f}{_fmt(inner_c):>9}"
            f"{float(row.c_harrell):>8.4f}{float(row.uno_c):>8.4f}"
            f"{not_converged:>10}"
        )
    return lines


def logit_selection_lines(
    table: pd.DataFrame, settings: LogitIntervalSettings
) -> list[str]:
    """How (feature option, C) was chosen across the folds."""
    params = [json.loads(p) for p in table["params"]]
    options = pd.Series([p["features"] for p in params])
    c_index = pd.Series([int(p["c_index"]) for p in params])
    n_c = len(settings.inverse_penalties)
    counts = ", ".join(
        f"{o}: {int((options == o).sum())}" for o in settings.feature_options
    )
    spans = []
    for p in params:
        values = [v for grid in p["inner_c"].values() for v in grid if v is not None]
        if values:
            spans.append(max(values) - min(values))
    lines = [
        "Choice of (feature option, C) over the folds (mean inner C of r^; ties go",
        "to the earlier option, then the smaller C):",
        f"  feature option chosen: {counts}",
        "  index of C in the grid (0 = 1e-4, "
        f"{n_c - 1} = {settings.inverse_penalties[-1]:g}): median "
        f"{float(c_index.median()):g}, range {int(c_index.min())}-{int(c_index.max())};"
        f" at the smallest C in {int((c_index == 0).sum())} folds, at the largest in "
        f"{int((c_index == n_c - 1).sum())}",
        f"  inner grid cells that could not be scored: "
        f"{sum(int(p['n_inner_failed']) for p in params)}",
    ]
    if spans:
        lines.append(
            "  spread of the mean inner C over the grid of a fold (max - min): median "
            f"{float(np.median(spans)):.4f}"
        )
    best_by_option: dict[str, list[float]] = {o: [] for o in settings.feature_options}
    for p in params:
        for option, grid in p["inner_c"].items():
            values = [v for v in grid if v is not None]
            if values:
                best_by_option[option].append(max(values))
    lines.append("  best mean inner C of each option (median over the folds):")
    for option in settings.feature_options:
        values = best_by_option.get(option, [])
        lines.append(
            f"    {option:>5}: "
            + ("nan" if not values else f"{float(np.median(values)):.4f}")
        )
    return lines


def hgb_fold_lines(table: pd.DataFrame, fits: pd.DataFrame) -> list[str]:
    """Per-fold choice, fitted state and scores of ``hgb_interval``."""
    header = (
        f"{'rep':>4}{'fold':>5}{'features':>9}{'lr':>8}{'leaves':>7}{'l2':>9}"
        f"{'trial':>6}{'rows':>6}{'clip':>6}{'inner C':>9}{'test C':>8}{'Uno C':>8}"
        f"{'failed':>7}{'warn':>5}"
    )
    lines = [header, "-" * len(header)]
    for row in _merged(table, fits).itertuples(index=False):
        params = json.loads(str(row.params))
        n_warn = sum(int(getattr(row, f"warn_{k}")) for k in WARNING_KINDS)
        n_warn += sum(int(params["warnings"][k]) for k in WARNING_KINDS)
        lines.append(
            f"{int(row.rep):>4}{int(row.outer_fold):>5}{str(row.features):>9}"
            f"{float(row.learning_rate):>8.3f}{int(row.max_leaf_nodes):>7}"
            f"{float(row.l2_regularization):>9.3g}{int(params['best_trial']):>6}"
            f"{int(row.n_rows):>6}{float(row.train_clip_fraction):>6.3f}"
            f"{_fmt(params['inner_c']):>9}{float(row.c_harrell):>8.4f}"
            f"{float(row.uno_c):>8.4f}{int(params['n_trials_failed']):>7}{n_warn:>5}"
        )
    return lines


def hgb_selection_lines(
    table: pd.DataFrame, settings: HgbIntervalSettings
) -> list[str]:
    """How the Optuna search behaved across the folds."""
    params = [json.loads(p) for p in table["params"]]
    options = pd.Series([p["features"] for p in params])
    tried = pd.Series([t["features"] for p in params for t in p["trials"]])
    counts = ", ".join(
        f"{o}: {int((options == o).sum())}" for o in settings.feature_options
    )
    tried_counts = ", ".join(
        f"{o}: {int((tried == o).sum())}" for o in settings.feature_options
    )
    best_trials = pd.Series([int(p["best_trial"]) for p in params])
    lines = [
        f"Optuna TPE, {settings.n_trials} trials per outer fold "
        f"({settings.n_startup_trials} random first):",
        f"  feature option chosen: {counts}",
        f"  feature option tried (all trials): {tried_counts}",
        f"  best trial number: median {float(best_trials.median()):g}, range "
        f"{int(best_trials.min())}-{int(best_trials.max())} (0-based)",
        f"  failed trials: {sum(int(p['n_trials_failed']) for p in params)}",
    ]
    lr = pd.Series([float(p["learning_rate"]) for p in params])
    l2 = pd.Series([float(p["l2_regularization"]) for p in params])
    leaves = pd.Series([int(p["max_leaf_nodes"]) for p in params])
    lines += [
        f"  learning rate chosen: median {float(lr.median()):.3g} "
        f"({float(lr.min()):.3g}-{float(lr.max()):.3g})",
        f"  L2 chosen: median {float(l2.median()):.3g} "
        f"({float(l2.min()):.3g}-{float(l2.max()):.3g})",
        "  leaves chosen: "
        + ", ".join(
            f"{v}: {int((leaves == v).sum())}" for v in settings.max_leaf_nodes
        ),
    ]
    return lines


def boundary_lines(fits: pd.DataFrame) -> list[str]:
    """The boundaries t_k of the outer train folds (days)."""
    columns = sorted(
        c for c in fits.columns if c.startswith("t") and c.endswith("_days")
    )
    lines = [
        "Boundaries t_k of the outer train folds (days; k/5 quantiles of the",
        "train event times):",
    ]
    for column in columns:
        values = fits[column].astype(float)
        lines.append(
            f"  {column[:-5]}: median {float(values.median()):.1f}, range "
            f"{float(values.min()):.1f}-{float(values.max()):.1f}"
        )
    rows = fits["n_rows"].astype(int)
    positive = fits["n_positive"].astype(int) / rows
    lines.append(
        f"  train table rows: {int(rows.min())}-{int(rows.max())}; positive labels "
        f"{float(positive.min()):.3f}-{float(positive.max()):.3f}"
    )
    return lines


def preselection_lines(
    preselection: pd.DataFrame, n_folds: int, symbols: dict[str, str]
) -> list[str]:
    """How stable the univariate Cox ranking was over the outer train folds."""
    if preselection.empty:
        return ["No preselection was stored."]
    n_proteins = int(preselection.groupby(["rep", "outer_fold"]).size().min())
    n_not_converged = int((~preselection["converged"].astype(bool)).sum())
    lines = [
        "Univariate Cox preselection on the outer train folds (Wald z, Breslow",
        "ties; the k of each option are the k largest |z|):",
        f"  proteins per fold: {n_proteins}",
        f"  Newton fits that did not converge: {n_not_converged}",
    ]
    for k in (250, 500, 1000, 2000):
        in_top = preselection[preselection["rank"] <= k]
        per_protein = in_top.groupby("protein").size()
        lines.append(
            f"  top {k:>4}: {int(per_protein.size)} distinct proteins, "
            f"{int((per_protein == n_folds).sum())} in all {n_folds} folds"
        )
    top = (
        preselection.groupby("protein")["rank"]
        .median()
        .sort_values()
        .head(_TOP_PROTEINS)
    )
    sign = preselection.groupby("protein")["z"].median()
    lines.append(
        f"  the {_TOP_PROTEINS} proteins with the best median rank (median |z| rank,"
        " sign of the median z):"
    )
    for protein, rank in top.items():
        lines.append(
            f"    {protein:<12}{symbols.get(str(protein), ''):<12}"
            f"rank {float(rank):>6.1f}  {'+' if float(sign[protein]) > 0 else '-'}"
        )
    return lines


# -----------------------------------------------------------------------------
# Entry point of one arm.
# -----------------------------------------------------------------------------


def run_interval_arm(cfg: DictConfig, *, base_yaml: Path | None = None) -> RunSummary:
    """Run ``interval.model`` over the repeated nested CV and write its log.

    Args:
        cfg: The composed config (``configs/interval_comparators.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only; default the
            project's ``configs/base.yaml``).

    Returns:
        The runner's summary (aggregates only).

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
    """
    block = cfg.interval
    arm = make_interval_arm(cfg)
    reps = [int(r) for r in block.reps]
    outer_folds = (
        None if block.outer_folds is None else [int(k) for k in block.outer_folds]
    )
    mode = _store_mode(block)
    data = load_cohort_data(cfg, with_proteomics=True, base_yaml=base_yaml)
    assert data.proteome is not None
    splits = load_repeated_splits(cfg)
    store = store_from_config(cfg)
    options = replace(
        runner_options_from_config(cfg, survival_times_fn=boundary_horizons),
        survival_times=tuple(float(t) for t in block.survival_times_days),
    )
    summary = run_nested_cv(
        arm,
        splits,
        reps,
        data=data,
        store=store,
        options=options,
        n_jobs=int(cfg.nested_cv.n_jobs),
        outer_folds=outer_folds,
        mode=mode,
    )

    name = arm.name
    table = read_fold_table(store, name)
    fits = pd.read_parquet(store.artifact_path(name, "fit"))
    preselection = pd.read_parquet(store.artifact_path(name, "preselection"))
    predictions = read_predictions(store, name)
    pooled = pooled_vs_within(
        predictions[predictions["seed"] == SEED_AVERAGE], data.labels
    )
    fold_summary = summarize_fold_table(table)
    surv_columns = [c for c in predictions.columns if c.startswith("surv_")]
    if isinstance(arm, LogitIntervalArm):
        title = "logistic regression with one intercept per boundary"
        model_lines = [
            "logit p(x, t_k) = alpha_k + x'beta on the interval table of each train",
            "fold, L2 penalty on beta only (C * sum(loss) + |beta|^2 / 2,",
            "scikit-learn's convention for C), fitted exactly by scipy's L-BFGS-B",
            f"(scipy {arm.config['scipy_version']}) "
            "along the 12 C in increasing order with warm starts; the refit runs the",
            "same path up to the chosen C. Survival off the boundaries: the running",
            "maximum of the intercepts interpolated linearly in t (constant outside).",
        ]
        fold_lines = logit_fold_lines(table, fits)
        selection = logit_selection_lines(table, arm.settings)
        not_converged = sum(
            int(json.loads(p)["not_converged"]) for p in table["params"]
        )
        convergence = [
            "Convergence of L-BFGS-B: inner fits without success "
            f"{not_converged}; refitted paths (outer, up to the chosen C) without "
            f"success {int(fits['path_not_converged'].sum())}; iterations of the "
            f"chosen fit {int(fits['n_iter'].min())}-{int(fits['n_iter'].max())}; "
            "largest inner iteration count "
            f"{max(int(json.loads(p)['max_iter_inner']) for p in table['params'])}.",
            "Intercepts increasing over the boundaries in "
            f"{int(fits['intercepts_increasing'].sum())} of {len(fits)} folds.",
        ]
    else:
        title = "gradient boosting with t_k monotone"
        model_lines = [
            "HistGradientBoostingClassifier (scikit-learn "
            f"{arm.config['sklearn_version']}) on the pooled",
            "interval table (t_k in years as column 0, constrained monotone",
            "increasing), early stopping off; Optuna "
            f"{arm.config['optuna_version']} TPE over the feature option,",
            "learning rate, leaves and L2, scored by the mean inner C of r^; the",
            "best trial is refitted on the outer train fold. Survival off the",
            "boundaries: the model evaluated at t (a step between boundaries).",
        ]
        fold_lines = hgb_fold_lines(table, fits)
        selection = hgb_selection_lines(table, arm.settings)
        convergence = [
            "Warnings recorded in the inner fits: "
            + json.dumps(
                {
                    k: sum(int(json.loads(p)["warnings"][k]) for p in table["params"])
                    for k in WARNING_KINDS
                }
            )
            + "; in the final fits: "
            + json.dumps({k: int(fits[f"warn_{k}"].sum()) for k in WARNING_KINDS}),
            f"Trees per final fit: {int(fits['n_trees'].min())}-"
            f"{int(fits['n_trees'].max())}.",
        ]
    max_inner_clip = max(
        float(json.loads(p)["max_clip_fraction"]) for p in table["params"]
    )
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    lines = [
        f"Interval comparator — {title} (arm {name!r}) on the interval table over the "
        "repeated nested CV",
        "=" * 72,
        f"Run (UTC)        : {stamp}",
        f"Git SHA (HEAD)   : {_resolve_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Gate G0          : {data.gate.reason if data.gate else 'not read'}",
        f"Repetitions run  : {reps}, outer folds "
        f"{'all' if outer_folds is None else outer_folds} (store mode {mode!r}); "
        f"in the store: {sorted(int(r) for r in table['rep'].unique())}",
        f"Cohort           : {data.n} patients, "
        f"{int(data.labels['event'].sum())} events; proteome "
        f"{data.proteome.X_log2.shape[1]} aptamers",
        f"Data fingerprint : {data.fingerprint}",
        f"Converters' C_i  : {cfg.nested_cv.converter_censoring}",
        f"Metric settings  : Uno's C truncated at {options.eval.uno_tau_days:g} days;"
        f" AUC at {options.eval.auc_days['auc_24']:g} and "
        f"{options.eval.auc_days['auc_36']:g} days; IPCW from each train fold",
        "",
        "Model",
        "-----",
        *model_lines,
        "Every fit (inner and outer) computes its own boundaries (k/5 quantiles of",
        "its train event times), its own univariate Cox preselection and its own",
        "table rows (t_k < C_i) from its train fold; the proteome is the fold",
        "pipeline's (ComBat, train-median imputation, train z-score). Risk r^ =",
        "mean over the boundaries of 1 - S(t_k | x), with S made monotone by the",
        f"clip. Survival stored at {len(surv_columns)} horizons (each fold's four",
        "boundaries and 730 and 1,095 days). No clinical covariate.",
        f"Settings: {json.dumps(arm.settings.as_config())}",
        "",
        "Per fold:",
        "",
        *fold_lines,
        "",
        *selection,
        "",
        *convergence,
        "Monotone clip: largest share of clipped predictions on an inner validation",
        f"fold {max_inner_clip:.3f}; on the outer train patients "
        f"{float(fits['train_clip_fraction'].max()):.3f} (0 expected: both arms are",
        "monotone in t by construction).",
        "",
        *boundary_lines(fits),
        "",
        *preselection_lines(preselection, len(table), _gene_symbols(cfg)),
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


@hydra.main(
    version_base=None, config_path="../configs", config_name="interval_comparators"
)
def main(cfg: DictConfig) -> None:
    """Run the requested interval comparator."""
    seed = int(cfg.seed)
    set_all_seeds(seed)
    logger.info("Interval comparator %r (seed=%d)", cfg.interval.model, seed)
    run_interval_arm(cfg)


if __name__ == "__main__":
    main()
