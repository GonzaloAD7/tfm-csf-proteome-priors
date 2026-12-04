"""TabPFN on the interval table: the arm ``tabpfn_interval``.

Reads ``configs/run_tabpfn.yaml`` (base + ADNI data + the TabPFN model
config) and runs :class:`tfm.models.tabpfn_arm.TabPFNIntervalArm` through the
shared runner over the repeated nested CV, then its permutation importance in
repetition 1. Heavy: it runs on an Apple-silicon GPU
(``model.device=mps``), one worker (one GPU job at a time).

Steps:

1. **First outer fold alone** (``tabpfn_run.first_fold_check``): the
   preregistered trigger of plan B (ADR-0023 item 9) is a first outer fold that
   projects the arm above 72 hours. The first pending unit runs alone, the
   whole arm is projected from its wall time, and the script stops (writing
   the log) if the projection is above ``max_projected_hours``.
2. **The other units**, one call per repetition, in ``merge`` mode. Units
   already in the store (an earlier call) are not rerun; an interrupted call
   resumes from the runner's checkpoints.
3. **Permutation importance** (repetitions of
   ``model.permutation_importance``): for each outer fold, the chosen
   configuration refitted with the train context cached, its baseline checked
   against the stored risk, and the drop in Harrell's C for each of the 500
   proteins with the largest |z| of the fold's preselection
   (:func:`tfm.models.tabpfn_arm.permutation_importance`). Each fold is
   checkpointed in ``data/interim/tabpfn_importance/``, so an interrupted run
   loses at most one fold. Output ``reports/tables/tabpfn_importance.parquet``
   (``09_stability.py`` reads it).

Logs: ``reports/logs/tabpfn_interval.txt`` (per-fold choice and inner C of
every configuration, the checks of t_k, the monotone clip, timings, the
projection, C_w per repetition) and ``reports/logs/tabpfn_importance.txt``.
Aggregates only. TabPFN runs offline with the pinned weights: only
``TABPFN_MODEL_CACHE_DIR`` is read from ``.env``. Contrasts with other arms
(Δ_pre, Δ_práctico) belong to the contrast analysis (``08_run_ablation.py``).
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import hydra
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from omegaconf import DictConfig

from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.fold_summary import pooled_vs_within, summarize_fold_table
from tfm.models.tabpfn_arm import (
    ClassifierFactory,
    TabPFNIntervalArm,
    TabPFNSettings,
    permutation_importance,
)
from tfm.models.tabpfn_local import resolve_device
from tfm.models.tabpfn_survival import boundary_horizons
from tfm.training.nested_cv import (
    NO_MASK,
    SEED_AVERAGE,
    PredictionStore,
    RunSummary,
    format_run_summary,
    load_cohort_data,
    outer_fold_data,
    read_fold_table,
    read_predictions,
    run_nested_cv,
    runner_options_from_config,
    store_from_config,
)
from tfm.utils.io import ensure_dir, project_root
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

#: Proteins listed in the importance log.
_TOP_IMPORTANCE: int = 20
#: Version of the importance checkpoints (bump if their content changes).
_IMPORTANCE_VERSION: int = 1


class ProjectionExceededError(RuntimeError):
    """The first outer fold projects the arm above the plan B threshold."""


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


def _load_cache_dir_from_dotenv() -> None:
    """Copy ``TABPFN_MODEL_CACHE_DIR`` from ``.env`` into the environment.

    Reads ``.env`` without loading it, so no other key (the Prior Labs token
    in particular) enters this process.
    """
    env_file = project_root() / ".env"
    if "TABPFN_MODEL_CACHE_DIR" in os.environ or not env_file.is_file():
        return
    value = dotenv_values(env_file).get("TABPFN_MODEL_CACHE_DIR")
    if value:
        os.environ["TABPFN_MODEL_CACHE_DIR"] = value


def _store_mode(block: DictConfig) -> Literal["merge", "replace"]:
    if str(block.store_mode) not in ("merge", "replace"):
        raise ValueError(
            f"tabpfn_run.store_mode must be merge or replace, got {block.store_mode!r}."
        )
    return "replace" if str(block.store_mode) == "replace" else "merge"


def _fmt(value: Any, spec: str = ".4f") -> str:
    if value is None:
        return "nan"
    number = float(value)
    return "nan" if np.isnan(number) else format(number, spec)


def _gene_symbols(cfg: DictConfig) -> dict[str, str]:
    """SeqId → gene symbol from the aptamer metadata (empty if absent)."""
    path_value = cfg.data.outputs.get("aptamer_meta_parquet")
    if path_value is None or not Path(str(path_value)).exists():
        return {}
    meta = pd.read_parquet(Path(str(path_value)))
    if "EntrezGeneSymbol" not in meta.columns:
        return {}
    return {str(k): str(v) for k, v in meta["EntrezGeneSymbol"].items()}


def make_tabpfn_arm(
    cfg: DictConfig, factory: ClassifierFactory | None = None
) -> TabPFNIntervalArm:
    """The arm with the config's settings (``factory`` for tests only)."""
    settings = TabPFNSettings.from_config(
        cfg.model,
        extra_times=[float(t) for t in cfg.tabpfn_run.survival_times_days],
    )
    return TabPFNIntervalArm(settings, factory=factory)


def _stored_units(store: PredictionStore, name: str) -> set[tuple[int, int]]:
    """(rep, outer fold) already in the arm's store (empty if none)."""
    try:
        table = read_fold_table(store, name)
    except FileNotFoundError:
        return set()
    return {
        (int(r), int(k)) for r, k in zip(table["rep"], table["outer_fold"], strict=True)
    }


# -----------------------------------------------------------------------------
# Log blocks (aggregates only).
# -----------------------------------------------------------------------------


def fold_lines(table: pd.DataFrame, fits: pd.DataFrame) -> list[str]:
    """Per-fold choice, checks and scores."""
    merged = table.merge(
        fits, on=["rep", "outer_fold", "mask_id"], how="left", suffixes=("", "_fit")
    )
    header = (
        f"{'rep':>4}{'fold':>5}{'config':>12}{'inner C':>9}{'test C':>8}{'Uno C':>8}"
        f"{'rows':>6}{'t_k':>11}{'see t_k':>9}{'clip':>7}{'fit s':>7}{'pred s':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in merged.itertuples(index=False):
        params = json.loads(str(row.params))
        lines.append(
            f"{int(row.rep):>4}{int(row.outer_fold):>5}{str(row.config):>12}"
            f"{_fmt(params['inner_c']):>9}{float(row.c_harrell):>8.4f}"
            f"{float(row.uno_c):>8.4f}{int(row.n_rows):>6}{str(row.time_modality):>11}"
            f"{int(row.members_seeing_time):>4}/{int(row.n_members):<4}"
            f"{float(row.test_clip_fraction):>7.3f}{float(row.fit_seconds):>7.1f}"
            f"{float(row.predict_seconds):>8.1f}"
        )
    return lines


def config_lines(table: pd.DataFrame, settings: TabPFNSettings) -> list[str]:
    """How the grid was chosen across the folds, and each configuration's cost."""
    params = [json.loads(p) for p in table["params"]]
    chosen = pd.Series([p["config"] for p in params])
    lines = [
        "Choice over the folds (grid; mean inner C of r^, ties to the earlier):",
        "  "
        + ", ".join(
            f"{c.name}: {int((chosen == c.name).sum())}" for c in settings.configs
        ),
        "  per configuration: median of its mean inner C over the folds; median",
        "  fit and predict seconds of one inner fit; largest inner clip fraction;",
        "  members seeing t_k (min over the inner fits):",
    ]
    for config in settings.configs:
        stats = [p["configs"][config.name] for p in params]
        means = [s["mean_c"] for s in stats if s["mean_c"] is not None]
        fits = [v for s in stats for v in s["fit_seconds"]]
        preds = [v for s in stats for v in s["predict_seconds"]]
        seeing = [v for s in stats for v in s["members_seeing_time"]]
        lines.append(
            f"    {config.name:<12}{'median C':>10} "
            f"{_fmt(float(np.median(means)) if means else None)}"
            f"{'fit s':>8} {_fmt(float(np.median(fits)) if fits else None, '.1f')}"
            f"{'predict s':>11} "
            f"{_fmt(float(np.median(preds)) if preds else None, '.1f')}"
            f"{'clip':>6} {max(float(s['max_clip']) for s in stats):.3f}"
            f"{'see t_k':>9} {min(seeing) if seeing else 'nan'}"
        )
    lines.append(
        "  inner folds that could not form a table: "
        f"{sum(int(p['n_inner_failed']) for p in params)}"
    )
    return lines


def _summary_lines(summary: pd.DataFrame) -> list[str]:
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
    header = (
        f"{'rep':>5}{'share':>8}{'C_w':>9}{'C between':>11}{'C pooled':>10}"
        f"{'sd ratio':>10}{'C pooled scaled':>17}"
    )
    lines = [header, "-" * len(header)]
    for row in pooled.itertuples(index=False):
        lines.append(
            f"{row.rep:>5}{row.share_within:>8.3f}{row.c_w:>9.4f}{row.c_between:>11.4f}"
            f"{row.c_pooled:>10.4f}{row.risk_sd_ratio:>10.2f}"
            f"{row.c_pooled_scaled:>17.4f}"
        )
    return lines


# -----------------------------------------------------------------------------
# Permutation importance.
# -----------------------------------------------------------------------------


def _importance_key(
    arm: TabPFNIntervalArm,
    params: str,
    stored_risk: np.ndarray,
    n_proteins: int,
    seed: int,
) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(json.dumps(arm.config, sort_keys=True).encode())
    digest.update(params.encode())
    digest.update(np.ascontiguousarray(stored_risk, dtype=np.float64).tobytes())
    digest.update(f"{n_proteins}|{seed}|{_IMPORTANCE_VERSION}".encode())
    return digest.hexdigest()


def run_importance(
    cfg: DictConfig,
    arm: TabPFNIntervalArm,
    data: Any,
    splits: Any,
    options: Any,
    store: PredictionStore,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Permutation importance of every outer fold of the configured repetitions.

    Returns:
        The concatenated importance table (no RIDs) and one record per fold
        (choice, baseline C, check against the store, timings, memory).
    """
    block = cfg.model.permutation_importance
    n_proteins = int(block.n_proteins)
    reps = [int(r) for r in block.repetitions]
    table = read_fold_table(store, arm.name)
    predictions = read_predictions(store, arm.name)
    predictions = predictions[
        (predictions["seed"] == SEED_AVERAGE) & (predictions["mask_id"] == NO_MASK)
    ]
    checkpoint_dir = Path(str(cfg.tabpfn_run.outputs.importance_checkpoints))
    frames: list[pd.DataFrame] = []
    records: list[dict[str, Any]] = []
    for row in table.sort_values(["rep", "outer_fold"]).itertuples(index=False):
        rep, outer = int(row.rep), int(row.outer_fold)
        if rep not in reps:
            continue
        stored = predictions[
            (predictions["rep"] == rep) & (predictions["outer_fold"] == outer)
        ].set_index("RID")["risk"]
        train, test = outer_fold_data(data, splits, rep, outer, options)
        stored_risk = stored.loc[list(test.rids)].to_numpy(dtype=np.float64)
        key = _importance_key(
            arm, str(row.params), stored_risk, n_proteins, int(cfg.seed)
        )
        path = checkpoint_dir / f"rep{rep}_outer{outer}.parquet"
        meta_path = path.with_suffix(".json")
        if path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("key") == key:
                frames.append(pd.read_parquet(path))
                records.append({**meta["record"], "from_checkpoint": True})
                continue
        result = permutation_importance(
            arm,
            train,
            test,
            json.loads(str(row.params)),
            n_proteins=n_proteins,
            seed=int(cfg.seed),
            stored_risk=stored_risk,
        )
        frame = result.table.copy()
        frame.insert(0, "outer_fold", outer)
        frame.insert(0, "rep", rep)
        frame.insert(2, "config", result.config)
        frame["c_base"] = result.c_base
        record = {
            "rep": rep,
            "outer_fold": outer,
            "config": result.config,
            "c_base": result.c_base,
            "max_abs_diff_vs_store": result.max_abs_diff_vs_store,
            "fit_seconds": result.fit_seconds,
            "predict_seconds": result.predict_seconds,
            "n_predicted": result.n_predicted,
            "device_memory_gb": result.device_memory_gb,
        }
        ensure_dir(checkpoint_dir)
        frame.to_parquet(path, index=False)
        meta_path.write_text(
            json.dumps({"key": key, "record": record}), encoding="utf-8"
        )
        frames.append(frame)
        records.append({**record, "from_checkpoint": False})
        logger.info(
            "Importance rep %d outer %d: %d proteins predicted, %.0f s.",
            rep,
            outer,
            result.n_predicted,
            result.fit_seconds + result.predict_seconds,
        )
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, records


def importance_lines(
    importance: pd.DataFrame, records: list[dict[str, Any]], symbols: dict[str, str]
) -> list[str]:
    """Per-fold record and the proteins with the largest mean drop in C."""
    lines = [
        "Permutation importance (drop in Harrell's C on the test fold when one",
        "protein is permuted among the test patients; refit with the train",
        "context cached; the 500 proteins with the largest |z| of each fold):",
        "",
        f"{'rep':>4}{'fold':>5}{'config':>12}{'C base':>9}{'|diff| vs store':>17}"
        f"{'predicted':>10}{'fit s':>8}{'pred s':>9}{'MPS GB':>8}",
    ]
    for r in records:
        memory = r["device_memory_gb"]
        lines.append(
            f"{int(r['rep']):>4}{int(r['outer_fold']):>5}{str(r['config']):>12}"
            f"{float(r['c_base']):>9.4f}"
            f"{_fmt(r['max_abs_diff_vs_store'], '.2e'):>17}{int(r['n_predicted']):>10}"
            f"{float(r['fit_seconds']):>8.1f}{float(r['predict_seconds']):>9.1f}"
            f"{_fmt(memory, '.1f'):>8}"
            + ("  (checkpoint)" if r.get("from_checkpoint") else "")
        )
    if importance.empty:
        return lines
    mean_drop = (
        importance.groupby("protein")["drop"].mean().sort_values(ascending=False)
    )
    n_folds = importance.groupby("protein")["outer_fold"].nunique()
    lines += [
        "",
        f"The {_TOP_IMPORTANCE} proteins with the largest mean drop over the folds "
        "(0 where a fold's configuration did not use the protein):",
    ]
    for protein, drop in mean_drop.head(_TOP_IMPORTANCE).items():
        lines.append(
            f"    {protein:<12}{symbols.get(str(protein), ''):<12}"
            f"mean drop {float(drop):+.4f}  in {int(n_folds[protein])} folds"
        )
    return lines


# -----------------------------------------------------------------------------
# Entry point.
# -----------------------------------------------------------------------------


def run_tabpfn(
    cfg: DictConfig,
    *,
    base_yaml: Path | None = None,
    factory: ClassifierFactory | None = None,
) -> dict[str, Any]:
    """Run ``tabpfn_interval`` and its permutation importance; write the logs.

    Args:
        cfg: The composed config (``configs/run_tabpfn.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only).
        factory: Classifier factory (tests only; TabPFN by default).

    Returns:
        ``summaries`` (the runner's summaries), ``projection_hours`` (or
        ``None``), ``importance`` (the table, or ``None``).

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
        ProjectionExceededError: If the first outer fold projects the arm
            above ``max_projected_hours`` (the log is written first).
    """
    block = cfg.tabpfn_run
    arm = make_tabpfn_arm(cfg, factory)
    settings = arm.settings
    n_jobs = int(block.n_jobs)
    if settings.device != "cpu":
        resolve_device(settings.device)
        if n_jobs != 1:
            raise ValueError(
                "On a GPU TabPFN runs with one worker (tabpfn_run.n_jobs)."
            )
    reps = [int(r) for r in block.reps]
    folds = (
        list(range(5))
        if block.outer_folds is None
        else [int(k) for k in block.outer_folds]
    )
    mode = _store_mode(block)
    resume = bool(block.resume)
    data = load_cohort_data(cfg, with_proteomics=True, base_yaml=base_yaml)
    assert data.proteome is not None
    digests = arm.factory.prepare()
    splits = load_repeated_splits(cfg)
    store = store_from_config(cfg)
    options = replace(
        runner_options_from_config(cfg, survival_times_fn=boundary_horizons),
        survival_times=tuple(float(t) for t in block.survival_times_days),
    )
    units = [(r, k) for r in reps for k in folds]
    stored = set() if mode == "replace" else _stored_units(store, arm.name)
    pending = [u for u in units if u not in stored]
    summaries: list[RunSummary] = []
    projection: float | None = None
    first_note = "not run (no pending unit)" if not pending else "skipped"

    def _run(rep: int, outer_folds: list[int]) -> RunSummary:
        nonlocal mode
        summary = run_nested_cv(
            arm,
            splits,
            [rep],
            data=data,
            store=store,
            options=options,
            n_jobs=n_jobs,
            outer_folds=outer_folds,
            mode=mode,
            resume=resume,
        )
        mode = "merge"
        summaries.append(summary)
        return summary

    if pending and bool(block.first_fold_check):
        first = pending[0]
        summary = _run(first[0], [first[1]])
        if summary.n_resumed == 0 and summary.n_tune_calls > 0:
            projection = summary.seconds * len(units) / n_jobs / 3600.0
            first_note = (
                f"rep {first[0]} outer fold {first[1]}: {summary.seconds:.0f} s; "
                f"projected for the {len(units)} units: {projection:.1f} h "
                f"(threshold {float(block.max_projected_hours):g} h)"
            )
        else:
            first_note = (
                f"rep {first[0]} outer fold {first[1]} came from a checkpoint: "
                "no projection"
            )
        pending = pending[1:]
        if projection is not None and projection > float(block.max_projected_hours):
            _write_log(cfg, arm, store, data, summaries, digests, first_note, [])
            raise ProjectionExceededError(
                f"The first outer fold projects tabpfn_interval at {projection:.1f} h, "
                f"above {float(block.max_projected_hours):g} h: plan B "
                "(one classifier per boundary, ADR-0023 item 9) needs an ADR."
            )
    for rep in reps:
        rest = [k for (r, k) in pending if r == rep]
        if rest:
            _run(rep, rest)

    importance: pd.DataFrame | None = None
    records: list[dict[str, Any]] = []
    if bool(block.importance):
        importance, records = run_importance(cfg, arm, data, splits, options, store)
        path = Path(str(block.outputs.importance_table))
        ensure_dir(path.parent)
        importance.to_parquet(path, index=False)
        lines = [
            "Permutation importance of tabpfn_interval",
            "=" * 72,
            f"Run (UTC)        : {datetime.now(UTC).isoformat(timespec='seconds')}",
            f"Git SHA (HEAD)   : {_resolve_git_sha()}",
            f"Device           : {settings.device}; fit_mode "
            f"{settings.importance_fit_mode}, kv_cache_precision "
            f"{settings.kv_cache_precision}, keep_cache_on_device "
            f"{settings.keep_cache_on_device}",
            f"Table            : {path.name} ({len(importance)} rows)",
            "",
            *importance_lines(importance, records, _gene_symbols(cfg)),
        ]
        _write_text(Path(str(block.outputs.importance_log)), "\n".join(lines) + "\n")
    _write_log(cfg, arm, store, data, summaries, digests, first_note, records)
    return {
        "summaries": summaries,
        "projection_hours": projection,
        "importance": importance,
    }


def _write_log(
    cfg: DictConfig,
    arm: TabPFNIntervalArm,
    store: PredictionStore,
    data: Any,
    summaries: list[RunSummary],
    digests: dict[str, str],
    first_note: str,
    records: list[dict[str, Any]],
) -> None:
    """The arm log (whatever is in the store so far)."""
    block = cfg.tabpfn_run
    settings = arm.settings
    lines = [
        "TabPFN on the interval table (arm 'tabpfn_interval') over the "
        "repeated nested CV",
        "=" * 72,
        f"Run (UTC)        : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git SHA (HEAD)   : {_resolve_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Gate G0          : {data.gate.reason if data.gate else 'not read'}",
        f"Cohort           : {data.n} patients, {int(data.labels['event'].sum())} "
        f"events; proteome {data.proteome.X_log2.shape[1]} aptamers",
        f"Data fingerprint : {data.fingerprint}",
        f"Converters' C_i  : {cfg.nested_cv.converter_censoring}",
        f"Device           : {settings.device}; precision "
        f"{settings.inference_precision}"
        f"; workers {int(block.n_jobs)}; factory {arm.factory.identity}",
        f"tabpfn           : {settings.package_version}; weights "
        + ", ".join(
            f"{name} {digest[:12]}" for name, digest in sorted(digests.items())
        ),
        f"First outer fold : {first_note}",
        "",
        "Model",
        "-----",
        "TabPFN classifier on the pooled interval table of each train fold (t_k in",
        "years as column 0, `time_first` subsampling so every member sees it); five",
        "configurations (TabPFN-3.5 on every protein; RealTabPFN-2.5 on the k",
        "proteins with the largest univariate Cox |z|) chosen by the mean inner C",
        "of r^. Risk r^ = mean over the boundaries of 1 - S(t_k | x), S monotone by",
        "the clip; survival stored at the boundaries and at 730 and 1,095 days.",
        f"Settings: {json.dumps(settings.as_config())}",
    ]
    try:
        table = read_fold_table(store, arm.name)
        fits = pd.read_parquet(store.artifact_path(arm.name, "fit"))
    except FileNotFoundError:
        table = pd.DataFrame()
        fits = pd.DataFrame()
    if not table.empty:
        predictions = read_predictions(store, arm.name)
        pooled = pooled_vs_within(
            predictions[predictions["seed"] == SEED_AVERAGE], data.labels
        )
        non_numerical = int((fits["time_modality"] != "numerical").sum())
        lines += [
            "",
            "Per fold:",
            "",
            *fold_lines(table, fits),
            "",
            *config_lines(table, settings),
            "",
            "t_k typed numerical in every final fit: "
            f"{'yes' if non_numerical == 0 else 'NO'}"
            f"; members seeing t_k {int(fits['members_seeing_time'].min())}-"
            f"{int(fits['members_seeing_time'].max())} of "
            f"{int(fits['n_members'].min())}-{int(fits['n_members'].max())}.",
            "Monotone clip (share of test patients x boundaries changed): max "
            f"{float(fits['test_clip_fraction'].max()):.3f}, median "
            f"{float(fits['test_clip_fraction'].median()):.3f}.",
            f"Final fits: {float(fits['fit_seconds'].sum()):.0f} s fitting and "
            f"{float(fits['predict_seconds'].sum()):.0f} s predicting in all.",
            "",
            "Per repetition and over every fold (descriptive; the contrasts are",
            "computed separately):",
            "",
            *_summary_lines(summarize_fold_table(table)),
            "",
            "Rank-pooled C next to C_w (exploratory):",
            "",
            *_pooled_lines(pooled),
        ]
    if records:
        diffs = [
            r["max_abs_diff_vs_store"]
            for r in records
            if r["max_abs_diff_vs_store"] is not None
        ]
        lines += [
            "",
            "Permutation importance: see tabpfn_importance.txt; cached refit against",
            "the stored risk, largest |difference| "
            f"{_fmt(max(diffs) if diffs else None, '.2e')}.",
        ]
    lines += ["", "Runner", "------"]
    lines += [format_run_summary(s).rstrip("\n") for s in summaries] or ["(no call)"]
    _write_text(Path(str(block.outputs.arm_log)), "\n".join(lines) + "\n")
    logger.info("Wrote the arm log to %s", block.outputs.arm_log)


@hydra.main(version_base=None, config_path="../configs", config_name="run_tabpfn")
def main(cfg: DictConfig) -> None:
    """Run tabpfn_interval and its importance."""
    seed = int(cfg.seed)
    set_all_seeds(seed)
    _load_cache_dir_from_dotenv()
    logger.info("Running tabpfn_interval (seed=%d, device=%s)", seed, cfg.model.device)
    run_tabpfn(cfg)


if __name__ == "__main__":
    main()
