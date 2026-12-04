"""Stability and identifiability of the pathway autoencoder (H4).

For repetition 1 and its 5 outer folds, trains the pathway autoencoder to
convergence with 10 model seeds on the expert mask, ``perm_s0001`` …
``perm_s0099`` and the 10 co-expression versions (5,500 fits), with the
hyperparameters and α that the ``pae_cox`` arm chose for prediction (read
from its fold table), and computes per node the activation stability
S_j, the weight stability κ_j and the coherence h_j; then the mask-level
randomization test of H4, Nogueira's Φ̂ of the top-20 nodes (and of the
top-20 proteins of ``coxnet`` and ``tabpfn_interval``), and the final losses
across masks (:mod:`tfm.evaluation.stability`).

Units are (mask, outer fold) pairs run in parallel (one torch thread per
worker); each writes a checkpoint, so an interrupted run resumes. The log and
tables hold aggregates only. Heavy: about 19 h with 8 workers on an Apple M5
CPU.

Usage::

    python scripts/09_stability.py
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import joblib
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from tfm.data.masks import sha256_file
from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.stability import (
    StabilityTask,
    h4_test,
    load_unit,
    nogueira_stability,
    run_stability_task,
    top_k_matrix,
    unit_key,
)
from tfm.models.representation_arms import mask_family
from tfm.training.nested_cv import (
    load_cohort_data,
    outer_fold_data,
    read_fold_table,
    runner_options_from_config,
    store_from_config,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _plain(node: Any) -> Any:
    return (
        OmegaConf.to_container(node, resolve=True)
        if OmegaConf.is_config(node)
        else node
    )


def stability_mask_ids(block: DictConfig) -> list[str]:
    """The expert mask, ``perm_s0001``… and ``coexp_v01``…."""
    ids = [str(block.masks.expert)]
    ids += [f"perm_s{k:04d}" for k in range(1, int(block.n_permutations) + 1)]
    ids += [f"coexp_v{v:02d}" for v in range(1, int(block.coexp_versions) + 1)]
    return ids


def chosen_params(
    table: pd.DataFrame, rep: int, expert: str, folds: Sequence[int]
) -> dict[tuple[int, str], dict[str, Any]]:
    """Hyperparameters and α chosen for prediction, per (outer fold, family).

    Every mask of a family shares one tuning per fold (``pae_cox``), which is
    checked here on the masks present in the fold table.

    Raises:
        ValueError: If a fold or family is missing or its masks disagree.
    """
    rows = table[table["rep"] == rep]
    out: dict[tuple[int, str], dict[str, Any]] = {}
    for outer in folds:
        fold = rows[rows["outer_fold"] == outer]
        for mask_id, params in zip(fold["mask_id"], fold["params"], strict=True):
            family = mask_family(str(mask_id), expert)
            p = json.loads(params)
            chosen = {
                "hp": dict(p["hp"]),
                "alpha": float(p["alpha"]),
                "alpha_index": int(p["alpha_index"]),
            }
            previous = out.setdefault((int(outer), family), chosen)
            if previous != chosen:
                raise ValueError(
                    f"rep {rep} fold {outer}: the {family} masks disagree on their "
                    "chosen hyperparameters."
                )
        for family in ("expert", "perm", "coexp"):
            if (int(outer), family) not in out:
                raise ValueError(
                    f"rep {rep} fold {outer}: no {family} row in the store."
                )
    return out


def _model_cfg(cfg: DictConfig) -> dict[str, Any]:
    model_cfg = dict(_plain(cfg.model))
    model_cfg.pop("search_space", None)
    if cfg.stability.get("max_epochs") is not None:
        conv = dict(model_cfg["convergence"])
        conv["max_epochs"] = int(cfg.stability.max_epochs)
        model_cfg["convergence"] = conv
    return model_cfg


def build_tasks(
    cfg: DictConfig,
    params: Mapping[tuple[int, str], dict[str, Any]],
    folds: Sequence[int],
    fingerprint: str,
    manifest_sha: str,
) -> list[StabilityTask]:
    """One task per (mask, outer fold), with its checkpoint path and key."""
    block = cfg.stability
    expert = str(block.masks.expert)
    model_cfg = _model_cfg(cfg)
    seeds = tuple(int(s) for s in block.seeds)
    threads = int(cfg.nested_cv.threads_per_worker)
    masks = {
        "masks_dir": str(block.masks.masks_dir),
        "expert": expert,
        "coexp_dir": str(block.masks.coexp_dir),
        "coexp_on_miss": str(block.masks.coexp_on_miss),
    }
    rep = int(block.rep)
    tasks = []
    for mask_id in stability_mask_ids(block):
        family = mask_family(mask_id, expert)
        for outer in folds:
            chosen = params[(int(outer), family)]
            key = unit_key(
                {
                    "mask_id": mask_id,
                    "rep": rep,
                    "outer": int(outer),
                    "hp": chosen["hp"],
                    "alpha": chosen["alpha"],
                    "seeds": list(seeds),
                    "model": model_cfg,
                    "data": fingerprint,
                    "masks_manifest": manifest_sha,
                    "threads": threads,
                    "torch": str(torch.__version__),
                    "base_seed": int(cfg.seed),
                }
            )
            path = (
                Path(str(block.checkpoint_dir))
                / f"rep{rep}_outer{outer}__{mask_id}.npz"
            )
            tasks.append(
                StabilityTask(
                    mask_id=mask_id,
                    family=family,
                    rep=rep,
                    outer=int(outer),
                    hp=dict(chosen["hp"]),
                    alpha=float(chosen["alpha"]),
                    seeds=seeds,
                    key=key,
                    path=str(path),
                    model_cfg=model_cfg,
                    masks=masks,
                    base_seed=int(cfg.seed),
                    threads=threads,
                )
            )
    return tasks


def _run_tasks(
    tasks: Sequence[StabilityTask],
    fold_data: Mapping[int, tuple[Any, Any]],
    n_jobs: int,
    threads: int,
) -> None:
    n = len(tasks)
    if n == 0:
        return
    t0 = time.perf_counter()

    def report(i: int, out: Mapping[str, Any]) -> None:
        elapsed = time.perf_counter() - t0
        logger.info(
            "  unit %d/%d done: %s, outer fold %d, %.0f s (%d of %d seeds "
            "converged, %d diverged, max |w| outside mask %.1e); elapsed %.0f s.",
            i,
            n,
            out["mask_id"],
            out["outer"],
            out["seconds"],
            out["n_converged"],
            len(tasks[0].seeds),
            out["n_diverged"],
            out["max_abs_outside_mask"],
            elapsed,
        )

    if n_jobs == 1:
        for i, task in enumerate(tasks, start=1):
            train, test = fold_data[task.outer]
            report(i, run_stability_task(task, train, test))
        return
    with joblib.parallel_config(backend="loky", inner_max_num_threads=threads):
        parallel = joblib.Parallel(
            n_jobs=n_jobs, max_nbytes=None, return_as="generator_unordered"
        )
        outputs = parallel(
            joblib.delayed(run_stability_task)(task, *fold_data[task.outer])
            for task in tasks
        )
        for i, out in enumerate(outputs, start=1):
            report(i, out)


# -----------------------------------------------------------------------------
# Aggregation.
# -----------------------------------------------------------------------------


def _quartiles(values: Any) -> str:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "n/a"
    q = np.quantile(v, [0.25, 0.5, 0.75])
    return f"{q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f} (mean {v.mean():.3f})"


def collect_units(
    tasks: Sequence[StabilityTask],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], np.ndarray]]:
    """Node rows, fit rows and |β| matrices from the checkpoints.

    Raises:
        RuntimeError: If a checkpoint is missing or has another key.
    """
    nodes: list[pd.DataFrame] = []
    fits: list[dict[str, Any]] = []
    betas: dict[tuple[str, int], np.ndarray] = {}
    for task in tasks:
        unit = load_unit(task.path, task.key)
        if unit is None:
            raise RuntimeError(
                f"No valid checkpoint for {task.mask_id} fold {task.outer}."
            )
        K = int(unit["S"].size)
        abs_beta = np.asarray(unit["abs_beta"], dtype=np.float64)
        top = top_k_matrix(abs_beta)
        nodes.append(
            pd.DataFrame(
                {
                    "mask_id": task.mask_id,
                    "kind": task.family,
                    "outer_fold": task.outer,
                    "node": np.arange(K, dtype=np.int64),
                    "size": unit["size"],
                    "S": unit["S"],
                    "kappa": unit["kappa"],
                    "h": unit["h"],
                    "n_constant": unit["n_constant"],
                    "n_zero": unit["n_zero"],
                    "mean_abs_beta": np.nanmean(abs_beta, axis=0),
                    "top20_share": top.mean(axis=0),
                }
            )
        )
        for row in unit["fits"]:
            fits.append(
                {
                    "mask_id": task.mask_id,
                    "kind": task.family,
                    "outer_fold": task.outer,
                    **row,
                }
            )
        betas[(task.mask_id, task.outer)] = abs_beta
    return pd.concat(nodes, ignore_index=True), pd.DataFrame(fits), betas


def node_phi(
    betas: Mapping[tuple[str, int], np.ndarray],
    mask_id: str,
    folds: Sequence[int],
    k: int,
) -> tuple[float, float]:
    """Φ̂ of the top-k nodes across seeds (mean over folds) and across folds
    (mean over seeds; NaN for co-expression masks, whose nodes change)."""
    seeds_phi = []
    for outer in folds:
        b = betas[(mask_id, outer)]
        ok = np.isfinite(b).all(axis=1)
        if ok.sum() >= 2:
            seeds_phi.append(nogueira_stability(top_k_matrix(b[ok], k)))
    folds_phi = []
    if not mask_id.startswith("coexp_") and len(folds) >= 2:
        n_seeds = betas[(mask_id, folds[0])].shape[0]
        for s in range(n_seeds):
            rows = np.stack([betas[(mask_id, outer)][s] for outer in folds])
            if np.isfinite(rows).all():
                folds_phi.append(nogueira_stability(top_k_matrix(rows, k)))
    seeds_value = float(np.mean(seeds_phi)) if seeds_phi else float("nan")
    folds_value = float(np.mean(folds_phi)) if folds_phi else float("nan")
    return seeds_value, folds_value


def protein_phi(
    scores: pd.DataFrame, proteins: Sequence[str], k: int
) -> tuple[float, int]:
    """Φ̂ of the top-k proteins across the folds of ``scores`` (columns
    ``fold``, ``protein``, ``score``), d = len(proteins)."""
    index = {p: i for i, p in enumerate(proteins)}
    folds = sorted(scores["fold"].unique())
    matrix = np.zeros((len(folds), len(proteins)))
    for row, fold in enumerate(folds):
        part = scores[scores["fold"] == fold]
        cols = [index[str(p)] for p in part["protein"]]
        matrix[row, cols] = part["score"].to_numpy(dtype=np.float64)
    return nogueira_stability(top_k_matrix(matrix, k)), len(folds)


def run_stability(cfg: DictConfig, *, base_yaml: Path | None = None) -> dict[str, Any]:
    """Run the stability analysis and write its tables and log."""
    block = cfg.stability
    rep = int(block.rep)
    expert = str(block.masks.expert)
    k = int(block.top_k)
    folds = (
        list(range(5))
        if block.outer_folds is None
        else [int(f) for f in block.outer_folds]
    )
    data = load_cohort_data(cfg, with_proteomics=True, base_yaml=base_yaml)
    splits = load_repeated_splits(cfg)
    options = runner_options_from_config(cfg)
    store = store_from_config(cfg)
    table = read_fold_table(store, str(block.source_arm))
    params = chosen_params(table, rep, expert, folds)
    manifest_sha = sha256_file(Path(str(block.masks.masks_dir)) / "manifest.csv")
    tasks = build_tasks(cfg, params, folds, data.fingerprint, manifest_sha)
    pending = [
        t
        for t in tasks
        if not (bool(block.resume) and load_unit(t.path, t.key) is not None)
    ]
    logger.info(
        "Stability: %d units (%d masks x %d folds), %d pending, %d seeds, n_jobs=%d.",
        len(tasks),
        len(stability_mask_ids(block)),
        len(folds),
        len(pending),
        len(block.seeds),
        int(block.n_jobs),
    )
    t0 = time.perf_counter()
    if pending:
        fold_data = {
            outer: outer_fold_data(data, splits, rep, outer, options) for outer in folds
        }
        _run_tasks(
            pending, fold_data, int(block.n_jobs), int(cfg.nested_cv.threads_per_worker)
        )
    run_seconds = time.perf_counter() - t0
    nodes, fits, betas = collect_units(tasks)
    result = analyse(cfg, nodes, fits, betas, folds, k, store, data)
    write_outputs(
        cfg, nodes, fits, result, params, folds, data, run_seconds, len(pending)
    )
    return result


def _final_loss_lines(
    fits: pd.DataFrame, expert: str, folds: Sequence[int]
) -> list[str]:
    lines = []
    per = (
        fits.groupby(["mask_id", "kind", "outer_fold"])["final_loss"]
        .mean()
        .reset_index()
    )
    for outer in folds:
        part = per[per["outer_fold"] == outer]
        e = part.loc[part["mask_id"] == expert, "final_loss"]
        p = part.loc[part["kind"] == "perm", "final_loss"].to_numpy()
        c = part.loc[part["kind"] == "coexp", "final_loss"].to_numpy()
        if e.empty:
            continue
        ev = float(e.iloc[0])
        rank = f"{int(np.sum(p < ev)) + 1} of {p.size + 1}" if p.size else "n/a"
        lines.append(
            f"    fold {outer}: expert {ev:.5f}; permuted median "
            f"{np.median(p) if p.size else float('nan'):.5f} "
            f"(range {p.min() if p.size else float('nan'):.5f}-"
            f"{p.max() if p.size else float('nan'):.5f}); expert rank {rank}; "
            f"co-expression median {np.median(c) if c.size else float('nan'):.5f}"
        )
    return lines


def analyse(
    cfg: DictConfig,
    nodes: pd.DataFrame,
    fits: pd.DataFrame,
    betas: Mapping[tuple[str, int], np.ndarray],
    folds: Sequence[int],
    k: int,
    store: Any,
    data: Any,
) -> dict[str, Any]:
    """H4, positive control, top-k stability and the mask table."""
    block = cfg.stability
    expert = str(block.masks.expert)
    out: dict[str, Any] = {"notes": []}
    static = nodes[nodes["kind"] != "coexp"]
    averaged = (
        static.groupby(["mask_id", "kind", "node"], sort=True)
        .agg(
            S=("S", "mean"),
            kappa=("kappa", "mean"),
            h=("h", "mean"),
            size=("size", "first"),
        )
        .reset_index()
    )
    averaged["log_size"] = np.log(averaged["size"].astype(np.float64))
    finite = np.isfinite(averaged[["S", "h", "log_size"]].to_numpy()).all(axis=1)
    out["n_nonfinite_nodes"] = int((~finite).sum())
    h4 = None
    n_perm = averaged.loc[averaged["kind"] == "perm", "mask_id"].nunique()
    if n_perm >= 2 and expert in set(averaged["mask_id"]):
        h4 = h4_test(averaged[finite], expert)
    else:
        out["notes"].append(
            "H4 not computed: needs the expert mask and >= 2 permuted masks."
        )
    out["h4"] = h4

    # Mask table.
    rows = []
    for mask_id, group in nodes.groupby("mask_id", sort=False):
        kind = str(group["kind"].iloc[0])
        f = fits[fits["mask_id"] == mask_id]
        phi_seeds, phi_folds = node_phi(betas, str(mask_id), folds, k)
        rows.append(
            {
                "mask_id": mask_id,
                "kind": kind,
                "n_folds": int(group["outer_fold"].nunique()),
                "mean_S": float(group.groupby("outer_fold")["S"].mean().mean()),
                "median_S": float(group["S"].median()),
                "mean_kappa": float(group.groupby("outer_fold")["kappa"].mean().mean()),
                "mean_h": float(group.groupby("outer_fold")["h"].mean().mean()),
                "phi_top20_seeds": phi_seeds,
                "phi_top20_folds": phi_folds,
                "final_loss_mean": float(f["final_loss"].mean()),
                "final_reconstruction_mean": float(f["final_reconstruction"].mean()),
                "share_converged": float(f["converged"].mean()),
                "n_diverged": int(f["diverged"].sum()),
                "median_epochs": float(f["n_epochs"].median()),
                "max_abs_outside_mask": float(f["max_abs_outside_mask"].max()),
            }
        )
    masks = pd.DataFrame(rows)
    if h4 is not None:
        masks = masks.merge(
            h4.masks[["mask_id", "T", "p_self"]], on="mask_id", how="left"
        )
        masks["p_h4"] = np.where(masks["mask_id"] == expert, h4.p, np.nan)
    out["masks"] = masks

    # Positive control: every co-expression version more stable than every
    # static mask (mean S over nodes and folds).
    coexp = masks.loc[masks["kind"] == "coexp", "mean_S"]
    others = masks.loc[masks["kind"] != "coexp", "mean_S"]
    out["positive_control"] = (
        bool(coexp.min() > others.max()) if len(coexp) and len(others) else None
    )

    # Top-k proteins of coxnet and tabpfn_interval.
    proteins = [str(c) for c in data.proteome.X_log2.columns]
    top: list[dict[str, Any]] = []
    for mask_id in masks["mask_id"]:
        row = masks[masks["mask_id"] == mask_id].iloc[0]
        top.append(
            {
                "model": "pae_cox",
                "set": str(mask_id),
                "kind": str(row["kind"]),
                "d": int(nodes.loc[nodes["mask_id"] == mask_id, "node"].nunique()),
                "phi_seeds": float(row["phi_top20_seeds"]),
                "phi_folds": float(row["phi_top20_folds"]),
                "L_folds": len(folds),
            }
        )
    try:
        coef = pd.read_parquet(store.artifact_path("coxnet", "coef"))
        coef = coef.assign(score=coef["coef"].abs())
        for label, part in (
            ("rep 1", coef[coef["rep"] == int(block.rep)]),
            ("all 25 folds", coef),
        ):
            scores = part.assign(fold=part["rep"] * 10 + part["outer_fold"])
            phi, n_folds = protein_phi(scores, proteins, k)
            top.append(
                {
                    "model": "coxnet",
                    "set": label,
                    "kind": "proteins",
                    "d": len(proteins),
                    "phi_seeds": float("nan"),
                    "phi_folds": phi,
                    "L_folds": n_folds,
                }
            )
    except FileNotFoundError:
        out["notes"].append("coxnet coefficients not found: its Phi is missing.")
    importance_path = Path(str(cfg.paths.tables)) / "tabpfn_importance.parquet"
    if importance_path.exists():
        imp = pd.read_parquet(importance_path)
        imp = imp[imp["rep"] == int(block.rep)]
        scores = imp.assign(fold=imp["outer_fold"], score=imp["drop"])
        phi, n_folds = protein_phi(scores, proteins, k)
        top.append(
            {
                "model": "tabpfn_interval",
                "set": "rep 1",
                "kind": "proteins",
                "d": len(proteins),
                "phi_seeds": float("nan"),
                "phi_folds": phi,
                "L_folds": n_folds,
            }
        )
    else:
        out["notes"].append("tabpfn_importance.parquet not found: its Phi is missing.")
    out["top"] = pd.DataFrame(top)
    out["final_loss_lines"] = _final_loss_lines(fits, expert, folds)
    return out


def write_outputs(
    cfg: DictConfig,
    nodes: pd.DataFrame,
    fits: pd.DataFrame,
    result: Mapping[str, Any],
    params: Mapping[tuple[int, str], dict[str, Any]],
    folds: Sequence[int],
    data: Any,
    run_seconds: float,
    n_run: int,
) -> None:
    """Tables and log (aggregates only)."""
    block = cfg.stability
    outputs = block.outputs
    expert = str(block.masks.expert)
    for key in ("nodes_table", "masks_table", "top_table", "fits_table", "log"):
        ensure_dir(Path(str(outputs[key])).parent)
    nodes.to_parquet(str(outputs.nodes_table), index=False)
    masks: pd.DataFrame = result["masks"]
    masks.to_csv(str(outputs.masks_table), index=False, lineterminator="\n")
    result["top"].to_csv(str(outputs.top_table), index=False, lineterminator="\n")
    fits.to_csv(str(outputs.fits_table), index=False, lineterminator="\n")

    model_cfg = _model_cfg(cfg)
    conv = model_cfg["convergence"]
    lines = [
        "Stability and identifiability of the pathway autoencoder (H4)",
        "=" * 72,
        f"Run (UTC)        : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git SHA (HEAD)   : {_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Gate G0          : {data.gate.reason if data.gate else 'not read'}",
        f"Cohort           : {data.n} patients; proteome "
        f"{data.proteome.X_log2.shape[1]} aptamers",
        f"Data fingerprint : {data.fingerprint}",
        f"Device           : cpu; torch {torch.__version__}; workers "
        f"{int(block.n_jobs)} x {int(cfg.nested_cv.threads_per_worker)} thread(s)",
        f"Repetition       : {int(block.rep)}; outer folds {list(folds)}",
        f"Seeds            : {list(block.seeds)}",
        f"Masks            : {expert}, {int(block.n_permutations)} permuted, "
        f"{int(block.coexp_versions)} co-expression versions",
        f"Convergence      : relative change < {conv['tol']:g} over {conv['window']} "
        f"epochs, at most {conv['max_epochs']} epochs",
        f"Units run now    : {n_run} ({run_seconds:.0f} s wall); the rest from "
        "checkpoints",
        "",
        "Hyperparameters chosen for prediction (pae_cox), per fold and family:",
    ]
    for (outer, family), chosen in sorted(params.items()):
        hp = chosen["hp"]
        lines.append(
            f"    fold {outer} {family:<7} lr {hp['lr']:.2e}  "
            f"batch {hp['batch_size']}  "
            f"d_u {hp['d_u']}  l1 {hp['l1_lambda']:.2e}  l2 {hp['l2_lambda']:.2e}  "
            f"alpha {chosen['alpha']:g}"
        )
    lines += [
        "",
        "Fits (one row per mask, fold and seed in the fits table):",
        f"    {len(fits)} fits; converged {int(fits['converged'].sum())}; diverged "
        f"{int(fits['diverged'].sum())}; max |w| outside the mask "
        f"{fits['max_abs_outside_mask'].max():.1e}",
        f"    epochs (quartiles): {_quartiles(fits['n_epochs'])}",
        f"    seconds per fit (quartiles): {_quartiles(fits['seconds'])}",
        f"    collapsed-latent share > 0 in {int((fits['near_zero_share'] > 0).sum())} "
        "fits; Cox head warnings "
        f"{int(fits['head_warnings'].sum())}; Newton iterations max "
        f"{int(fits['newton_iter'].max())}",
    ]
    for kind in ("expert", "perm", "coexp"):
        part = fits[fits["kind"] == kind]
        if len(part):
            lines.append(
                f"    {kind:<7}: converged {part['converged'].mean():.1%}; epochs "
                f"median {part['n_epochs'].median():.0f}; final loss quartiles "
                f"{_quartiles(part['final_loss'])}"
            )
    lines += [
        "",
        "Final training loss per fold (mean over seeds; co-expression masks",
        "reconstruct fewer proteins, so their loss is not comparable):",
        *result["final_loss_lines"],
        "",
        "Node stability (quartiles over nodes and folds):",
    ]
    for kind in ("expert", "perm", "coexp"):
        part = nodes[nodes["kind"] == kind]
        if len(part):
            lines += [
                f"    {kind:<7} S_j     {_quartiles(part['S'])}",
                f"    {kind:<7} kappa_j {_quartiles(part['kappa'])}",
                f"    {kind:<7} h_j     {_quartiles(part['h'])}",
                f"    {kind:<7} constant activations {int(part['n_constant'].sum())}, "
                f"all-zero weights {int(part['n_zero'].sum())} (node x seed counts)",
            ]
    lines += ["", "Mask-level means (mean over nodes, then over folds):"]
    for kind in ("expert", "perm", "coexp"):
        part = masks[masks["kind"] == kind]
        if len(part):
            lines.append(
                f"    {kind:<7} ({len(part)} masks): mean S "
                f"{_quartiles(part['mean_S'])}; "
                f"mean kappa {_quartiles(part['mean_kappa'])}"
            )
    pc = result["positive_control"]
    lines.append(
        "    positive control (every co-expression version above every static "
        f"mask in mean S): {pc}"
    )
    h4 = result["h4"]
    lines += ["", "H4 (mask-level randomization test):"]
    if h4 is None:
        lines += [f"    {n}" for n in result["notes"]]
    else:
        t_perm = h4.masks.loc[h4.masks["kind"] == "perm", "T"]
        t_exp = float(h4.masks.loc[h4.masks["kind"] == "expert", "T"].iloc[0])
        lines += [
            f"    S_j = b0 + b1 log|P_j| + b2 h_j on the {h4.n_permuted} "
            "permuted masks: "
            f"b0 {h4.beta[0]:.4f}, b1 {h4.beta[1]:.4f}, b2 {h4.beta[2]:.4f}",
            f"    T(expert) {t_exp:+.5f}; T(permuted) quartiles {_quartiles(t_perm)}",
            f"    p = (1 + #{{T_perm >= T_expert}}) / {h4.n_permuted + 1} = {h4.p:.4f}",
            f"    nodes with non-finite S or h left out: {result['n_nonfinite_nodes']}",
        ]
    lines += ["", f"Top-{int(block.top_k)} stability (Nogueira's Phi):"]
    top = result["top"]
    for model in ("pae_cox", "coxnet", "tabpfn_interval"):
        part = top[top["model"] == model]
        if part.empty:
            continue
        if model == "pae_cox":
            for kind in ("expert", "perm", "coexp"):
                sub = part[part["kind"] == kind]
                if len(sub):
                    lines.append(
                        f"    pae_cox {kind:<7}: across seeds "
                        f"{_quartiles(sub['phi_seeds'])}; across folds "
                        f"{_quartiles(sub['phi_folds'])} (d = {int(sub['d'].iloc[0])})"
                    )
        else:
            for _, r in part.iterrows():
                lines.append(
                    f"    {model} ({r['set']}, L = {int(r['L_folds'])}, "
                    f"d = {int(r['d'])}): "
                    f"across folds {float(r['phi_folds']):.3f}"
                )
    for note in result["notes"]:
        if h4 is not None or "H4" not in note:
            lines.append(f"    note: {note}")
    Path(str(outputs.log)).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


@hydra.main(config_path="../configs", config_name="stability", version_base=None)
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run_stability(cfg)


if __name__ == "__main__":
    main()
