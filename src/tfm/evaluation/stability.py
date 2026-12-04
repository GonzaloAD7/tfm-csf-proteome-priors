"""Stability and identifiability of the pathway autoencoder's nodes.

The preregistered stability analysis (H4). For one mask and one outer fold of
repetition 1, the pathway autoencoder is trained to convergence
(:func:`train_to_convergence`) on the whole outer train fold with S = 10 model
seeds and the hyperparameters chosen for prediction. Then, per pathway node j
(dense-block nodes excluded):

* **activation stability** S_j: mean |corr| of the node's test activations
  over the S(S − 1)/2 seed pairs (:func:`activation_stability`);
* **weight stability** κ_j: mean |cosine| of its input weights, restricted to
  its own proteins, over the same pairs (:func:`weight_stability`);
* the node's importance in each seed: |β| of the Cox ridge head on the
  train-standardized latents, at the α chosen for prediction; the top 20 per
  seed feed Nogueira's Φ̂ (:func:`nogueira_stability`).

Both measures take absolute values because a node's sign is not identified
(the decoder's unit-norm columns remove the scale only). A node whose
activation is constant, or whose input weights are all zero, in a seed
agrees with nothing: each of its pairs counts as 0 (counted and logged).

**H4** (:func:`h4_test`): with S_j and the coherence h_j averaged over the
folds, S_j = β₀ + β₁ log|P_j| + β₂ h_j + ε is fitted by least squares on the
nodes of every permuted mask except the one evaluated; T(m) is the mean
residual of m's nodes, and p = (1 + #{permuted m with T(m) ≥ T(expert)}) /
(R + 1) (:func:`mask_level_p`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import nn

from tfm.models.baselines import fit_cox_ridge
from tfm.training.representations import (
    ConvergenceSettings,
    init_generator,
    train_to_convergence,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

#: Model seeds of the stability fits (S = 10 per mask).
STABILITY_SEEDS: tuple[int, ...] = tuple(range(10))
#: Size of the "most important" sets compared by Nogueira's Φ̂.
TOP_K: int = 20
#: Latent variance below which a coordinate counts as collapsed (as in the
#: prediction arms).
NEAR_ZERO_VARIANCE: float = 0.01
#: Bump whenever a computation of this module changes (checkpoint identity).
STABILITY_VERSION: int = 1

#: Columns of the H4 node frame (:func:`h4_test`).
H4_NODE_COLUMNS: tuple[str, ...] = ("mask_id", "kind", "S", "log_size", "h")


# -----------------------------------------------------------------------------
# Node stability.
# -----------------------------------------------------------------------------


def _pairs(n: int) -> list[tuple[int, int]]:
    return [(a, b) for a in range(n) for b in range(a + 1, n)]


def activation_stability(activations: npt.ArrayLike) -> tuple[FloatArray, IntArray]:
    """S_j: mean |Pearson correlation| of each node's activations over seed pairs.

    Args:
        activations: ``(S, n, K)``: seeds × test patients × nodes.

    Returns:
        ``(S_j, n_constant)``: ``(K,)`` stabilities in [0, 1] and, per node,
        the number of seeds in which its activation is constant (each pair
        with such a seed counts as 0).

    Raises:
        ValueError: With fewer than 2 seeds or 2 patients, or a non-finite value.
    """
    A = np.asarray(activations, dtype=np.float64)
    if A.ndim != 3 or A.shape[0] < 2 or A.shape[1] < 2:
        raise ValueError("activations must be (S >= 2, n >= 2, K).")
    if not np.isfinite(A).all():
        raise ValueError("activations must be finite.")
    centered = A - A.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.sum(centered**2, axis=1))  # (S, K)
    scale = np.maximum(np.abs(A).max(axis=1), 1.0)
    constant = norms <= 1e-12 * scale * math.sqrt(A.shape[1])
    safe = np.where(constant, 1.0, norms)
    unit = np.where(constant[:, None, :], 0.0, centered / safe[:, None, :])
    total = np.zeros(A.shape[2], dtype=np.float64)
    pairs = _pairs(A.shape[0])
    for a, b in pairs:
        total += np.abs(np.sum(unit[a] * unit[b], axis=0))
    stab = np.clip(total / len(pairs), 0.0, 1.0)
    return stab, constant.sum(axis=0).astype(np.int64)


def weight_stability(
    weights: npt.ArrayLike, node: npt.ArrayLike, n_nodes: int
) -> tuple[FloatArray, IntArray]:
    """κ_j: mean |cosine| of each node's input weights over seed pairs.

    Args:
        weights: ``(S, C)``: per seed, the encoder's weight of each connection
            (one mask, so the connections are the same in every seed).
        node: ``(C,)`` node index of each connection.
        n_nodes: K.

    Returns:
        ``(κ_j, n_zero)``: ``(K,)`` stabilities in [0, 1] and, per node, the
        number of seeds whose weights are all zero (their pairs count as 0).

    Raises:
        ValueError: On shapes that do not match or non-finite weights.
    """
    W = np.asarray(weights, dtype=np.float64)
    idx = np.asarray(node, dtype=np.int64)
    if W.ndim != 2 or W.shape[0] < 2 or idx.shape != (W.shape[1],):
        raise ValueError("weights must be (S >= 2, C) and node (C,).")
    if not np.isfinite(W).all():
        raise ValueError("weights must be finite.")
    if idx.size and (idx.min() < 0 or idx.max() >= n_nodes):
        raise ValueError("node indices outside [0, n_nodes).")
    sq = np.stack(
        [np.bincount(idx, W[s] ** 2, minlength=n_nodes) for s in range(W.shape[0])]
    )
    zero = sq <= 0.0
    total = np.zeros(n_nodes, dtype=np.float64)
    pairs = _pairs(W.shape[0])
    for a, b in pairs:
        dot = np.bincount(idx, W[a] * W[b], minlength=n_nodes)
        denom = np.sqrt(sq[a] * sq[b])
        safe = np.where(denom > 0, denom, 1.0)
        total += np.where(denom > 0, np.abs(dot) / safe, 0.0)
    stab = np.clip(total / len(pairs), 0.0, 1.0)
    return stab, zero.sum(axis=0).astype(np.int64)


# -----------------------------------------------------------------------------
# Stability of the most important variables (Nogueira et al. 2018).
# -----------------------------------------------------------------------------


def top_k_matrix(scores: npt.ArrayLike, k: int = TOP_K) -> BoolArray:
    """Selection matrix of the ``k`` largest **positive** scores of each run.

    Ties go to the earlier variable. A run with fewer than ``k`` positive
    scores selects only those (e.g. a lasso fold with few non-zero
    coefficients), so the set sizes may differ between runs.

    Args:
        scores: ``(L, d)`` importance of every variable in every run (NaN
            counts as not selected).
        k: Set size.

    Returns:
        ``(L, d)`` boolean matrix.
    """
    X = np.asarray(scores, dtype=np.float64)
    if X.ndim != 2 or k < 1:
        raise ValueError("scores must be (L, d) and k >= 1.")
    clean = np.where(np.isfinite(X), X, -np.inf)
    out = np.zeros(X.shape, dtype=bool)
    for row in range(X.shape[0]):
        order = np.argsort(-clean[row], kind="stable")[:k]
        order = order[clean[row, order] > 0]
        out[row, order] = True
    return out


def nogueira_stability(selection: npt.ArrayLike) -> float:
    """Nogueira et al.'s (2018) chance-corrected stability Φ̂ of feature sets.

    Φ̂ = 1 − mean_f s_f² / [(k̄/d)(1 − k̄/d)], with s_f² = L/(L − 1) p̂_f(1 − p̂_f),
    p̂_f the share of runs selecting variable f and k̄ the mean set size.
    Identical sets give 1; independent random sets give about 0.

    Args:
        selection: ``(L, d)`` boolean matrix, L >= 2 runs over d variables.

    Returns:
        Φ̂ (NaN if k̄ is 0 or d).
    """
    Z = np.asarray(selection, dtype=bool)
    if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] < 1:
        raise ValueError("selection must be (L >= 2, d >= 1).")
    L, d = Z.shape
    p = Z.mean(axis=0)
    k_bar = float(Z.sum(axis=1).mean())
    denom = (k_bar / d) * (1.0 - k_bar / d)
    if denom <= 0:
        return math.nan
    s2 = L / (L - 1) * p * (1.0 - p)
    return float(1.0 - s2.mean() / denom)


# -----------------------------------------------------------------------------
# H4: the mask-level randomization test.
# -----------------------------------------------------------------------------


def mask_level_p(t_expert: float, t_permuted: npt.ArrayLike) -> float:
    """p = (1 + #{permuted with T ≥ T(expert)}) / (R + 1)."""
    t = np.asarray(t_permuted, dtype=np.float64)
    finite = bool(np.isfinite(t).all()) and math.isfinite(t_expert)
    if t.ndim != 1 or t.size == 0 or not finite:
        raise ValueError("Need finite T values for the expert and >= 1 permuted mask.")
    return float((1 + int(np.sum(t >= t_expert))) / (t.size + 1))


@dataclass
class H4Result:
    """Result of :func:`h4_test`.

    Attributes:
        masks: One row per mask: ``mask_id``, ``kind``, ``n_nodes``,
            ``mean_S``, ``mean_h``, ``mean_log_size``, ``T`` (mean residual
            under the model fitted without that mask), ``p_self`` (the mask's
            own rank among the other permuted masks, descriptive).
        p: The H4 p-value of the expert mask.
        beta: ``(β₀, β₁, β₂)`` fitted on the nodes of every permuted mask.
        n_permuted: R.
    """

    masks: pd.DataFrame
    p: float
    beta: tuple[float, float, float]
    n_permuted: int
    extra: dict[str, Any] = field(default_factory=dict)


def _design(frame: pd.DataFrame) -> tuple[FloatArray, FloatArray]:
    X = np.column_stack(
        [
            np.ones(len(frame)),
            frame["log_size"].to_numpy(dtype=np.float64),
            frame["h"].to_numpy(dtype=np.float64),
        ]
    )
    return X, frame["S"].to_numpy(dtype=np.float64)


def h4_test(nodes: pd.DataFrame, expert: str) -> H4Result:
    """The mask-level test of H4.

    Args:
        nodes: One row per node of the expert and the permuted masks, columns
            :data:`H4_NODE_COLUMNS` (``kind`` is ``expert`` or ``perm``; S and
            h already averaged over the folds; ``log_size`` = log|P_j|).
        expert: The expert mask's id.

    Returns:
        :class:`H4Result`.

    Raises:
        ValueError: Without the expert mask, with fewer than 2 permuted masks,
            or with non-finite values.
    """
    missing = set(H4_NODE_COLUMNS) - set(nodes.columns)
    if missing:
        raise ValueError(f"nodes lacks columns {sorted(missing)}.")
    frame = nodes.loc[:, list(H4_NODE_COLUMNS)].copy()
    if not np.isfinite(frame[["S", "log_size", "h"]].to_numpy(dtype=np.float64)).all():
        raise ValueError("S, log_size and h must be finite.")
    perm_ids = sorted(frame.loc[frame["kind"] == "perm", "mask_id"].unique())
    if expert not in set(frame["mask_id"]) or len(perm_ids) < 2:
        raise ValueError("h4_test needs the expert mask and >= 2 permuted masks.")
    # Sufficient statistics per permuted mask: leave-one-out fits are exact.
    xtx: dict[str, FloatArray] = {}
    xty: dict[str, FloatArray] = {}
    for mask_id, group in frame[frame["kind"] == "perm"].groupby("mask_id", sort=True):
        X, y = _design(group)
        xtx[str(mask_id)] = X.T @ X
        xty[str(mask_id)] = X.T @ y
    total_xtx = np.sum(list(xtx.values()), axis=0)
    total_xty = np.sum(list(xty.values()), axis=0)
    beta_all = np.linalg.solve(total_xtx, total_xty)

    rows: list[dict[str, Any]] = []
    for mask_id in [expert, *perm_ids]:
        group = frame[frame["mask_id"] == mask_id]
        X, y = _design(group)
        if mask_id == expert:
            beta = beta_all
        else:
            beta = np.linalg.solve(total_xtx - xtx[mask_id], total_xty - xty[mask_id])
        rows.append(
            {
                "mask_id": mask_id,
                "kind": "expert" if mask_id == expert else "perm",
                "n_nodes": int(len(group)),
                "mean_S": float(y.mean()),
                "mean_h": float(group["h"].mean()),
                "mean_log_size": float(group["log_size"].mean()),
                "T": float(np.mean(y - X @ beta)),
            }
        )
    masks = pd.DataFrame(rows)
    t_perm = masks.loc[masks["kind"] == "perm", "T"].to_numpy(dtype=np.float64)
    t_expert = float(masks.loc[masks["kind"] == "expert", "T"].iloc[0])
    perm_names = masks.loc[masks["kind"] == "perm", "mask_id"].to_numpy()
    p_self = []
    for mask_id, t_mask in zip(masks["mask_id"], masks["T"], strict=True):
        others = t_perm[perm_names != mask_id]
        p_self.append(mask_level_p(float(t_mask), others))
    masks["p_self"] = p_self
    return H4Result(
        masks=masks,
        p=mask_level_p(t_expert, t_perm),
        beta=(float(beta_all[0]), float(beta_all[1]), float(beta_all[2])),
        n_permuted=len(perm_ids),
    )


# -----------------------------------------------------------------------------
# One unit: one mask, one outer fold, every seed.
# -----------------------------------------------------------------------------


@dataclass
class StabilityUnit:
    """What one (mask, outer fold) unit leaves for the analysis.

    Attributes:
        S: ``(K,)`` activation stability (NaN if fewer than 2 seeds converged
            to finite weights).
        kappa: ``(K,)`` weight stability.
        n_constant: ``(K,)`` seeds with a constant test activation.
        n_zero: ``(K,)`` seeds with all-zero input weights.
        abs_beta: ``(S, K)`` |β| of the pathway nodes in the Cox head of each
            seed (NaN for a diverged seed).
        fits: One dict per seed (final loss, convergence, epochs, time, the
            weights-outside-the-mask check, the head's Newton iterations and
            warnings).
        n_latent: K + d_u.
    """

    S: FloatArray
    kappa: FloatArray
    n_constant: IntArray
    n_zero: IntArray
    abs_beta: FloatArray
    fits: list[dict[str, Any]]
    n_latent: int


def fit_stability_unit(
    build: Callable[[torch.Generator], nn.Module],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    event: npt.ArrayLike,
    time: npt.ArrayLike,
    *,
    alpha: float,
    seeds: Sequence[int],
    settings: ConvergenceSettings,
    near_zero: float = NEAR_ZERO_VARIANCE,
) -> StabilityUnit:
    """Train one mask's autoencoder to convergence with every seed and measure.

    Args:
        build: Builds the (pathway) autoencoder from an initialization
            generator (:func:`init_generator` of each seed).
        X_train: The whole outer train fold (fold pipeline, float32).
        X_test: The outer test fold (only its activations are used).
        event: Train events (the Cox head).
        time: Train times in days (the Cox head).
        alpha: The Cox head's ridge strength chosen for prediction.
        seeds: Model seeds (10).
        settings: Learning rate, batch size and convergence rule.
        near_zero: Collapsed-latent threshold (logged per fit).

    Returns:
        :class:`StabilityUnit`.
    """
    if len(seeds) < 2:
        raise ValueError("Stability needs at least 2 seeds.")
    acts: list[FloatArray] = []
    weights: list[FloatArray] = []
    betas: list[FloatArray] = []
    fits: list[dict[str, Any]] = []
    node: IntArray | None = None
    n_nodes = 0
    n_latent = 0
    for seed in seeds:
        model: Any = build(init_generator(int(seed)))
        n_nodes = int(model.n_nodes)
        n_latent = int(model.n_latent)
        report = train_to_convergence(model, X_train, seed=int(seed), settings=settings)
        row: dict[str, Any] = {"seed": int(seed), **report.summary()}
        row["max_abs_outside_mask"] = float(model.max_abs_outside_mask())
        variance = np.asarray(report.latent_variance, dtype=np.float64)
        row["near_zero_share"] = (
            float(np.mean(variance < near_zero)) if variance.size else math.nan
        )
        beta = np.full(n_nodes, np.nan)
        row["newton_iter"] = -1
        row["head_warnings"] = 0
        if not report.diverged:
            test_latents = np.asarray(model.latents(X_test), dtype=np.float64)
            train_latents = np.asarray(model.latents(X_train), dtype=np.float64)
            if np.isfinite(test_latents).all() and np.isfinite(train_latents).all():
                acts.append(test_latents[:, :n_nodes])
                encoder = model.encoder
                with torch.no_grad():
                    vector = encoder.connection_weights().detach().cpu().double()
                weights.append(vector.numpy())
                node = encoder.connection_node.detach().cpu().numpy().astype(np.int64)
                head = fit_cox_ridge(train_latents, event, time, float(alpha))
                beta = np.abs(np.asarray(head.coef, dtype=np.float64)[:n_nodes])
                row["newton_iter"] = int(head.n_iter)
                row["head_warnings"] = int(sum(head.warnings.counts.values()))
        row["finite"] = bool(np.isfinite(beta).all())
        betas.append(beta)
        fits.append(row)
    if len(acts) >= 2 and node is not None:
        S, n_constant = activation_stability(np.stack(acts))
        kappa, n_zero = weight_stability(np.stack(weights), node, n_nodes)
    else:
        S = np.full(n_nodes, np.nan)
        kappa = np.full(n_nodes, np.nan)
        n_constant = np.zeros(n_nodes, dtype=np.int64)
        n_zero = np.zeros(n_nodes, dtype=np.int64)
    return StabilityUnit(
        S=S,
        kappa=kappa,
        n_constant=n_constant,
        n_zero=n_zero,
        abs_beta=np.stack(betas),
        fits=fits,
        n_latent=n_latent,
    )


# -----------------------------------------------------------------------------
# Units of the real analysis: masks, checkpoints and the worker.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class StabilityTask:
    """One (mask, outer fold) unit of the stability run.

    Attributes:
        mask_id: ``expert_tau1``, ``perm_sNNNN`` or ``coexp_vNN``.
        family: ``expert``, ``perm`` or ``coexp``.
        rep: Repetition (1).
        outer: Outer fold.
        hp: Hyperparameters chosen for prediction in this fold and family
            (``lr``, ``batch_size``, ``d_u``, ``l1_lambda``, ``l2_lambda``).
        alpha: The Cox head's α chosen for prediction.
        seeds: Model seeds.
        key: Identity of the unit (:func:`unit_key`).
        path: Checkpoint file.
        model_cfg: The pathway autoencoder's config (plain dict).
        masks: Where the masks are (``PaeMaskSettings`` as a dict).
        base_seed: Global seed (co-expression masks).
        threads: Torch threads of the worker.
    """

    mask_id: str
    family: str
    rep: int
    outer: int
    hp: dict[str, Any]
    alpha: float
    seeds: tuple[int, ...]
    key: str
    path: str
    model_cfg: dict[str, Any]
    masks: dict[str, Any]
    base_seed: int
    threads: int


def unit_key(payload: dict[str, Any]) -> str:
    """sha256 of the JSON of everything that changes a unit's result."""
    import hashlib
    import json

    text = json.dumps(
        {"stability_version": STABILITY_VERSION, **payload}, sort_keys=True
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_unit(
    path: str,
    unit: StabilityUnit,
    *,
    coherence: FloatArray,
    sizes: IntArray,
    key: str,
    meta: dict[str, Any],
) -> None:
    """Write a unit's checkpoint atomically (``.npz``, no pickle)."""
    import json
    import os
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + ".tmp.npz")
    np.savez(
        tmp,
        S=unit.S,
        kappa=unit.kappa,
        h=np.asarray(coherence, dtype=np.float64),
        size=np.asarray(sizes, dtype=np.int64),
        n_constant=unit.n_constant,
        n_zero=unit.n_zero,
        abs_beta=unit.abs_beta,
        fits=np.array(json.dumps(unit.fits)),
        meta=np.array(json.dumps({**meta, "n_latent": unit.n_latent})),
        key=np.array(key),
    )
    os.replace(tmp, target)


def load_unit(path: str, key: str | None = None) -> dict[str, Any] | None:
    """A unit's checkpoint, or ``None`` if absent or written with another key."""
    import json
    from pathlib import Path

    if not Path(path).exists():
        return None
    with np.load(path, allow_pickle=False) as npz:
        if key is not None and str(npz["key"]) != key:
            return None
        out: dict[str, Any] = {
            name: np.asarray(npz[name])
            for name in ("S", "kappa", "h", "size", "n_constant", "n_zero", "abs_beta")
        }
        out["fits"] = json.loads(str(npz["fits"]))
        out["meta"] = json.loads(str(npz["meta"]))
        out["key"] = str(npz["key"])
    return out


_ARMS: dict[str, Any] = {}


def _arm_for(task: StabilityTask) -> Any:
    """The ``pae_cox`` arm object used only to read masks (cached per process)."""
    import json

    from tfm.models.representation_arms import (
        PaeMaskSettings,
        PathwayAeCoxArm,
        RepresentationArmSettings,
    )

    cache = json.dumps([task.masks, task.base_seed], sort_keys=True)
    arm = _ARMS.get(cache)
    if arm is None:
        cfg = dict(task.model_cfg)
        cfg.setdefault("search_space", {})
        masks = PaeMaskSettings(
            masks_dir=str(task.masks["masks_dir"]),
            expert=str(task.masks["expert"]),
            coexp_dir=task.masks.get("coexp_dir"),
            coexp_on_miss=str(task.masks.get("coexp_on_miss", "raise")),
        )
        arm = PathwayAeCoxArm(
            cfg, masks, RepresentationArmSettings(base_seed=int(task.base_seed))
        )
        _ARMS[cache] = arm
    return arm


def task_mask(task: StabilityTask, train: Any) -> Any:
    """The full-height boolean mask of the task (co-expression: of the fold)."""
    arm = _arm_for(task)
    if task.family == "coexp":
        version = int(task.mask_id.split("_v")[-1])
        return arm.coexp_mask(train, version)
    return arm.static_mask(task.mask_id)


def run_stability_task(task: StabilityTask, train: Any, test: Any) -> dict[str, Any]:
    """Fit one unit, compute its coherences and write its checkpoint.

    Args:
        task: The unit.
        train: The outer train fold (``FoldData``, with outcomes).
        test: The outer test fold (only its proteome is used).

    Returns:
        A short summary (mask, fold, seconds, convergence counts).
    """
    import time as _time

    from tfm.evaluation.dominant_axis import node_coherence
    from tfm.models.pathway_ae import PathwayAutoencoder

    t0 = _time.perf_counter()
    torch.set_num_threads(int(task.threads))
    arm = _arm_for(task)
    mask = task_mask(task, train)
    hp = task.hp
    model_cfg = task.model_cfg

    def build(generator: torch.Generator) -> nn.Module:
        return PathwayAutoencoder.from_config(
            model_cfg,
            mask,
            arm.unassigned,
            d_u=int(hp["d_u"]),
            l1_lambda=float(hp["l1_lambda"]),
            l2_lambda=float(hp["l2_lambda"]),
            generator=generator,
        )

    settings = ConvergenceSettings.from_config(
        model_cfg, lr=float(hp["lr"]), batch_size=int(hp["batch_size"])
    )
    unit = fit_stability_unit(
        build,
        train.X,
        test.X,
        train.event,
        train.time,
        alpha=float(task.alpha),
        seeds=task.seeds,
        settings=settings,
    )
    X = np.asarray(train.X.to_numpy(), dtype=np.float64)
    coherence = node_coherence(X, mask)
    sizes = np.asarray(mask.sum(axis=0)).ravel().astype(np.int64)
    seconds = _time.perf_counter() - t0
    meta = {
        "mask_id": task.mask_id,
        "family": task.family,
        "rep": int(task.rep),
        "outer": int(task.outer),
        "hp": dict(hp),
        "alpha": float(task.alpha),
        "seconds": seconds,
        "threads": int(torch.get_num_threads()),
    }
    save_unit(
        task.path, unit, coherence=coherence, sizes=sizes, key=task.key, meta=meta
    )
    return {
        "mask_id": task.mask_id,
        "outer": int(task.outer),
        "seconds": seconds,
        "n_converged": int(sum(bool(f["converged"]) for f in unit.fits)),
        "n_diverged": int(sum(bool(f["diverged"]) for f in unit.fits)),
        "max_abs_outside_mask": float(
            max(float(f["max_abs_outside_mask"]) for f in unit.fits)
        ),
    }
