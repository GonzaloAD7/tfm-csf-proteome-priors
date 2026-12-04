"""Result figures of the thesis.

Draws, from the tables of the stability analysis, the primary and secondary
contrasts and the secondary metrics, and the runner's per-fold tables
(nothing is fitted):

* ``stage7_forest_v1.pdf`` — every Δ with its 90% and 95% intervals of the
  corrected t and the ±0.03 and ±0.02 margins;
* ``stage7_randomization_v1.pdf`` — the randomization distributions of the
  mask (Pathway-AE, 30 masks; PC1 per pathway, 999) with the expert value;
* ``stage7_stability_v1.pdf`` — S_j of the expert, permuted and
  co-expression nodes, and the distribution of T with the expert value;
* ``stage7_cw_arms_v1.pdf`` — C_w by arm with the corrected-t interval of
  its mean per-fold C (table ``cw_arms_ci.csv`` and ``.tex``);
* ``stage7_calibration_v1.pdf`` — calibration at 1,095 days, groups of
  predicted risk against Kaplan–Meier.

It needs Gate G0 (proteomic outcome results). Before drawing it checks every
store it reads (fold table = predictions), that the recomputed randomization
tests equal those of the primary contrasts and that each arm's C_w equals
the one of the secondary-metrics table. Aggregates only.

Usage::

    python scripts/10_results_figures.py
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import matplotlib

matplotlib.use("Agg")  # noqa: E402 — headless backend before pyplot import.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from tfm.evaluation.report_figures import (  # noqa: E402
    arm_interval,
    calibration_by_bin,
    forest_rows,
    randomization_values,
)
from tfm.training.nested_cv import (  # noqa: E402
    G0NotPassedError,
    g0_gate,
    load_cohort_data,
    read_fold_table,
    store_from_config,
    verify_store,
)
from tfm.utils.io import ensure_dir  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

_WIDTH_IN = 5.9  # text width of the thesis (A4, 3 cm margins)
_EXPERT = "#2a78d6"
_PERM = "#eb6834"
_OTHER = "#898781"
_DARK = "#52514e"
_INK = "#0b0b0b"
_BAND = "#c3c2b7"
_GRID = "#e1e0d9"
_SHADE = "#f1f0ea"
_FONT = 7.5

#: Display names of the arms (as in the contrast and metric tables).
ARM_ES: dict[str, str] = {
    "clinical_light": "Clínico ligero",
    "clinical_full": "Clínico completo",
    "clinical_csf": "Clínico + LCR",
    "coxnet": "Cox con red elástica",
    "pca_cox": "PCA + Cox",
    "pc1_cox": "PC1 por pathway + Cox",
    "pae_cox": "Pathway-AE + Cox",
    "vae_cox": "VAE + Cox",
    "logit_interval": "Logística por intervalos",
    "hgb_interval": "HGB por intervalos",
    "tabpfn_interval": "TabPFN por intervalos",
}
_MASK_ES = {"expert_tau1": "experta", "permuted": "permutadas", "coexp": "co-expresión"}
_GROUP_COLOR = {
    "expert": _EXPERT,
    "permuted": _PERM,
    "coexp": _DARK,
    "clinical": _OTHER,
    "none": _OTHER,
    "interval": _OTHER,
    "pretrained": _DARK,
}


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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dec(x: float, decimals: int, sign: bool = False) -> str:
    text = f"{x:+.{decimals}f}" if sign else f"{x:.{decimals}f}"
    return text.replace("-", "−").replace(".", ",")


def _comma(decimals: int) -> FuncFormatter:
    return FuncFormatter(lambda v, _pos: _dec(v, decimals))


def _style(ax: Any, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_BAND)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=_DARK, labelsize=6.8, length=3, width=0.6)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _title(ax: Any, text: str) -> None:
    ax.set_title(text, loc="left", color=_INK, fontsize=_FONT)


def _save(fig: Any, path: Path, preview: Path | None) -> None:
    ensure_dir(path.parent)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    if preview is not None:
        ensure_dir(preview)
        fig.savefig(preview / f"{path.stem}.png", dpi=200)
    plt.close(fig)


def _setup() -> None:
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": _FONT, "axes.unicode_minus": True}
    )


def resolve_masks(value: Any, *, n_permutations: int, n_coexp: int) -> tuple[str, ...]:
    """``"permuted"`` / ``"coexp"`` / a one-element list → mask ids."""
    if isinstance(value, str):
        if value == "permuted":
            return tuple(f"perm_s{r:04d}" for r in range(1, n_permutations + 1))
        if value == "coexp":
            return tuple(f"coexp_v{v:02d}" for v in range(1, n_coexp + 1))
        raise ValueError(f"Unknown mask list {value!r}.")
    return tuple(str(v) for v in value)


def mask_label(value: Any) -> str:
    """Label of a mask entry: ``none``, ``expert_tau1``, ``permuted``, ``coexp``."""
    return value if isinstance(value, str) else str(list(value)[0])


def arm_name(arm: str, label: str) -> str:
    """Spanish display name of an arm row."""
    base = ARM_ES.get(arm, arm)
    return base if label == "none" else f"{base} ({_MASK_ES.get(label, label)})"


# -----------------------------------------------------------------------------
# Figures.
# -----------------------------------------------------------------------------


def draw_forest(
    rows: pd.DataFrame, margins: Sequence[float], path: Path, preview: Path | None
) -> None:
    """Forest plot of the Δ with the margins."""
    _setup()
    n = len(rows)
    fig, (ax, ax_t) = plt.subplots(
        1,
        2,
        figsize=(_WIDTH_IN, 0.42 * n + 0.9),
        sharey=True,
        gridspec_kw={"width_ratios": [3.0, 1.0]},
        constrained_layout=True,
    )
    ax_t.axis("off")
    ax_t.set_xlim(0, 1)
    m_wide, m_narrow = max(margins), min(margins)
    ax.axvspan(-m_narrow, m_narrow, color=_SHADE, zorder=0)
    for m, style in ((m_wide, (0, (4, 2))), (m_narrow, (0, (1, 1.5)))):
        for sign in (-1, 1):
            ax.axvline(sign * m, color=_OTHER, linewidth=0.8, linestyle=style, zorder=1)
    ax.axvline(0.0, color=_INK, linewidth=0.8, zorder=1)
    for i, row in enumerate(rows.itertuples(index=False)):
        y = n - 1 - i
        color = {"decides": _EXPERT, "reference": _EXPERT, "secondary": _DARK}.get(
            str(row.role), _OTHER
        )
        ax.plot([row.ci95_low, row.ci95_high], [y, y], color=color, linewidth=1.0)
        ax.plot([row.ci90_low, row.ci90_high], [y, y], color=color, linewidth=3.2)
        ax.plot(
            [row.d_bar],
            [y],
            marker="o",
            color="white",
            markersize=5.5,
            markeredgecolor=color,
            markeredgewidth=1.4,
        )
        ax_t.text(
            0.0,
            y,
            f"{_dec(row.d_bar, 3, sign=True)}  [{_dec(row.ci90_low, 3)}; "
            f"{_dec(row.ci90_high, 3)}]",
            va="center",
            ha="left",
            fontsize=6.6,
            color=_DARK,
        )
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(rows["label"])[::-1], fontsize=6.8)
    ax.set_xlim(-0.06, 0.06)
    ax.set_ylim(-0.7, n - 0.3)
    ax.xaxis.set_major_formatter(_comma(2))
    ax.set_xlabel(
        "Diferencia de índice C por partición (media de 25); barra gruesa: IC 90 %; "
        "fina: IC 95 %",
        fontsize=6.8,
    )
    ax_t.text(0.0, n - 0.35, "$\\bar d$  [IC 90 %]", fontsize=6.6, color=_DARK)
    _style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _save(fig, path, preview)


def draw_randomization(
    panels: Sequence[Mapping[str, Any]], path: Path, preview: Path | None
) -> None:
    """Control masks' statistic with the expert value marked."""
    _setup()
    fig, axes = plt.subplots(
        1, len(panels), figsize=(_WIDTH_IN, 2.3), constrained_layout=True
    )
    for k, (ax, panel) in enumerate(zip(np.atleast_1d(axes), panels, strict=True)):
        result = panel["result"]
        controls = result.stats_control
        bins = 12 if controls.size <= 50 else 40
        ax.hist(
            controls,
            bins=bins,
            color=_PERM,
            alpha=0.75,
            edgecolor="white",
            linewidth=0.4,
        )
        ax.axvline(result.stat_expert, color=_EXPERT, linewidth=1.6)
        top = ax.get_ylim()[1]
        ax.text(
            result.stat_expert,
            top * 0.97,
            f" experta {_dec(result.stat_expert, 3)}\n"
            f" {result.n_at_or_above} de {result.n_controls} ≥\n"
            f" p = {_dec(result.p, 3)}",
            va="top",
            ha="left",
            fontsize=6.4,
            color=_EXPERT,
        )
        _title(ax, f"({'ab'[k]}) {panel['title']}")
        ax.set_xlabel("$C_w$ de cada máscara permutada", fontsize=6.8)
        ax.set_ylabel("Máscaras", fontsize=6.8)
        ax.xaxis.set_major_formatter(_comma(3))
        _style(ax, grid_axis="y")
    _save(fig, path, preview)


def _ecdf(ax: Any, values: np.ndarray, **kwargs: Any) -> None:
    x = np.sort(values)
    y = np.arange(1, x.size + 1) / x.size
    ax.step(x, y, where="post", **kwargs)


def draw_stability(
    nodes: pd.DataFrame,
    masks: pd.DataFrame,
    path: Path,
    preview: Path | None,
) -> dict[str, Any]:
    """S_j by mask family and the distribution of T; returns the numbers drawn."""
    _setup()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(_WIDTH_IN, 2.4), constrained_layout=True
    )
    numbers: dict[str, Any] = {}
    for kind, color, label in (
        ("expert", _EXPERT, "experta"),
        ("perm", _PERM, "99 permutadas"),
        ("coexp", _DARK, "10 de co-expresión"),
    ):
        s = nodes.loc[nodes["kind"] == kind, "S"].to_numpy(dtype=np.float64)
        s = s[np.isfinite(s)]
        numbers[f"S_median_{kind}"] = float(np.median(s))
        numbers[f"S_n_{kind}"] = int(s.size)
        _ecdf(
            ax_a,
            s,
            color=color,
            linewidth=1.3,
            label=f"{label} (mediana {_dec(float(np.median(s)), 2)})",
        )
    _title(ax_a, "(a) Estabilidad de la activación de cada nodo")
    ax_a.set_xlabel("$S_j$ (|correlación| media entre semillas)", fontsize=6.8)
    ax_a.set_ylabel("Proporción de nodos", fontsize=6.8)
    ax_a.set_xlim(0, 1)
    ax_a.xaxis.set_major_formatter(_comma(1))
    ax_a.yaxis.set_major_formatter(_comma(1))
    ax_a.legend(frameon=False, fontsize=6.2, loc="upper left")
    _style(ax_a, grid_axis="both")

    perm = masks[masks["kind"] == "perm"]
    expert = masks[masks["kind"] == "expert"].iloc[0]
    t_perm = perm["T"].to_numpy(dtype=np.float64)
    ax_b.hist(
        t_perm, bins=20, color=_PERM, alpha=0.75, edgecolor="white", linewidth=0.4
    )
    ax_b.axvline(float(expert["T"]), color=_EXPERT, linewidth=1.6)
    n_above = int((t_perm >= float(expert["T"])).sum())
    top = ax_b.get_ylim()[1]
    ax_b.text(
        float(expert["T"]),
        top * 0.97,
        f" experta {_dec(float(expert['T']), 4)}\n"
        f" {n_above} de {t_perm.size} ≥\n p = {_dec(float(expert['p_h4']), 2)}",
        va="top",
        ha="left",
        fontsize=6.4,
        color=_EXPERT,
    )
    _title(ax_b, "(b) Residuo medio $T$ tras tamaño y coherencia")
    ax_b.set_xlabel("$T$ de cada máscara permutada", fontsize=6.8)
    ax_b.set_ylabel("Máscaras", fontsize=6.8)
    ax_b.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_b.xaxis.set_major_formatter(_comma(3))
    _style(ax_b, grid_axis="y")
    _save(fig, path, preview)
    numbers.update(
        {
            "T_expert": float(expert["T"]),
            "T_n_at_or_above": n_above,
            "T_n_perm": int(t_perm.size),
            "p_h4": float(expert["p_h4"]),
        }
    )
    return numbers


def draw_cw_arms(
    table: pd.DataFrame, reference: float, path: Path, preview: Path | None
) -> None:
    """C_w of each arm with the corrected-t interval of its mean per-fold C."""
    _setup()
    n = len(table)
    fig, (ax, ax_t) = plt.subplots(
        1,
        2,
        figsize=(_WIDTH_IN, 0.27 * n + 0.8),
        sharey=True,
        gridspec_kw={"width_ratios": [6.0, 0.6]},
        constrained_layout=True,
    )
    ax_t.axis("off")
    ax_t.set_xlim(0, 1)
    ax.axvline(reference, color=_OTHER, linewidth=0.8, linestyle=(0, (4, 2)))
    ax.axvline(0.5, color=_BAND, linewidth=0.8)
    for i, row in enumerate(table.itertuples(index=False)):
        y = n - 1 - i
        color = _GROUP_COLOR.get(str(row.group), _OTHER)
        ax.plot([row.ci95_low, row.ci95_high], [y, y], color=color, linewidth=1.0)
        ax.plot([row.c_w], [y], marker="o", color=color, markersize=4.5)
        ax_t.text(
            0.0, y, _dec(row.c_w, 3), va="center", ha="left", fontsize=6.6, color=_DARK
        )
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(table["name"])[::-1], fontsize=6.8)
    ax.set_xlim(0.5, 0.9)
    ax.set_ylim(-0.7, n - 0.3)
    ax.xaxis.set_major_formatter(_comma(2))
    ax.set_xlabel(
        "$C_w$ (punto) e IC 95 % del t corregido de la media de los 25 C por partición",
        fontsize=6.8,
    )
    _style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _save(fig, path, preview)


def draw_calibration(
    by_bin: pd.DataFrame,
    groups: pd.DataFrame,
    summary: pd.DataFrame,
    panels: Sequence[tuple[str, str]],
    path: Path,
    preview: Path | None,
) -> None:
    """Calibration at 1,095 days: one panel per arm."""
    _setup()
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(_WIDTH_IN, 1.55 * nrow + 0.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    flat = np.atleast_1d(axes).ravel()
    for ax, (arm, masks) in zip(flat, panels, strict=False):
        g = groups[(groups["arm"] == arm) & (groups["masks"] == masks)]
        b = by_bin[(by_bin["arm"] == arm) & (by_bin["masks"] == masks)].sort_values(
            "bin"
        )
        s = summary[(summary["arm"] == arm) & (summary["masks"] == masks)].iloc[0]
        ax.plot([0, 1], [0, 1], color=_BAND, linewidth=0.8)
        ax.scatter(
            g["pred_risk"], g["obs_risk"], s=4, color=_OTHER, alpha=0.45, linewidths=0
        )
        color = _EXPERT if masks == "expert_tau1" else _INK
        ax.plot(
            b["pred_risk"],
            b["obs_risk"],
            color=color,
            linewidth=1.1,
            marker="o",
            markersize=2.3,
        )
        ax.text(
            0.04,
            0.96,
            f"{arm_name(arm, masks)}\npend. {_dec(float(s['cal_slope_mean']), 2)}; "
            f"int. {_dec(float(s['cal_intercept_mean']), 2, sign=True)}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=5.6,
            color=_INK,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_major_formatter(_comma(1))
        ax.yaxis.set_major_formatter(_comma(1))
        _style(ax, grid_axis="both")
    for ax in flat[len(panels) :]:
        ax.axis("off")
    fig.supxlabel("Riesgo predicho a 1.095 días (media del decil)", fontsize=6.8)
    fig.supylabel("Riesgo observado (1 − Kaplan–Meier)", fontsize=6.8)
    _save(fig, path, preview)


# -----------------------------------------------------------------------------
# Tables.
# -----------------------------------------------------------------------------


def cw_tex(table: pd.DataFrame) -> str:
    """The thesis table of C_w by arm with its intervals."""
    lines = [
        "% Generado por scripts/10_results_figures.py a partir de",
        "% reports/tables/cw_arms_ci.csv. No editar a mano.",
        r"\begin{tabular}{l c c c c}",
        r"\hline",
        r"Brazo & $C_w$ & Media de C por part. & IC 95\,\% & $C_w$ por rep. \\",
        r"\hline",
    ]

    def num(x: float) -> str:
        return f"${_dec(x, 3).replace('−', '-').replace(',', '{,}')}$"

    for row in table.itertuples(index=False):
        lines.append(
            f"{row.name} & {num(row.c_w)} & {num(row.c_fold_mean)} & "
            f"[{num(row.ci95_low)}; {num(row.ci95_high)}] & "
            f"{num(row.c_w_rep_min)}--{num(row.c_w_rep_max)} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# The run.
# -----------------------------------------------------------------------------


def run_results_figures(
    cfg: DictConfig, *, base_yaml: Path | None = None
) -> dict[str, Any]:
    """Draw the result figures and write their table and log.

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
    """
    gate = g0_gate(cfg, base_yaml=base_yaml)
    if not gate.open:
        raise G0NotPassedError(
            "The result figures show proteomic outcome results: Gate G0 must be "
            "open (ADR-0017, ADR-0028)."
        )
    block = cfg.results_figures
    reps = [int(r) for r in block.reps]
    margins = [float(m) for m in block.margins]
    n_perm = int(block.n_permutations)
    n_coexp = int(block.n_coexp_versions)
    tables = {k: Path(str(v)) for k, v in _plain(block.tables).items()}
    outputs = {k: Path(str(v)) for k, v in _plain(block.outputs).items()}
    preview = Path(str(block.preview_png_dir)) if block.preview_png_dir else None
    store = store_from_config(cfg)

    arm_items = _plain(block.arms)
    arms = sorted({str(a["arm"]) for a in arm_items})
    data = load_cohort_data(cfg, with_proteomics=False, base_yaml=base_yaml)
    check_lines = []
    fold_tables = {}
    for arm in arms:
        verify_store(store, arm, data.labels)
        table = read_fold_table(store, arm)
        fold_tables[arm] = table[table["rep"].isin(reps)].reset_index(drop=True)
        check_lines.append(f"  {arm:<16} fold table = predictions: OK")

    primary = pd.read_csv(tables["primary"])
    secondary = pd.read_csv(tables["secondary"])
    metrics = pd.read_csv(
        tables["secondary_metrics"], keep_default_na=False, na_values=[""]
    )

    # (1) Forest plot.
    forest = forest_rows(primary, secondary, _plain(block.forest))
    draw_forest(forest, margins, outputs["forest"], preview)

    # (2) Randomization.
    panels = []
    by_contrast = primary.set_index("contrast")
    for item in _plain(block.randomization):
        controls = [f"perm_s{r:04d}" for r in range(1, int(item["n_controls"]) + 1)]
        result = randomization_values(
            fold_tables[str(item["arm"])],
            str(block.expert),
            controls,
            [int(r) for r in item["reps"]],
            stored=by_contrast.loc[str(item["contrast"])].to_dict(),
        )
        panels.append(
            {
                "title": str(item["title"]),
                "result": result,
                "contrast": str(item["contrast"]),
            }
        )
        check_lines.append(
            f"  randomization {item['contrast']}: expert {result.stat_expert:.6f}, "
            f"{result.n_at_or_above} of {result.n_controls} at or above, "
            f"p {result.p:.4f} = primary contrasts: OK"
        )
    draw_randomization(panels, outputs["randomization"], preview)

    # (3) Stability.
    nodes = pd.read_parquet(tables["stability_nodes"])
    stab_masks = pd.read_csv(tables["stability_masks"])
    stability = draw_stability(nodes, stab_masks, outputs["stability"], preview)

    # (4) C_w by arm.
    rows = []
    for item in arm_items:
        label = mask_label(item["masks"])
        masks = resolve_masks(item["masks"], n_permutations=n_perm, n_coexp=n_coexp)
        values = arm_interval(fold_tables[str(item["arm"])], masks)
        rows.append(
            {
                "arm": str(item["arm"]),
                "masks": label,
                "group": str(item["group"]),
                "name": arm_name(str(item["arm"]), label),
                **values,
            }
        )
    cw_table = pd.DataFrame(rows)
    merged = cw_table.merge(
        metrics[["arm", "masks", "uno_c_mean"]], on=["arm", "masks"], how="left"
    )
    if merged["uno_c_mean"].isna().any():
        raise RuntimeError(
            "An arm row of the C_w figure is not in the secondary-metrics table."
        )
    ref = cw_table[
        (cw_table["arm"] == str(block.reference_arm)) & (cw_table["masks"] == "none")
    ]
    reference = float(ref["c_w"].iloc[0])
    draw_cw_arms(cw_table, reference, outputs["cw_arms"], preview)
    ensure_dir(outputs["cw_table"].parent)
    cw_table.drop(columns=["name"]).to_csv(
        outputs["cw_table"], index=False, lineterminator="\n"
    )
    outputs["cw_tex"].write_bytes(cw_tex(cw_table).encode("utf-8"))

    # (5) Calibration.
    groups = pd.read_csv(tables["calibration"])
    by_bin = calibration_by_bin(groups)
    cal_panels = [(str(a), str(m)) for a, m in _plain(block.calibration_arms)]
    draw_calibration(
        by_bin, groups, metrics, cal_panels, outputs["calibration"], preview
    )

    lines = log_lines(
        forest, panels, stability, cw_table, check_lines, outputs, reps, margins
    )
    log = outputs["log"]
    ensure_dir(log.parent)
    log.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    logger.info("Result figures written (%d files).", len(outputs) - 1)
    return {
        "forest": forest,
        "cw": cw_table,
        "stability": stability,
        "randomization": panels,
    }


def log_lines(
    forest: pd.DataFrame,
    panels: Sequence[Mapping[str, Any]],
    stability: Mapping[str, Any],
    cw_table: pd.DataFrame,
    check_lines: Sequence[str],
    outputs: Mapping[str, Path],
    reps: Sequence[int],
    margins: Sequence[float],
) -> list[str]:
    """The run's log (aggregates only)."""
    lines = [
        "Result figures",
        f"Date       : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git HEAD   : {_git_sha()}",
        f"Repetitions: {list(reps)}; margins {list(margins)}",
        "",
        "Checks:",
        *check_lines,
        "",
        "Forest plot (d_bar, 90% CI, 95% CI):",
    ]
    for row in forest.itertuples(index=False):
        lines.append(
            f"  {row.key:<14} {row.d_bar:+.4f}  [{row.ci90_low:+.4f}, "
            f"{row.ci90_high:+.4f}]  [{row.ci95_low:+.4f}, {row.ci95_high:+.4f}]"
        )
    lines += ["", "Randomization:"]
    for panel in panels:
        r = panel["result"]
        lines.append(
            f"  {panel['contrast']}: expert {r.stat_expert:.4f}; controls "
            f"{r.stats_control.min():.4f}-{r.stats_control.max():.4f} (mean "
            f"{r.stats_control.mean():.4f}); p {r.p:.4f}"
        )
    lines += ["", "Stability:"]
    lines += [f"  {k:<18} {v}" for k, v in stability.items()]
    lines += [
        "",
        "C_w by arm (C_w; mean per-fold C; 95% corrected-t CI; C_w by repetition):",
    ]
    for row in cw_table.itertuples(index=False):
        lines.append(
            f"  {row.arm:<16} {row.masks:<12} {row.c_w:.4f}  {row.c_fold_mean:.4f}  "
            f"[{row.ci95_low:.4f}, {row.ci95_high:.4f}]  "
            f"{row.c_w_rep_min:.4f}-{row.c_w_rep_max:.4f}"
        )
    gap = (cw_table["c_fold_mean"] - cw_table["c_w"]).abs()
    lines.append(f"  max |mean per-fold C - C_w|: {gap.max():.4f}")
    lines += ["", "Output files (sha256):"]
    lines += [f"  {p.name:<28} {_sha256(p)}" for k, p in outputs.items() if k != "log"]
    return lines


@hydra.main(version_base=None, config_path="../configs", config_name="results_figures")
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run_results_figures(cfg)


if __name__ == "__main__":
    main()
