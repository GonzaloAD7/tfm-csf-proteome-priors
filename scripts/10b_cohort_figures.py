"""Cohort flow, Kaplan–Meier curves and Table 1 of the thesis.

Descriptive, no proteome value and no model:

* ``stage7_cohort_flow_v1.pdf`` — from the participants with a CSF SomaScan
  sample to the 417 with MCI, the 403 of the sensitivity cohort, the 339 of
  the main cohort and the decline cohorts, with every filter. Every count is
  computed here from the source tables (the SomaScan matrix is read for its
  ``RID`` and visit columns only) and checked against the logs of
  ``01_build_cohort.py`` and ``04c_build_outcomes.py``.
* ``stage1_km_apoe4_carrier_v2.pdf`` — Kaplan–Meier of conversion in the main
  cohort, overall and by APOE4 carrier, with the patients at risk and the
  log-rank test. Replaces the exploratory notebook figure, so that the thesis
  figure is reproducible by script. Its time axis is in days, like the thesis
  text, with ticks at the at-risk horizons (``_v1`` had the axis in years and
  is kept).
* ``table1_cohort.{csv,md,tex}`` — Table 1, converters against censored, with
  Aβ42 clipped at 1,700 pg/mL (ADR-0018) and Spanish labels. Replaces the
  notebook table, which used ADR-0010.

Usage::

    python scripts/10b_cohort_figures.py
"""

from __future__ import annotations

import hashlib
import re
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
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from tfm.data.adni import build_cohort_from_tables  # noqa: E402
from tfm.data.cohort_report import (  # noqa: E402
    cohort_flow_counts,
    km_curve,
    logrank,
    number_at_risk,
    survival_at,
    table1,
)
from tfm.utils.io import ensure_dir  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

_WIDTH_IN = 5.9  # text width of the thesis (A4, 3 cm margins)
_INK = "#0b0b0b"
_DARK = "#52514e"
_OTHER = "#898781"
_EDGE = "#c3c2b7"
_FILL = "#f4f3ef"
_GRID = "#e1e0d9"
_FONT = 7.0
_GROUPS = {1: "Convierten", 0: "Censurados"}


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _int(n: int) -> str:
    """Spanish thousands separator: 1095 → 1.095."""
    return f"{int(n):,}".replace(",", ".")


def _dec(x: float, decimals: int) -> str:
    return f"{x:.{decimals}f}".replace("-", "−").replace(".", ",")


def _save(fig: Any, path: Path, preview: Path | None) -> None:
    ensure_dir(path.parent)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    if preview is not None:
        ensure_dir(preview)
        fig.savefig(preview / f"{path.stem}.png", dpi=200)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Inputs.
# -----------------------------------------------------------------------------


def read_inputs(cfg: DictConfig) -> dict[str, Any]:
    """Source tables (aggregates are computed from them, never printed)."""
    data = cfg.data
    visit = str(data.cohort.somascan_visit_col)
    somascan = pd.read_csv(
        Path(str(data.files.somascan_matrix)), usecols=["RID", visit], low_memory=False
    ).rename(columns={visit: "visit"})
    somascan["RID"] = somascan["RID"].astype(int)
    adnimerge = pd.read_csv(Path(str(data.files.adnimerge)), low_memory=False)
    cohort = pd.read_parquet(Path(str(data.outputs.cohort_parquet)))
    covariates = pd.read_parquet(Path(str(data.outputs.covariates_parquet)))
    slopes = pd.read_parquet(Path(str(data.outputs.decline_slopes_parquet)))
    return {
        "somascan": somascan,
        "adnimerge": adnimerge,
        "cohort": cohort,
        "covariates": covariates,
        "slopes": slopes,
    }


def rebuild_cohorts(
    adnimerge: pd.DataFrame, somascan: pd.DataFrame, cfg: DictConfig, main: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 403 and 339 cohorts rebuilt with the cohort builder.

    Raises:
        RuntimeError: If the rebuilt 339 cohort differs from ``cohort.parquet``.
    """
    bl_rids = set(
        somascan.loc[
            somascan["visit"] == str(cfg.data.cohort.baseline_visit_code), "RID"
        ]
    )
    data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
    assert isinstance(data_cfg, dict)
    n339 = build_cohort_from_tables(adnimerge, bl_rids, OmegaConf.create(data_cfg))
    data_cfg["cohort"]["min_censored_followup_days"] = 0
    n403 = build_cohort_from_tables(adnimerge, bl_rids, OmegaConf.create(data_cfg))
    cols = ["RID", "event", "time_to_event_days"]
    a = n339[cols].sort_values("RID").reset_index(drop=True)
    b = main[cols].sort_values("RID").reset_index(drop=True)
    if not a.astype("int64").equals(b.astype("int64")):
        raise RuntimeError("The rebuilt main cohort differs from cohort.parquet.")
    return n403, n339


_LOG_PATTERNS: dict[str, tuple[str, str]] = {
    "n339": ("cohort", r"Total N \(post filter B\):\s+(\d+)"),
    "dropped_short": ("cohort", r"Dropped by filter B \(censored only\):\s+(\d+)"),
    "dropped_no_followup": ("cohort", r"no post-baseline DX obs\.:\s+(\d+)"),
    "n403": ("outcomes", r"403 cohort rebuilt in memory[^:]*:\s+(\d+) patients"),
    "decline_main": ("outcomes", r"valid slopes \(main\)\s+:\s+(\d+)"),
    "extended": ("outcomes", r"extended cohort size\s+:\s+(\d+)"),
    "decline_extended": ("outcomes", r"valid slopes \(extended\)\s+:\s+(\d+)"),
    "mci_without_bl": ("outcomes", r"sample after baseline:\s+(\d+) of"),
}


def check_against_logs(counts: Mapping[str, int], logs: Mapping[str, str]) -> list[str]:
    """Each count that a log also states must equal it.

    Raises:
        RuntimeError: If a count is missing from its log or differs.
    """
    lines = []
    for key, (log, pattern) in _LOG_PATTERNS.items():
        found = re.search(pattern, logs[log])
        if found is None:
            raise RuntimeError(f"{key}: pattern not found in the {log} log.")
        value = int(found.group(1))
        status = "MATCH" if value == counts[key] else "DIFF"
        lines.append(f"  {key:<22} computed {counts[key]:>5}  log {value:>5}  {status}")
        if status == "DIFF":
            raise RuntimeError(f"{key}: computed {counts[key]} != log {value}.")
    return lines


# -----------------------------------------------------------------------------
# Flow diagram.
# -----------------------------------------------------------------------------


def _box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    dashed: bool = False,
    bold: bool = False,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.6",
            facecolor="white" if dashed else _FILL,
            edgecolor=_OTHER if dashed else _EDGE,
            linewidth=0.9,
            linestyle=(0, (3, 2)) if dashed else "-",
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=6.4,
        color=_INK,
        linespacing=1.3,
        fontweight="bold" if bold else "normal",
    )


def _arrow(
    ax: Any, x1: float, y1: float, x2: float, y2: float, *, dashed: bool = False
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>",
            "color": _DARK,
            "linewidth": 0.8,
            "linestyle": (0, (3, 2)) if dashed else "-",
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
    )


def draw_flow(c: Mapping[str, int], path: Path, preview: Path | None) -> None:
    """Cohort flow diagram (units of 0.1 inch)."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": _FONT})
    height = 3.9
    fig = plt.figure(figsize=(_WIDTH_IN, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, _WIDTH_IN * 10)
    ax.set_ylim(0, height * 10)
    ax.axis("off")
    xm, wm, h = 16.5, 22.0, 4.8
    xr, wr, hr = 41.5, 17.0, 4.2
    xl, wl = 0.5, 14.0
    ys = [33.4, 25.4, 17.4, 9.4, 1.4]
    texts = [
        f"{_int(c['participants'])} participantes con proteoma de LCR\n"
        f"({_int(c['samples'])} muestras)",
        f"{_int(c['mci'])} con DCL en la visita basal\n"
        f"({_int(c['mci_emci'])} temprano, {_int(c['mci_lmci'])} tardío)",
        f"{_int(c['n403'])} con la muestra en la visita basal\n"
        f"cohorte de sensibilidad ({_int(c['n403_events'])} conversiones)",
        f"{_int(c['n339'])}: cohorte principal\n"
        f"{_int(c['n339_events'])} conversiones, {_int(c['n339_censored'])} censurados",
        f"{_int(c['decline_main'])}: cohorte de declive\n"
        "(≥ 3 medidas de CDR-SB en 4 años)",
    ]
    for k, (y, text) in enumerate(zip(ys, texts, strict=True)):
        _box(ax, xm, y, wm, h, text, bold=k == 3)
        if k:
            _arrow(ax, xm + wm / 2, ys[k - 1], xm + wm / 2, y + h)
    exclusions = [
        f"Excluidos por el diagnóstico basal:\n{_int(c['cn'])} sanos y "
        f"{_int(c['ad'])} con EA"
        + (f"; {_int(c['other_dx'])} otros" if c["other_dx"] else ""),
        f"{_int(c['mci_without_bl'])} con la muestra solo en\nuna visita posterior",
        f"{_int(c['dropped_short'])} censurados con < 730 días\nde seguimiento "
        f"({_int(c['dropped_no_followup'])} sin visitas\nposteriores con diagnóstico)",
        f"{_int(c['decline_main_invalid'])} con < 3 medidas de\nCDR-SB en 4 años",
    ]
    for k, text in enumerate(exclusions):
        ymid = (ys[k] + ys[k + 1] + h) / 2
        _box(ax, xr, ymid - hr / 2, wr, hr, text)
        _arrow(ax, xm + wm / 2, ymid, xr, ymid)
    yext = ys[1]
    _box(
        ax,
        xl,
        yext - 0.6,
        wl,
        h + 1.2,
        f"Declive ampliada\n(exploratoria):\n{_int(c['decline_extended'])} de los "
        f"{_int(c['extended'])}\ncon pendiente válida",
        dashed=True,
    )
    _arrow(ax, xm, yext + h / 2, xl + wl, yext + h / 2, dashed=True)
    _save(fig, path, preview)


# -----------------------------------------------------------------------------
# Kaplan–Meier.
# -----------------------------------------------------------------------------


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_EDGE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=_DARK, labelsize=6.6, length=3, width=0.6)
    ax.grid(True, color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def draw_km(
    time: np.ndarray,
    event: np.ndarray,
    carrier: np.ndarray,
    at_risk_days: Sequence[float],
    xmax_days: float,
    path: Path,
    preview: Path | None,
) -> dict[str, Any]:
    """Kaplan–Meier overall and by APOE4 carrier; returns the numbers drawn.

    The time axis is in days, with a tick at 0 and at each at-risk horizon.
    """
    plt.rcParams.update({"font.family": "sans-serif", "font.size": _FONT})
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(_WIDTH_IN, 2.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 0.24]},
        constrained_layout=True,
    )
    days = np.asarray(at_risk_days, dtype=np.float64)
    comma = FuncFormatter(lambda v, _p: _dec(v, 1))
    numbers: dict[str, Any] = {}

    def curve(
        ax: Any, t: np.ndarray, e: np.ndarray, color: str, label: str, style: Any = "-"
    ) -> Any:
        km = km_curve(t, e)
        x = np.concatenate([[0.0], km.time])
        ax.step(
            x,
            np.concatenate([[1.0], km.survival]),
            where="post",
            color=color,
            linewidth=1.2,
            linestyle=style,
            label=label,
        )
        ax.fill_between(
            x,
            np.concatenate([[1.0], km.low]),
            np.concatenate([[1.0], km.high]),
            step="post",
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        return km

    groups = [
        ("todos", np.ones_like(event, dtype=bool), _INK, "-"),
        ("portadores", carrier, _INK, "-"),
        ("no portadores", ~carrier, _OTHER, (0, (4, 2))),
    ]
    km_all = curve(axes[0, 0], time, event, _INK, f"Todos (n = {_int(time.size)})")
    for t_days in (730.0, 1095.0):
        numbers[f"S_all_{int(t_days)}"] = survival_at(km_all, t_days)
    for name, mask, color, style in groups[1:]:
        km = curve(
            axes[0, 1],
            time[mask],
            event[mask],
            color,
            f"{name.capitalize()} de APOE4 (n = {_int(int(mask.sum()))})",
            style,
        )
        for t_days in (730.0, 1095.0):
            numbers[f"S_{name.replace(' ', '_')}_{int(t_days)}"] = survival_at(
                km, t_days
            )
    chi2, p = logrank(time, event, carrier.astype(int))
    numbers.update({"logrank_chi2": chi2, "logrank_p": p})
    mantissa, exponent = f"{p:.1e}".split("e")
    axes[0, 1].text(
        0.97,
        0.95,
        f"log-rank: p = {mantissa.replace('.', ',')} · 10$^{{{int(exponent)}}}$",
        transform=axes[0, 1].transAxes,
        ha="right",
        va="top",
        fontsize=6.4,
        color=_DARK,
    )
    for k, ax in enumerate(axes[0]):
        ax.set_xlim(0, xmax_days)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(comma)
        ax.legend(frameon=False, fontsize=6.2, loc="lower left")
        ax.set_title(
            ["(a) Cohorte principal", "(b) Según el portador de APOE4"][k],
            loc="left",
            fontsize=_FONT,
        )
        _style(ax)
    axes[0, 0].set_ylabel("Probabilidad de seguir sin demencia", fontsize=6.6)
    rows_per_panel = [
        [("Todos", np.ones_like(event, dtype=bool))],
        [("Port.", carrier), ("No port.", ~carrier)],
    ]
    for ax, rows in zip(axes[1], rows_per_panel, strict=True):
        ax.set_ylim(-0.5, len(rows) - 0.5)
        for j, (label, mask) in enumerate(rows):
            y = len(rows) - 1 - j
            counts = number_at_risk(time[mask], at_risk_days)
            for xv, n in zip(days, counts, strict=True):
                ax.text(
                    xv, y, _int(n), ha="center", va="center", fontsize=6.0, color=_DARK
                )
            ax.text(
                -0.015,
                y,
                label,
                ha="right",
                va="center",
                fontsize=5.8,
                color=_DARK,
                transform=ax.get_yaxis_transform(),
            )
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(_EDGE)
        ax.tick_params(colors=_DARK, labelsize=6.6, length=3, width=0.6)
        ax.set_xlabel(
            "Días desde la visita basal (debajo: pacientes en riesgo)", fontsize=6.6
        )
        ax.set_xticks(np.concatenate([[0.0], days]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: _int(round(v))))
    numbers["at_risk_all"] = number_at_risk(time, at_risk_days)
    _save(fig, path, preview)
    return numbers


# -----------------------------------------------------------------------------
# Table 1.
# -----------------------------------------------------------------------------


def table1_frame(
    cohort: pd.DataFrame, covariates: pd.DataFrame, block: DictConfig
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Table 1 plus the follow-up rows, and the numbers they show."""
    data = cohort[["RID", "event", "time_to_event_days", "baseline_dx"]].merge(
        covariates, on="RID", how="inner", validate="one_to_one"
    )
    if len(data) != len(cohort):
        raise RuntimeError("Covariates do not cover the cohort.")
    data["female"] = (data["sex"].astype(str) == "F").astype(int)
    data["apoe4"] = data["apoe4"].astype("Int64").astype(float)
    data["apoe4_carrier"] = (data["apoe4"] >= 1).astype(int)
    data["lmci"] = (data["baseline_dx"] == "LMCI").astype(int)
    variables = OmegaConf.to_container(block.table1_variables, resolve=True)
    assert isinstance(variables, list)
    for var in variables:
        if var["kind"] == "categorical":
            var["levels"] = [float(v) for v in var["levels"]]
    table = table1(data, "event", variables, _GROUPS)

    conv = data[data["event"] == 1]["time_to_event_days"]
    cens = data[data["event"] == 0]["time_to_event_days"]
    early = int(block.early_conversion_days)
    n_early = int((conv <= early).sum())

    def miqr(v: pd.Series) -> str:
        q1, q2, q3 = np.quantile(v.to_numpy(dtype=np.float64), [0.25, 0.5, 0.75])
        return f"{_int(round(q2))} [{_int(round(q1))}–{_int(round(q3))}]"

    extra = pd.DataFrame(
        [
            {
                "variable": "Días hasta la conversión",
                "level": "",
                "total": "",
                "Convierten": miqr(conv),
                "Censurados": "",
                "p": np.nan,
                "test": "",
                "n": int(conv.size),
            },
            {
                "variable": "Días de seguimiento sin convertir",
                "level": "",
                "total": "",
                "Convierten": "",
                "Censurados": miqr(cens),
                "p": np.nan,
                "test": "",
                "n": int(cens.size),
            },
            {
                "variable": f"Conversiones en {_int(early)} días o antes",
                "level": "",
                "total": f"{n_early} ({_dec(100 * n_early / len(data), 1)} %)",
                "Convierten": f"{n_early} ({_dec(100 * n_early / conv.size, 1)} %)",
                "Censurados": "",
                "p": np.nan,
                "test": "",
                "n": int(conv.size),
            },
        ]
    )
    numbers = {
        "n": int(len(data)),
        "n_converters": int(conv.size),
        "n_censored": int(cens.size),
        "median_days_to_conversion": float(conv.median()),
        "median_followup_censored": float(cens.median()),
        f"conversions_le_{early}": n_early,
        "abeta42_saturated": int(data["abeta42_saturated_high"].sum()),
        "missing": {k: int(v) for k, v in data.isna().sum().items() if v},
    }
    return pd.concat([table, extra], ignore_index=True), numbers


def _p_text(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "<0,001" if p < 0.001 else _dec(p, 3)


def table1_tex(table: pd.DataFrame, n: Mapping[str, int]) -> str:
    """The thesis version of Table 1."""

    def tex(s: str) -> str:
        return s.replace("%", r"\%").replace("−", "$-$").replace("<", "$<$")

    lines = [
        "% Generado por scripts/10b_cohort_figures.py a partir de",
        "% data/interim/cohort.parquet y covariates_baseline.parquet.",
        "% No editar a mano.",
        r"\begin{tabular}{l l l l r}",
        r"\hline",
        rf"Variable & Total ($n = {n['total']}$) & Convierten ($n = {n['conv']}$) & "
        rf"Censurados ($n = {n['cens']}$) & $p$ \\",
        r"\hline",
    ]
    for row in table.itertuples(index=False):
        # A categorical variable gets a header row with its p-value, then one
        # indented row per level.
        if row.level and np.isfinite(float(row.p)):
            p_head = tex(_p_text(float(row.p)))
            lines.append(f"{row.variable} & & & & {p_head} \\\\")
        if row.level:
            name = f"\\quad {row.level.replace('.0', '')}"
            p_cell = ""
        else:
            name = str(row.variable)
            p_cell = tex(_p_text(float(row.p)))
        lines.append(
            f"{name} & {tex(str(row.total))} & {tex(str(row.Convierten))} & "
            f"{tex(str(row.Censurados))} & {p_cell} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


def table1_md(table: pd.DataFrame) -> str:
    """A readable copy of Table 1."""
    lines = [
        "# Tabla 1 — cohorte principal (generada por scripts/10b_cohort_figures.py)",
        "",
        "Continuas: mediana [RIC], Mann–Whitney. Categóricas: n (%), χ² (Fisher si "
        "algún esperado < 5). Aβ42 recortado a 1.700 pg/mL (ADR-0018).",
        "",
        "| Variable | Nivel | Total | Convierten | Censurados | p | Prueba |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {row.variable} | {str(row.level).replace('.0', '')} | {row.total} | "
            f"{row.Convierten} | {row.Censurados} | {_p_text(float(row.p))} | "
            f"{row.test} |"
        )
    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# The run.
# -----------------------------------------------------------------------------


def run_cohort_figures(
    cfg: DictConfig, inputs: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Draw the flow and Kaplan–Meier figures and write Table 1."""
    block = cfg.cohort_figures
    outputs = {
        k: Path(str(v))
        for k, v in OmegaConf.to_container(block.outputs, resolve=True).items()
    }
    preview = Path(str(block.preview_png_dir)) if block.preview_png_dir else None
    src = dict(inputs) if inputs is not None else read_inputs(cfg)
    n403, n339 = rebuild_cohorts(src["adnimerge"], src["somascan"], cfg, src["cohort"])
    dx_bl = (
        src["adnimerge"][["RID", "DX_bl"]]
        .dropna()
        .assign(RID=lambda d: d["RID"].astype(int))
        .drop_duplicates("RID")
        .set_index("RID")["DX_bl"]
    )
    slopes = src["slopes"]
    slopes = slopes[
        (slopes["measure"] == str(block.decline_measure))
        & (slopes["window_years"] == float(block.decline_window_years))
    ]
    counts = cohort_flow_counts(
        src["somascan"],
        dx_bl,
        n403,
        src["cohort"],
        slopes,
        allowed_dx=list(cfg.data.cohort.baseline_dx_allowed),
        baseline_code=str(cfg.data.cohort.baseline_visit_code),
        min_followup_days=int(cfg.data.cohort.min_censored_followup_days),
    )
    attrs_no_dx = int(n339.attrs.get("no_post_baseline_dx", -1))
    if attrs_no_dx != counts["dropped_no_followup"]:
        raise RuntimeError(
            f"Patients without post-baseline DX: builder {attrs_no_dx}, counted "
            f"{counts['dropped_no_followup']}."
        )
    logs = {
        "cohort": Path(str(block.cohort_stats_log)).read_text(encoding="utf-8"),
        "outcomes": Path(str(block.outcomes_log)).read_text(encoding="utf-8"),
    }
    check_lines = check_against_logs(counts, logs)
    draw_flow(counts, outputs["flow"], preview)

    cohort = src["cohort"].merge(
        src["covariates"][["RID", "apoe4"]], on="RID", how="left", validate="1:1"
    )
    km_numbers = draw_km(
        cohort["time_to_event_days"].to_numpy(dtype=np.float64),
        cohort["event"].to_numpy().astype(bool),
        (cohort["apoe4"].astype(float) >= 1).to_numpy(),
        [float(d) for d in block.at_risk_days],
        float(block.km_xmax_days),
        outputs["km"],
        preview,
    )

    table, t_numbers = table1_frame(src["cohort"], src["covariates"], block)
    ensure_dir(outputs["table1_csv"].parent)
    table.to_csv(outputs["table1_csv"], index=False, lineterminator="\n")
    n = {
        "total": t_numbers["n"],
        "conv": t_numbers["n_converters"],
        "cens": t_numbers["n_censored"],
    }
    outputs["table1_tex"].write_bytes(table1_tex(table, n).encode("utf-8"))
    outputs["table1_md"].write_bytes(table1_md(table).encode("utf-8"))

    lines = [
        "Cohort flow, Kaplan-Meier and Table 1 (descriptive)",
        f"Date       : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git HEAD   : {_git_sha()}",
        "",
        "Rebuilt main cohort = cohort.parquet (RID, event, time): OK",
        f"Patients without post-baseline DX: builder {attrs_no_dx} = counted: OK",
        "",
        "Flow counts (computed from the source tables):",
        *[f"  {k:<26} {v}" for k, v in counts.items()],
        "",
        "Checked against the cohort and outcome logs:",
        *check_lines,
        "",
        "Kaplan-Meier (main cohort):",
        *[f"  {k:<26} {v}" for k, v in km_numbers.items()],
        "",
        "Table 1:",
        *[f"  {k:<26} {v}" for k, v in t_numbers.items()],
        "",
        "Output files (sha256):",
        *[f"  {p.name:<34} {_sha256(p)}" for k, p in outputs.items() if k != "log"],
    ]
    ensure_dir(outputs["log"].parent)
    outputs["log"].write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    logger.info("Cohort figures and Table 1 written.")
    return {"counts": counts, "km": km_numbers, "table1": table, "t1": t_numbers}


@hydra.main(version_base=None, config_path="../configs", config_name="cohort_figures")
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run_cohort_figures(cfg)


if __name__ == "__main__":
    main()
