"""Method diagrams of the thesis (outcome-free, pre-G0).

Reads ``configs/method_diagrams.yaml`` and draws five diagrams, one idea
each, as ``reports/figures/stage3_<name>_v1.pdf``:

1. ``study_design``: the five kinds of prior knowledge and the five effects;
2. ``nested_cv``: the repeated nested cross-validation and what each fold fits;
3. ``pathway_ae``: the pathway autoencoder with its dense block and Cox head;
4. ``mask_construction``: dedup, permutation within degree strata and
   co-expression modules;
5. ``tabpfn_intervals``: the pooled interval table of TabPFN.

Every number comes from a file: the mask files (sizes, counts, strata), the
fold-pipeline audit table (fold sizes), the TabPFN config (ensemble sizes) or
the ``design`` block of the config,
whose values cite their ADR. The patients of the TabPFN diagram are
illustrative, not real. ``reports/logs/method_diagrams.txt`` lists every
number with its source. Metadata only: no patient value, no outcome.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import matplotlib

matplotlib.use("Agg")  # noqa: E402 — headless backend before pyplot import.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from tfm.data.mask_description import strata_table  # noqa: E402
from tfm.data.masks import node_sizes, sha256_file  # noqa: E402
from tfm.utils.io import ensure_dir  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

_WIDTH_IN = 5.9  # text width of the thesis (A4, 3 cm margins)
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_EDGE = "#c3c2b7"
_FILL = "#f4f3ef"
_EXPERT = ("#2a78d6", "#e5eefa")
_PERM = ("#eb6834", "#fdebe2")
_NEUTRAL = (_EDGE, _FILL)
_FONT = 6.8


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _int(n: float) -> str:
    """Integer with a point as thousands separator (Spanish style)."""
    return f"{int(round(n)):,}".replace(",", ".")


def _range(lo: float, hi: float) -> str:
    return _int(lo) if lo == hi else f"{_int(lo)}–{_int(hi)}"


# -----------------------------------------------------------------------------
# Numbers.
# -----------------------------------------------------------------------------


def collect_numbers(cfg: DictConfig) -> dict[str, Any]:
    """Every number the diagrams show, with its source."""
    md = cfg.method_diagrams
    masks_dir = Path(md.masks_dir)
    manifest = pd.read_csv(masks_dir / "manifest.csv")
    sha = dict(zip(manifest["file"], manifest["sha256"], strict=True))
    for file in (
        f"{md.expert}.npz",
        f"{md.expert}_nodes.parquet",
        "unassigned_rows.npy",
    ):
        if sha256_file(masks_dir / file) != sha[file]:
            raise ValueError(f"{file} differs from its sha256 in manifest.csv.")
    expert = sp.load_npz(masks_dir / f"{md.expert}.npz").tocsr()
    nodes = pd.read_parquet(masks_dir / f"{md.expert}_nodes.parquet")
    unassigned = np.load(masks_dir / "unassigned_rows.npy")
    sizes = node_sizes(expert)
    kinds = manifest["kind"].value_counts()

    audit = pd.read_csv(md.fold_audit_table)
    outer = audit[(audit["level"] == "outer") & (audit["variant"] == "zscore")]
    inner = audit[audit["level"] == "inner"]
    n_patients = sorted((outer["n_train"] + outer["n_test"]).unique().tolist())
    if len(n_patients) != 1:
        raise ValueError(f"Outer folds disagree on the cohort size: {n_patients}.")

    tabpfn = OmegaConf.load(str(md.tabpfn_config))
    d = md.design
    pathway_meta = pd.read_parquet(cfg.data.outputs.pathway_meta_parquet)

    numbers: dict[str, Any] = {
        "n_proteins": int(expert.shape[0]),
        "K": int(expert.shape[1]),
        "n_kegg": int((nodes["source_db"] == "KEGG").sum()),
        "n_reactome": int((nodes["source_db"] == "Reactome").sum()),
        "n_covered": int((np.asarray(expert.sum(axis=1)).ravel() > 0).sum()),
        "n_unassigned": int(unassigned.size),
        "nnz": int(expert.nnz),
        "median_node_size": float(np.median(sizes)),
        "n_pathways_before": int(
            (pathway_meta.index.astype(str) != "unassigned").sum()
        ),
        "n_strata": len(strata_table(expert, int(md.min_stratum_size))),
        "min_stratum_size": int(md.min_stratum_size),
        "n_perm_masks": int(kinds.get("perm", 0)),
        "n_reps": len(cfg.splits.repeated.seeds),
        "seeds": [int(s) for s in cfg.splits.repeated.seeds],
        "n_outer": int(cfg.splits.n_outer),
        "n_inner": int(cfg.splits.n_inner),
        "n_patients": int(n_patients[0]),
        "outer_train": (int(outer["n_train"].min()), int(outer["n_train"].max())),
        "outer_test": (int(outer["n_test"].min()), int(outer["n_test"].max())),
        "inner_train": (int(inner["n_train"].min()), int(inner["n_train"].max())),
        "inner_val": (int(inner["n_test"].min()), int(inner["n_test"].max())),
        "n_estimators_35": int(tabpfn.models.tabpfn_v3_5.n_estimators),
        "n_estimators_25": int(tabpfn.models.realtabpfn_v2_5.n_estimators),
        "formulation": str(tabpfn.formulation),
        "time_position": int(tabpfn.time_column.position),
        "subsampling": str(tabpfn.models.tabpfn_v3_5.feature_subsampling),
    }
    design = OmegaConf.to_container(d, resolve=True)
    assert isinstance(design, dict)
    numbers.update({str(k): v for k, v in design.items()})
    numbers["J"] = numbers["n_reps"] * numbers["n_outer"]
    return numbers


# -----------------------------------------------------------------------------
# Drawing helpers (a canvas in units of 0.1 inch).
# -----------------------------------------------------------------------------


def _canvas(height_in: float) -> tuple[Any, Any]:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": _FONT})
    fig = plt.figure(figsize=(_WIDTH_IN, height_in))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, _WIDTH_IN * 10)
    ax.set_ylim(0, height_in * 10)
    ax.axis("off")
    return fig, ax


def _box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    style: tuple[str, str] = _NEUTRAL,
    fontsize: float = _FONT,
    weight: str = "normal",
) -> None:
    edge, fill = style
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.7",
            facecolor=fill,
            edgecolor=edge,
            linewidth=0.9,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=_INK,
        linespacing=1.3,
        fontweight=weight,
    )


def _arrow(ax: Any, x1: float, y1: float, x2: float, y2: float) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>",
            "color": _INK_2,
            "linewidth": 0.8,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
    )


def _text(ax: Any, x: float, y: float, s: str, **kwargs: Any) -> None:
    opts = {"fontsize": _FONT, "color": _INK, "va": "center", "ha": "left"}
    opts.update(kwargs)
    ax.text(x, y, s, linespacing=1.3, **opts)


def _save(fig: Any, path: Path, preview_dir: Path | None) -> None:
    ensure_dir(path.parent)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    if preview_dir is not None:
        ensure_dir(preview_dir)
        fig.savefig(preview_dir / f"{path.stem}.png", dpi=200)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 1. Study design.
# -----------------------------------------------------------------------------


def draw_study_design(n: Mapping[str, Any], path: Path, preview: Path | None) -> None:
    """Five arms and the five effects that compare them."""
    fig, ax = _canvas(3.9)
    _box(
        ax,
        0.5,
        16.0,
        10.5,
        10.0,
        f"Proteoma de LCR\n{_int(n['n_proteins'])} proteínas\n"
        f"{_int(n['n_patients'])} pacientes\ncon DCL",
    )
    arms = [
        (
            "De los datos: Pathway-AE con\nmódulos de co-expresión\n"
            f"({n['n_coexp_versions']} versiones por partición)",
            _NEUTRAL,
        ),
        (
            "Experto: Pathway-AE con KEGG\n"
            f"y Reactome (K = {n['K']} nodos);\nPC1 por pathway",
            _EXPERT,
        ),
        (
            "Solo estructura: Pathway-AE con\nla máscara permutada por\n"
            f"estratos ({n['n_masks_prediction']} máscaras)",
            _PERM,
        ),
        (
            "Sin conocimiento previo:\nCox-red elástica, PCA + Cox,\n"
            "VAE + Cox, logística por intervalos",
            _NEUTRAL,
        ),
        (
            "Preentrenado: TabPFN-3.5 y\nRealTabPFN-2.5 con\n"
            "formulación por intervalos",
            _NEUTRAL,
        ),
    ]
    x0, w, h, gap, top = 13.5, 21.5, 5.2, 1.3, 38.0
    ys = [top - h - i * (h + gap) for i in range(len(arms))]
    for (label, style), y in zip(arms, ys, strict=True):
        _box(ax, x0, y, w, h, label, style, fontsize=6.5)
        _arrow(ax, 11.0, 21.0, x0 - 0.2, y + h / 2)

    def bracket(i: int, j: int, label: str) -> None:
        ya, yb = ys[i] + h / 2, ys[j] + h / 2
        xb = x0 + w + 0.8
        ax.plot([xb, xb + 0.8, xb + 0.8, xb], [ya, ya, yb, yb], color=_INK_2, lw=0.8)
        _text(ax, xb + 1.6, (ya + yb) / 2, label, fontsize=6.4)

    bracket(
        0,
        1,
        r"$\Delta_{\mathrm{datos}}$ = co-expresión − experta"
        + "\n(H2, no inferioridad)",
    )
    bracket(
        1,
        2,
        r"$\Delta_{\mathrm{bio}}$ = experta − media de"
        + "\nlas permutadas (H1);\n"
        + r"$\Delta_{\mathrm{bio}\perp}$: lo mismo sin la PC1",
    )
    bracket(
        3,
        4,
        r"$\Delta_{\mathrm{pre}}$ = TabPFN − logística"
        + "\npor intervalos (H3);\n"
        + r"$\Delta_{\mathrm{práctico}}$ = TabPFN − Cox-red"
        + "\nelástica",
    )
    margin = str(n["margin"]).replace(".", ",")
    _text(
        ax,
        0.5,
        2.0,
        f"Mismo protocolo para todos: validación cruzada anidada {n['n_reps']} × "
        f"{n['n_outer']}, índice C por partición y margen m = {margin}.\n"
        f"H4 compara la estabilidad de los nodos (experta frente a "
        f"{n['n_masks_stability']} permutadas); H5, el declive de CDR-SB\n"
        "que explica el proteoma más allá de Aβ y tau.",
        fontsize=6.2,
        color=_INK_2,
    )
    _save(fig, path, preview)


# -----------------------------------------------------------------------------
# 2. Repeated nested cross-validation.
# -----------------------------------------------------------------------------


def draw_nested_cv(n: Mapping[str, Any], path: Path, preview: Path | None) -> None:
    """Outer and inner folds and what each fold fits on its training patients."""
    fig, ax = _canvas(3.4)
    k_out, k_in = n["n_outer"], n["n_inner"]
    seeds = n["seeds"]
    _text(
        ax,
        0.5,
        31.5,
        f"Repetición r = 1…{n['n_reps']} (semillas {seeds[0]}–{seeds[-1]}): "
        f"{_int(n['n_patients'])} pacientes en {k_out} particiones externas,\n"
        "estratificadas por evento × portador de APOE4; todo se reajusta en "
        "cada repetición",
        fontsize=6.6,
    )
    x0, width, y_out, bh = 1.0, 56.5, 22.0, 3.6
    seg = width / k_out
    for i in range(k_out):
        test = i == k_out - 1
        ax.add_patch(
            Rectangle(
                (x0 + i * seg, y_out),
                seg - 0.4,
                bh,
                facecolor=_PERM[1] if test else _EXPERT[1],
                edgecolor=_PERM[0] if test else _EXPERT[0],
                linewidth=0.8,
            )
        )

    def over(xa: float, xb: float, y: float, label: str) -> None:
        ax.plot([xa, xa, xb, xb], [y, y + 0.6, y + 0.6, y], color=_INK_2, lw=0.7)
        _text(ax, (xa + xb) / 2, y + 1.7, label, ha="center", fontsize=6.4)

    train_end = x0 + (k_out - 1) * seg - 0.4
    over(
        x0,
        train_end,
        y_out + bh + 0.3,
        f"entrenamiento externo: " f"{_range(*n['outer_train'])} pacientes",
    )
    over(
        train_end + 0.4,
        x0 + width - 0.4,
        y_out + bh + 0.3,
        f"test: {_range(*n['outer_test'])}",
    )
    # Zoom of the outer training part into the inner folds.
    y_in = 13.5
    seg_in = (k_out - 1) * seg / k_in
    for side in (x0, train_end):
        ax.plot(
            [side, side], [y_out, y_in + bh + 3.0], color=_EDGE, lw=0.7, ls=(0, (2, 2))
        )
    for j in range(k_in):
        val = j == k_in - 1
        ax.add_patch(
            Rectangle(
                (x0 + j * seg_in, y_in),
                seg_in - 0.4,
                bh,
                facecolor=_FILL if not val else "#ffffff",
                edgecolor=_EDGE if not val else _INK_2,
                linewidth=0.8,
                linestyle="-" if not val else (0, (2, 1.5)),
            )
        )
    val_start = x0 + (k_in - 1) * seg_in
    over(
        x0,
        val_start - 0.4,
        y_in + bh + 0.3,
        f"entrenamiento interno: {_range(*n['inner_train'])}",
    )
    over(
        val_start,
        train_end,
        y_in + bh + 0.3,
        f"validación interna: {_range(*n['inner_val'])}",
    )
    _text(
        ax,
        train_end + 1.2,
        y_in + bh / 2,
        f"{k_in} particiones\ninternas por\npartición externa",
        fontsize=6.3,
        color=_INK_2,
    )
    steps = [
        "1  Cadena ajustada\nsolo en entrenamiento:\n"
        "ComBat → mediana →\nz-score (→ sin PC1)",
        f"2  Hiperparámetros:\nmedia sobre las {k_in}\n"
        "internas, que reajustan\nla cadena",
        f"3  Reajuste con las\n{_range(*n['outer_train'])} y predicción\nde las "
        f"{_range(*n['outer_test'])} de test",
        f"4  C de cada partición:\nJ = {n['J']} diferencias\n"
        + r"$d_j$ → $t$ corregido",
    ]
    bw, gap, y_s, h_s = 12.9, 1.65, 0.8, 9.0
    for i, label in enumerate(steps):
        x = x0 + i * (bw + gap)
        _box(ax, x, y_s, bw, h_s, label, fontsize=6.3)
        if i:
            _arrow(ax, x - gap, y_s + h_s / 2, x - 0.1, y_s + h_s / 2)
    _save(fig, path, preview)


# -----------------------------------------------------------------------------
# 3. Pathway autoencoder.
# -----------------------------------------------------------------------------


def draw_pathway_ae(n: Mapping[str, Any], path: Path, preview: Path | None) -> None:
    """Masked encoder, dense block, reparametrized decoder and Cox head."""
    fig, ax = _canvas(3.0)
    du = ", ".join(str(v) for v in n["dense_block_sizes"])
    _box(
        ax,
        0.5,
        16.5,
        11.0,
        7.5,
        f"$x_A$: {_int(n['n_covered'])}\nproteínas con\npathway",
    )
    _box(
        ax,
        0.5,
        5.0,
        11.0,
        7.5,
        f"$x_U$: {_int(n['n_unassigned'])}\nproteínas sin\npathway",
    )
    _box(
        ax,
        14.5,
        16.5,
        12.5,
        7.5,
        "Capa enmascarada\n" + r"$(W_e \odot M)^\top x_A$" + "\nactivación identidad",
        _EXPERT,
    )
    _box(
        ax,
        14.5,
        5.0,
        12.5,
        7.5,
        "Bloque denso\n" + r"$U_e^\top x_U$" + "\nigual en todas",
    )
    _arrow(ax, 11.5, 20.25, 14.3, 20.25)
    _arrow(ax, 11.5, 8.75, 14.3, 8.75)
    _box(
        ax,
        30.0,
        10.0,
        10.0,
        9.0,
        f"Latentes\n$z$: {n['K']} nodos\n$u$: $d_u$ ∈ {{{du}}}\nestandarizados",
    )
    _arrow(ax, 27.0, 20.25, 29.8, 16.5)
    _arrow(ax, 27.0, 8.75, 29.8, 12.5)
    _box(
        ax,
        43.5,
        17.0,
        15.0,
        9.0,
        "Decodificador\n" + r"$(W_d \odot M)\,z$" + ", columnas de\nnorma 1 → "
        f"$\\hat{{x}}$: {_int(n['n_proteins'])}\nproteínas (reconstrucción)",
    )
    _box(
        ax,
        43.5,
        3.0,
        15.0,
        9.0,
        f"Cabezal Cox ridge\n({n['n_cox_alphas']} valores de α)\n→ riesgo η → índice C",
    )
    _arrow(ax, 40.0, 16.5, 43.3, 21.5)
    _arrow(ax, 40.0, 12.5, 43.3, 7.5)
    _text(
        ax,
        14.5,
        27.5,
        "M = experta · permutada · co-expresión: lo único que cambia entre "
        "variantes",
        fontsize=6.6,
        color=_EXPERT[0],
    )
    _text(
        ax,
        0.5,
        1.2,
        r"Pérdida: error cuadrático + $\lambda_1\|W_e \odot M\|_1$ + "
        r"$\lambda_2\|W_e \odot M\|_F^2$",
        fontsize=6.4,
        color=_INK_2,
    )
    _save(fig, path, preview)


# -----------------------------------------------------------------------------
# 4. Mask construction.
# -----------------------------------------------------------------------------


def draw_mask_construction(
    n: Mapping[str, Any], path: Path, preview: Path | None
) -> None:
    """Dedup, permutation within degree strata and co-expression modules."""
    fig, ax = _canvas(3.7)
    lo, hi = n["pathway_size_range"]
    columns = [
        (
            "1  Máscara experta (ADR-0020)",
            [
                (
                    f"{_int(n['n_pathways_before'])} pathways de KEGG "
                    f"{n['kegg_release']}\ny Reactome {n['reactome_release']} "
                    f"({lo}–{hi} proteínas)",
                    _NEUTRAL,
                ),
                (
                    "Solapamiento entre pathways:\nO = |A ∩ B| / min(|A|, |B|);\n"
                    f"de mayor a menor, se descarta\nsi O ≥ τ = {n['tau']}",
                    _NEUTRAL,
                ),
                (
                    f"K = {n['K']} nodos ({n['n_kegg']} KEGG,\n{n['n_reactome']} "
                    f"Reactome); {_int(n['n_covered'])}\nproteínas, "
                    f"{_int(n['nnz'])} conexiones",
                    _EXPERT,
                ),
            ],
        ),
        (
            "2  Control permutado (ADR-0021)",
            [
                (
                    "Grado de cada proteína:\nnúmero de nodos a los que\npertenece",
                    _NEUTRAL,
                ),
                (
                    f"{n['n_strata']} estratos de grados\nconsecutivos con ≥ "
                    f"{n['min_stratum_size']}\nproteínas",
                    _NEUTRAL,
                ),
                (
                    "Permutar filas dentro de cada\nestrato: "
                    + r"$M^\top M$"
                    + " idéntica\n(tamaños y solapamientos)",
                    _NEUTRAL,
                ),
                (
                    f"{n['n_perm_masks']} máscaras: {n['n_masks_prediction']} para "
                    f"predecir,\n{n['n_masks_stability']} para estabilidad, "
                    f"{n['n_masks_pc1']}\npara PC1 por pathway",
                    _PERM,
                ),
            ],
        ),
        (
            "3  Co-expresión (por partición)",
            [
                (
                    "Solo pacientes de entrenamiento\n"
                    "(particiones externas\ne internas)",
                    _NEUTRAL,
                ),
                (
                    f"Spearman entre las\n{_int(n['n_covered'])} "
                    "proteínas\ncon pathway",
                    _NEUTRAL,
                ),
                (
                    "Para cada nodo $j$ de tamaño $c_j$:\nuna proteína semilla y sus\n"
                    "$c_j - 1$ más correlacionadas",
                    _NEUTRAL,
                ),
                (
                    f"{n['n_coexp_versions']} versiones; mismos tamaños,\n"
                    "solapamientos según\nla correlación",
                    _NEUTRAL,
                ),
            ],
        ),
    ]
    cw, gap, h, vgap, top = 18.6, 1.2, 6.4, 1.6, 33.5
    for c, (title, boxes) in enumerate(columns):
        x = 0.5 + c * (cw + gap)
        _text(ax, x, top + 1.6, title, fontsize=7, fontweight="bold")
        for r, (label, style) in enumerate(boxes):
            y = top - h - r * (h + vgap)
            _box(ax, x, y, cw, h, label, style, fontsize=6.4)
            if r:
                _arrow(ax, x + cw / 2, y + h + vgap, x + cw / 2, y + h + 0.1)
    _save(fig, path, preview)


# -----------------------------------------------------------------------------
# 5. TabPFN interval formulation.
# -----------------------------------------------------------------------------


def draw_tabpfn_intervals(
    n: Mapping[str, Any], path: Path, preview: Path | None
) -> None:
    """From (time, event) to the pooled interval table (illustrative patients)."""
    fig, ax = _canvas(3.6)
    n_bound = n["interval_K"] - 1
    sub = "₁₂₃₄₅₆₇₈₉"
    tk = [f"t{sub[k]}" if k < len(sub) else f"t{k + 1}" for k in range(n_bound)]
    # Left: follow-up of three illustrative patients.
    x0, x1, y_top = 3.0, 25.0, 30.0
    bounds = np.linspace(x0 + 4.0, x1 - 3.0, n_bound)
    for b, label in zip(bounds, tk, strict=True):
        ax.plot([b, b], [8.0, y_top + 1.0], color=_EDGE, lw=0.8, ls=(0, (2, 2)))
        _text(ax, b, y_top + 2.3, label, ha="center", fontsize=6.6)
    patients = [
        ("A", y_top - 4.0, (bounds[0] + bounds[1]) / 2, "event"),
        ("B", y_top - 11.0, (bounds[1] + bounds[2]) / 2, "censored"),
        ("C", y_top - 18.0, x1, "followed"),
    ]
    for name, y, t, kind in patients:
        end = x1 if kind == "event" else t
        ax.plot([x0, end], [y, y], color=_INK_2, lw=1.0)
        if kind == "event":
            ax.plot([t], [y], marker="o", color=_PERM[0], markersize=4.5)
            _text(
                ax, t, y + 1.8, "conversión", ha="center", fontsize=6.2, color=_PERM[0]
            )
            _text(ax, x1 + 0.3, y, "$C_A$", fontsize=6.2, color=_INK_2)
        elif kind == "censored":
            ax.plot([t], [y], marker="o", mfc="white", mec=_INK_2, markersize=4.5)
            _text(ax, t, y + 1.8, "censura", ha="center", fontsize=6.2, color=_INK_2)
        _text(ax, x0 - 1.2, y, name, ha="center", fontsize=7, fontweight="bold")
    _text(
        ax,
        x0,
        5.5,
        f"{tk[0]}…{tk[-1]}: cuantiles de los tiempos de evento\ndel entrenamiento "
        f"(K = {n['interval_K']}). Pacientes ilustrativos.\nLa conversora A sigue en "
        "riesgo hasta el fin de los datos.",
        va="top",
        fontsize=6.2,
        color=_INK_2,
    )
    # Right: the pooled table.
    tx, col_w, row_h = 29.0, [5.0, 5.5, 13.0, 5.0], 2.25
    headers = ["paciente", "$t_k$", "proteínas", "$Y_{ik}$"]
    rows = []
    for k in range(n_bound):
        rows.append(("A", tk[k], "…", "1" if k >= 1 else "0"))
    for k in range(n_bound):
        rows.append(
            ("B", tk[k], "…", "0")
            if k <= 1
            else ("B", tk[k], "sin fila: censurado", "")
        )
    rows.append(("C", f"{tk[0]}…{tk[-1]}", "…", "0"))
    y = y_top + 1.5
    xs = np.cumsum([tx, *col_w[:-1]])
    ax.add_patch(
        Rectangle(
            (xs[1], y - row_h * (len(rows) + 1) + 0.3),
            col_w[1],
            row_h * (len(rows) + 1),
            facecolor=_EXPERT[1],
            edgecolor="none",
        )
    )
    for xh, label, w in zip(xs, headers, col_w, strict=True):
        _text(ax, xh + w / 2, y, label, ha="center", fontsize=6.6, fontweight="bold")
    ax.plot([tx, tx + sum(col_w)], [y - row_h / 2, y - row_h / 2], color=_INK_2, lw=0.6)
    for i, (p, t, prot, lab) in enumerate(rows, start=1):
        yy = y - i * row_h
        missing = prot.startswith("sin fila")
        color = _INK_2 if missing else _INK
        style = "italic" if missing else "normal"
        _text(ax, xs[0] + col_w[0] / 2, yy, p, ha="center", fontsize=6.4, color=color)
        _text(ax, xs[1] + col_w[1] / 2, yy, t, ha="center", fontsize=6.4, color=color)
        _text(
            ax,
            xs[2] + col_w[2] / 2,
            yy,
            prot,
            ha="center",
            fontsize=6.4,
            color=color,
            style=style,
        )
        _text(ax, xs[3] + col_w[3] / 2, yy, lab, ha="center", fontsize=6.4)
    _text(
        ax,
        tx,
        y - (len(rows) + 1) * row_h - 1.0,
        f"Tabla conjunta: $t_k$ es la columna {n['time_position']} y la ven todos "
        f"los miembros\n({n['n_estimators_35']} en TabPFN-3.5, {n['n_estimators_25']} "
        "en RealTabPFN-2.5). Una fila por paciente y\nfrontera con "
        r"$t_k < C_i$; $Y_{ik} = 1(T_i \leq t_k)$; los censurados no son negativos.",
        va="top",
        fontsize=6.2,
        color=_INK_2,
    )
    _text(
        ax,
        tx,
        2.0,
        r"$\hat S(t_k \mid x) = 1 - \max_{l \leq k}\, \hat p(x, t_l)$;   "
        r"riesgo $= \frac{1}{K-1}\sum_k \{1 - \hat S(t_k \mid x)\}$",
        fontsize=6.6,
    )
    _save(fig, path, preview)


# -----------------------------------------------------------------------------
# Run.
# -----------------------------------------------------------------------------

_DRAWERS = {
    "study_design": draw_study_design,
    "nested_cv": draw_nested_cv,
    "pathway_ae": draw_pathway_ae,
    "mask_construction": draw_mask_construction,
    "tabpfn_intervals": draw_tabpfn_intervals,
}


def run(cfg: DictConfig) -> dict[str, Any]:
    """Draw the five diagrams and write the log; return the numbers used."""
    md = cfg.method_diagrams
    numbers = collect_numbers(cfg)
    preview = Path(str(md.preview_png_dir)) if md.preview_png_dir else None
    for name, draw in _DRAWERS.items():
        draw(numbers, Path(str(md.figures[name])), preview)
    lines = [
        "Method diagrams (outcome-free, pre-G0)",
        "=" * 52,
        f"Run (UTC)      : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git SHA (HEAD) : {_resolve_git_sha()}",
        "Figures        : "
        + ", ".join(Path(str(md.figures[k])).name for k in _DRAWERS),
        "Sources        : mask files (sha256 checked), " "fold_pipeline_audit.csv,",
        "                 configs/model/tabpfn.yaml, " "configs/base.yaml",
        "                 (splits) and the `design` block of "
        "configs/method_diagrams.yaml (ADRs).",
        "",
        "Numbers shown",
        "-" * 52,
    ]
    lines += [f"  {key:<22} {value}" for key, value in numbers.items()]
    log_path = Path(md.log)
    ensure_dir(log_path.parent)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Method diagrams written: %d figures", len(_DRAWERS))
    return numbers


@hydra.main(version_base=None, config_path="../configs", config_name="method_diagrams")
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run(cfg)


if __name__ == "__main__":
    main()
