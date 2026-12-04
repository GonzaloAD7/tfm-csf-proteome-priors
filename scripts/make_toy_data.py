"""Entry point: write a random toy dataset in the layout of the real raw files.

The ADNI data behind this project (the ADNIMERGE clinical table and the CSF
SomaScan 7K matrix with its analyte manifest) are available only on request
and can never be shared. This script writes **purely random data** with the
file names, columns and value formats of the three raw files the pipeline
reads, plus random pathway definitions in the layout of the pathway download,
so that the pipeline can be run end to end without them
(``scripts/run_toy_pipeline.py``; ``docs/toy_data.md``). Nothing in these files
comes from, or describes, any participant, and results computed on them mean
nothing.

Reads ``configs/toy_data.yaml`` (block ``toy``) and writes under ``toy.root``
(``data/toy`` by default):

* ``raw/adni/`` — the ADNIMERGE table, the SomaScan matrix and the analyte
  manifest, under the file names of ``configs/data/adni.yaml``, plus a
  ``README.md`` (the loaders read plain CSV, so the files themselves carry no
  comment).
* ``external/pathways/`` — KEGG- and Reactome-like GMT files of random
  pathways over the toy gene symbols, the UniProt → gene-symbol table
  (``id_mapping.parquet``) and ``MANIFEST.json``.
* ``README.md``, a ``.gitignore`` that ignores the whole folder, and the marker
  file ``TOY_DATA`` that the toy runner checks before it cleans the folder.

How the data are simulated (all of it random; see ``configs/toy_data.yaml``):

* **Participants.** Baseline MCI participants, split into converters and
  participants censored after at least 730 days (together, exactly the 339 of
  the main cohort that the split builder requires, ADR-0009), censored with a
  shorter follow-up, without any post-baseline diagnosis, with a CSF sample
  only at month 12 or without any; plus CN and AD participants. Each has two
  latent factors: a *risk* factor, which makes conversion likelier and
  earlier and the cognitive decline faster, and a *dominant-axis* factor
  correlated with it, which drives total tau and a third of the proteome.
* **Visits.** Scheduled visits from baseline to month 120, with interim visits
  that sometimes lack a diagnosis, study phases by date and every date before
  the end of the toy snapshot. Converters are diagnosed with dementia at a
  scheduled visit and some keep visits afterwards.
* **CSF and cognition.** Elecsys-like Aβ42, total tau and pTau181 at baseline
  (Aβ42 above 1,700 written as ``">1700"``, ADR-0018), and CDR-SB, ADAS13,
  MMSE, FAQ, RAVLT and hippocampal volume per visit.
* **Proteome.** 7,005 human protein aptamers (the number the loader requires,
  ADR-0004/0005) plus a few non-human or non-protein analytes. log2 RFU =
  protein mean + protein scale × (dominant axis + risk factor on a few
  proteins + one factor per co-expression module + noise) + plate effect;
  about 2% of the cells are empty. Every pathway is built around one module,
  so pathways are coherent, and a few modules carry part of the risk.

The output is a deterministic function of ``toy.seed`` and the sizes. Before
writing, the cohort builder is run in memory on the toy tables, and the
script stops if the cohort does not have the planned size and events.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
# The timestamped logs of this script go to data/toy/logs (unless
# TFM_LOG_DIR is already set), never to the project's reports/.
os.environ.setdefault("TFM_LOG_DIR", str(_ROOT / "data" / "toy" / "logs"))

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from tfm.data.adni import build_cohort_from_tables  # noqa: E402
from tfm.utils.io import ensure_dir  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

#: Participant groups, in the order their counts are read from the config.
GROUPS: tuple[str, ...] = (
    "converter",
    "censored",
    "short",
    "none",
    "late",
    "nosample",
    "cn",
    "ad",
)
#: Config key of each group's count (``toy.participants``).
_GROUP_KEYS: dict[str, str] = {
    "converter": "mci_converters",
    "censored": "mci_censored",
    "short": "mci_short_followup",
    "none": "mci_no_followup",
    "late": "mci_late_sample",
    "nosample": "mci_no_sample",
    "cn": "cn",
    "ad": "ad",
}
#: Groups with a baseline diagnosis of MCI (EMCI or LMCI).
_MCI_GROUPS: frozenset[str] = frozenset(
    {"converter", "censored", "short", "none", "late", "nosample"}
)
#: Average days per month (ADNIMERGE's month arithmetic).
DAYS_PER_MONTH: float = 30.4375
#: Days per year of ADNIMERGE's ``Years_bl``.
DAYS_PER_YEAR: float = 365.25
#: Metadata columns of the SomaScan matrix, in the order of the real file.
MATRIX_METADATA_COLUMNS: tuple[str, ...] = (
    "RID",
    "EXAMDATE",
    "GUSPECID",
    "Somalogic_Barcode_A",
    "VISCODE2",
    "ExtIdentifier",
    "PlateId",
)
#: ADNIMERGE columns written (the ones the pipeline reads).
ADNIMERGE_COLUMNS: tuple[str, ...] = (
    "RID",
    "COLPROT",
    "VISCODE",
    "EXAMDATE",
    "DX_bl",
    "AGE",
    "PTGENDER",
    "PTEDUCAT",
    "APOE4",
    "ABETA",
    "TAU",
    "PTAU",
    "CDRSB",
    "ADAS13",
    "MMSE",
    "RAVLT_immediate",
    "FAQ",
    "Hippocampus",
    "DX",
    "Years_bl",
)
#: Dilution groups of the analytes and their shares.
_DILUTIONS: tuple[str, ...] = ("0.005", "0.5", "20")
_DILUTION_PROBS: tuple[float, ...] = (0.05, 0.15, 0.80)
#: Organism and type of the analytes the loader drops, cycled.
_EXCLUDED_KINDS: tuple[tuple[str, str], ...] = (
    ("Mouse", "Protein"),
    ("Human", "Hybridization Control Elution"),
    ("Bacteria", "Protein"),
)
#: Marker file that identifies a toy folder.
MARKER_FILE: str = "TOY_DATA"

_TOY_NOTICE = (
    "These files contain purely random data generated by "
    "`scripts/make_toy_data.py`. They have no relation to any participant, "
    "study or real measurement: they only reproduce the layout (file names, "
    "columns and value formats) of the files the pipeline reads, so that the "
    "pipeline can be run without the ADNI data. Results computed on them mean "
    "nothing."
)


@dataclass(frozen=True)
class ToyTables:
    """The toy tables in memory, before they are written.

    Attributes:
        adnimerge: Longitudinal clinical table (ADNIMERGE layout).
        matrix: SomaScan matrix: metadata columns, then one RFU column per
            analyte (named by the manifest's ``Analytes``).
        manifest: Analyte manifest, one row per matrix analyte column.
        id_mapping: UniProt → gene-symbol table of the pathway download.
        gmt: Source (``"kegg"``/``"reactome"``) → GMT rows
            ``(pathway_id, name, gene symbols)``.
        people: One row per participant with the simulated latent values
            (internal; never written).
    """

    adnimerge: pd.DataFrame
    matrix: pd.DataFrame
    manifest: pd.DataFrame
    id_mapping: pd.DataFrame
    gmt: dict[str, list[tuple[str, str, list[str]]]]
    people: pd.DataFrame


@dataclass(frozen=True)
class ToySummary:
    """What :func:`write_toy_dataset` wrote (aggregates only).

    Attributes:
        root: The toy folder.
        files: Logical name → path of every file written.
        n_participants: Participants in the ADNIMERGE table.
        n_samples: Rows of the SomaScan matrix.
        n_analytes: Analyte columns of the matrix (kept + excluded).
        n_cohort: Patients of the main cohort (cohort builder, in memory).
        n_events: Converters among them.
        n_pathways: Pathways written (both GMT files).
    """

    root: Path
    files: dict[str, Path]
    n_participants: int
    n_samples: int
    n_analytes: int
    n_cohort: int
    n_events: int
    n_pathways: int


# -----------------------------------------------------------------------------
# Config helpers.
# -----------------------------------------------------------------------------


def _plain(cfg: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    """The toy block as a plain resolved dict."""
    if isinstance(cfg, DictConfig):
        out = OmegaConf.to_container(cfg, resolve=True)
        assert isinstance(out, dict)
        return {str(k): v for k, v in out.items()}
    return dict(cfg)


def group_counts(participants: Mapping[str, Any]) -> dict[str, int]:
    """Number of participants of each group, checked.

    Raises:
        ValueError: If a count is negative or the main cohort is empty.
    """
    counts = {g: int(participants[_GROUP_KEYS[g]]) for g in GROUPS}
    if any(v < 0 for v in counts.values()):
        raise ValueError(f"Participant counts must be >= 0, got {counts}.")
    if counts["converter"] < 1 or counts["censored"] < 1:
        raise ValueError("The main cohort needs converters and censored patients.")
    return counts


def _child_rngs(seed: int, n: int) -> list[np.random.Generator]:
    """``n`` independent generators derived from one seed."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


# -----------------------------------------------------------------------------
# Participants and visits.
# -----------------------------------------------------------------------------


def simulate_people(
    rng: np.random.Generator, participants: Mapping[str, Any]
) -> pd.DataFrame:
    """Draw the participants, their group and their latent factors.

    Converters are the main-cohort patients with the highest noisy risk score,
    so conversion depends on the risk factor, APOE4 and age.

    Args:
        rng: Random generator.
        participants: The ``toy.participants`` block.

    Returns:
        One row per participant, sorted by ``RID``: ``RID``, ``group``,
        ``dx_bl``, ``sex``, ``age``, ``education``, ``apoe4``, ``z_risk``,
        ``z_tau``.
    """
    counts = group_counts(participants)
    n = sum(counts.values())
    if n >= 9_000:
        raise ValueError(f"At most 8,999 participants, got {n}.")
    rids = np.sort(rng.choice(np.arange(1, 10_000), size=n, replace=False))
    main = counts["converter"] + counts["censored"]
    other = [g for g in GROUPS if g not in ("converter", "censored")]
    labels = np.array(
        ["main"] * main + [g for g in other for _ in range(counts[g])], dtype=object
    )
    labels = labels[rng.permutation(n)]

    apoe4 = rng.choice(3, size=n, p=np.asarray(participants["apoe4_probs"], float))
    age = np.clip(rng.normal(73.0, 7.0, size=n), 55.0, 90.0).round(1)
    sex = np.where(rng.random(n) < 0.57, "Male", "Female")
    education = rng.choice(np.arange(8, 21), size=n, p=_education_probs())
    z_risk = rng.normal(size=n) + 0.35 * (apoe4 > 0)
    z_risk = z_risk + np.where(labels == "cn", -1.0, 0.0)
    z_risk = z_risk + np.where(labels == "ad", 1.2, 0.0)
    z_tau = 0.4 * z_risk + np.sqrt(1.0 - 0.16) * rng.normal(size=n)

    group = labels.copy()
    in_main = np.flatnonzero(labels == "main")
    score = (
        0.9 * z_risk[in_main]
        + 0.5 * (apoe4[in_main] > 0)
        + 0.2 * (age[in_main] - 73.0) / 7.0
        + rng.normal(size=in_main.size)
    )
    order = in_main[np.argsort(-score, kind="stable")]
    group[order[: counts["converter"]]] = "converter"
    group[order[counts["converter"] :]] = "censored"

    is_mci = np.isin(group, list(_MCI_GROUPS))
    logit = np.log(participants["lmci_fraction"] / (1 - participants["lmci_fraction"]))
    p_lmci = 1.0 / (1.0 + np.exp(-(logit + 0.8 * z_risk)))
    dx_bl = np.where(rng.random(n) < p_lmci, "LMCI", "EMCI").astype(object)
    dx_bl[~is_mci] = np.where(group[~is_mci] == "cn", "CN", "AD")
    return pd.DataFrame(
        {
            "RID": rids.astype(int),
            "group": group.astype(str),
            "dx_bl": dx_bl.astype(str),
            "sex": sex,
            "age": age,
            "education": education.astype(int),
            "apoe4": apoe4.astype(int),
            "z_risk": z_risk,
            "z_tau": z_tau,
        }
    )


def _education_probs() -> np.ndarray:
    """Probabilities of 8 … 20 years of education (peaked at 16)."""
    years = np.arange(8, 21)
    weights = np.exp(-0.5 * ((years - 16.0) / 2.5) ** 2)
    return weights / weights.sum()


def _visit_plan(
    rng: np.random.Generator,
    person: pd.Series,
    months: list[int],
    followup: Mapping[str, Any],
) -> list[tuple[int, str | None]]:
    """Scheduled visits of one participant: ``(month, diagnosis or None)``.

    The diagnosis is ``None`` at interim visits that lack one; the conversion
    visit and the last visit always carry a diagnosis.
    """
    group = str(person["group"])
    interim = {int(m) for m in followup["interim_months"]}
    n_post = 0
    conversion_index: int | None = None
    if group == "converter":
        median = float(followup["median_conversion_days"])
        t = median * np.exp(
            -0.35 * float(person["z_risk"])
            + float(followup["conversion_log_sd"]) * rng.normal()
        )
        t = float(np.clip(t, 170.0, months[-2] * DAYS_PER_MONTH))
        conversion_index = next(
            k for k, m in enumerate(months) if k >= 1 and m * DAYS_PER_MONTH >= t
        )
        n_post = int(rng.choice(5, p=[0.25, 0.3, 0.2, 0.15, 0.1]))
        last = min(conversion_index + n_post, len(months) - 1)
    elif group == "censored":
        candidates = [k for k, m in enumerate(months) if m >= 24]
        weights = np.linspace(1.6, 0.6, len(candidates))
        last = int(rng.choice(candidates, p=weights / weights.sum()))
    elif group == "short":
        last = int(rng.choice([k for k, m in enumerate(months) if 0 < m < 24]))
    elif group == "none":
        return [(0, "MCI")] + ([(months[1], None)] if rng.random() < 0.5 else [])
    elif group in ("late", "nosample"):
        last = int(rng.choice([k for k, m in enumerate(months) if 24 <= m <= 72]))
    elif group == "cn":
        last = int(rng.choice([k for k, m in enumerate(months) if 12 <= m <= 48]))
    else:  # "ad"
        last = int(rng.choice([k for k, m in enumerate(months) if 6 <= m <= 24]))

    base_dx = {"cn": "CN", "ad": "Dementia"}.get(group, "MCI")
    reverter = bool(person.get("reverter", False))
    plan: list[tuple[int, str | None]] = []
    for k in range(last + 1):
        month = months[k]
        dx: str | None = base_dx
        if conversion_index is not None and k >= conversion_index:
            dx = "Dementia"
        elif reverter and k >= max(1, last - 1):
            dx = "CN"
        keep_dx = k in (0, last) or k == conversion_index
        if month in interim and not keep_dx and rng.random() < 0.5:
            dx = None
        plan.append((month, dx))
    return plan


def _visit_days(
    rng: np.random.Generator, plan: list[tuple[int, str | None]], min_days: int
) -> list[int]:
    """Days from baseline of the planned visits (jittered, strictly increasing).

    A last visit at month 24 or later is moved to at least ``min_days + 5``
    days, so the follow-up filter never depends on the jitter.
    """
    days: list[int] = []
    for k, (month, _) in enumerate(plan):
        day = (
            0 if k == 0 else int(round(month * DAYS_PER_MONTH + rng.integers(-15, 16)))
        )
        if days:
            day = max(day, days[-1] + 30)
        days.append(day)
    if plan[-1][0] >= 24:
        days[-1] = max(days[-1], min_days + 5)
    return days


def _phase(date: pd.Timestamp, phases: list[tuple[str, pd.Timestamp]]) -> str:
    """Study phase (COLPROT) of a visit date."""
    for name, end in phases:
        if date <= end:
            return name
    return phases[-1][0]


def _elecsys(value: float, upper: float) -> str:
    """Elecsys-like text value: the number, or ``">X"`` above the bound."""
    return f">{upper:g}" if value > upper else f"{value:.1f}"


def simulate_adnimerge(
    rng: np.random.Generator,
    people: pd.DataFrame,
    followup: Mapping[str, Any],
    csf: Mapping[str, Any],
    n_reverters: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The longitudinal clinical table and the CSF sample of each participant.

    Args:
        rng: Random generator.
        people: Output of :func:`simulate_people`.
        followup: The ``toy.followup`` block.
        csf: The ``toy.csf`` block.
        n_reverters: Censored main-cohort patients whose last visits are
            diagnosed as cognitively normal.

    Returns:
        ``(adnimerge, samples)``: the ADNIMERGE-layout table (columns
        :data:`ADNIMERGE_COLUMNS`) and one row per CSF sample with ``RID``,
        ``visit`` (``bl`` or ``m12``) and ``date``.
    """
    months = [int(m) for m in followup["visit_months"]]
    if months[0] != 0 or 12 not in months or months != sorted(months):
        raise ValueError("visit_months must be increasing, start at 0 and hold 12.")
    min_days = int(followup["min_followup_days"])
    first = pd.Timestamp(str(followup["first_baseline"]))
    data_end = pd.Timestamp(str(followup["data_end"]))
    phases = [(str(p["name"]), pd.Timestamp(str(p["end"]))) for p in followup["phases"]]
    upper = float(csf["abeta42_upper_bound"])

    people = people.copy()
    censored = np.flatnonzero(people["group"].to_numpy() == "censored")
    chosen = rng.choice(censored, size=min(n_reverters, censored.size), replace=False)
    people["reverter"] = False
    people.loc[people.index[chosen], "reverter"] = True

    rows: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    for _, person in people.iterrows():
        plan = _visit_plan(rng, person, months, followup)
        days = _visit_days(rng, plan, min_days)
        span = (data_end - first).days - days[-1] - 30
        if span <= 0:
            raise ValueError("The toy snapshot is too short for the visit plan.")
        baseline = first + pd.Timedelta(days=int(rng.integers(0, span)))
        rows.extend(_person_rows(rng, person, plan, days, baseline, phases, upper))
        group = str(person["group"])
        if group == "nosample":
            continue
        visit = "m12" if group == "late" else "bl"
        index = 0 if visit == "bl" else [m for m, _ in plan].index(12)
        samples.append(
            {
                "RID": int(person["RID"]),
                "visit": visit,
                "date": baseline + pd.Timedelta(days=days[index]),
            }
        )
    adnimerge = pd.DataFrame(rows, columns=list(ADNIMERGE_COLUMNS))
    _add_missing_scores(rng, adnimerge)
    return adnimerge, pd.DataFrame(samples)


def _person_rows(
    rng: np.random.Generator,
    person: pd.Series,
    plan: list[tuple[int, str | None]],
    days: list[int],
    baseline: pd.Timestamp,
    phases: list[tuple[str, pd.Timestamp]],
    upper: float,
) -> list[dict[str, Any]]:
    """ADNIMERGE rows of one participant."""
    group = str(person["group"])
    z = float(person["z_risk"])
    z_tau = float(person["z_tau"])
    shift = {"cn": -1.0, "ad": 2.5}.get(group, 0.0)
    slope = max(0.0, 0.25 + 0.45 * z + 0.25 * rng.normal())
    slope += {"converter": 0.4, "cn": -0.2, "ad": 1.2}.get(group, 0.0)
    slope = max(slope, 0.0)
    cdr0 = max(0.0, 1.5 + 0.6 * z + 1.2 * shift + 0.5 * rng.normal())
    adas0 = 15.0 + 3.5 * z + 6.0 * shift + 3.0 * rng.normal()
    mmse0 = 27.5 - 1.2 * z - 2.0 * shift + rng.normal()
    faq0 = max(0.0, 3.0 + 2.5 * z + 4.0 * shift + 2.0 * rng.normal())
    ravlt = 34.0 - 5.0 * z - 5.0 * shift + 6.0 * rng.normal()
    hippo0 = 6900.0 - 250.0 * z_tau - 250.0 * z - 500.0 * shift + 700.0 * rng.normal()
    atrophy = 80.0 + 60.0 * z + 25.0 * rng.normal()
    abeta = float(
        np.exp(6.95 - 0.35 * (person["apoe4"] > 0) - 0.25 * z + 0.4 * rng.normal())
    )
    tau = float(np.exp(5.45 + 0.35 * z_tau + 0.25 * rng.normal()))
    ptau = tau * float(np.exp(-2.35 + 0.12 * rng.normal()))

    rows: list[dict[str, Any]] = []
    converted_at: float | None = None
    for (month, dx), day in zip(plan, days, strict=True):
        years = day / DAYS_PER_YEAR
        if dx == "Dementia" and converted_at is None and group != "ad":
            converted_at = years
        extra = 0.0 if converted_at is None else 1.0 * (years - converted_at)
        cdr = cdr0 + slope * years + extra + 0.3 * rng.normal()
        date = baseline + pd.Timedelta(days=day)
        rows.append(
            {
                "RID": int(person["RID"]),
                "COLPROT": _phase(date, phases),
                "VISCODE": "bl" if month == 0 else f"m{month:02d}",
                "EXAMDATE": date.strftime("%Y-%m-%d"),
                "DX_bl": str(person["dx_bl"]),
                "AGE": float(person["age"]),
                "PTGENDER": str(person["sex"]),
                "PTEDUCAT": int(person["education"]),
                "APOE4": int(person["apoe4"]),
                "ABETA": _elecsys(abeta, upper) if month == 0 else None,
                "TAU": f"{tau:.1f}" if month == 0 else None,
                "PTAU": f"{ptau:.2f}" if month == 0 else None,
                "CDRSB": float(np.clip(np.round(2.0 * cdr) / 2.0, 0.0, 18.0)),
                "ADAS13": round(
                    float(np.clip(adas0 + 2.5 * (slope * years + extra), 0.0, 85.0)), 2
                ),
                "MMSE": float(
                    np.clip(np.round(mmse0 - 0.8 * (slope * years + extra)), 0.0, 30.0)
                ),
                "RAVLT_immediate": float(np.clip(np.round(ravlt - 2.0 * years), 0, 75)),
                "FAQ": float(
                    np.clip(np.round(faq0 + 1.5 * (slope * years + extra)), 0.0, 30.0)
                ),
                "Hippocampus": (
                    float(np.round(hippo0 - atrophy * years))
                    if rng.random() >= 0.2 or month == 0
                    else np.nan
                ),
                "DX": dx,
                "Years_bl": round(years, 4),
            }
        )
    return rows


def _add_missing_scores(rng: np.random.Generator, adnimerge: pd.DataFrame) -> None:
    """Blank a few baseline scores, as in any clinical table (in place)."""
    baseline = np.flatnonzero(adnimerge["VISCODE"].to_numpy() == "bl")
    for column in ("ADAS13", "FAQ"):
        rows = rng.choice(baseline, size=min(2, baseline.size), replace=False)
        adnimerge.loc[rows, column] = np.nan


# -----------------------------------------------------------------------------
# Analytes, genes and pathways.
# -----------------------------------------------------------------------------


def gene_symbol(index: int) -> str:
    """Toy gene symbol of gene ``index`` (0-based)."""
    return f"TG{index + 1:04d}"


def uniprot_id(index: int) -> str:
    """Toy UniProt-like accession of gene ``index`` (0-based)."""
    return f"X{index + 1:05d}"


def simulate_manifest(
    rng: np.random.Generator, proteome: Mapping[str, Any]
) -> tuple[pd.DataFrame, np.ndarray]:
    """The analyte manifest and the primary gene of every analyte.

    Args:
        rng: Random generator.
        proteome: The ``toy.proteome`` block.

    Returns:
        ``(manifest, primary_gene)``: the manifest (human protein analytes
        first, then the excluded ones) and, per manifest row, the index of its
        first gene (``-1`` for analytes without a gene and excluded ones).
    """
    n_apt = int(proteome["n_aptamers"])
    n_genes = int(proteome["n_genes"])
    n_excl = int(proteome["n_excluded"])
    n_multi = int(proteome["n_multi_gene"])
    n_ungene = int(proteome["n_ungeneable"])
    n_from_uniprot = int(proteome["n_symbol_from_uniprot"])
    if not 1 <= n_genes <= min(n_apt, 9_999):
        raise ValueError("n_genes must be between 1 and min(n_aptamers, 9,999).")
    if n_multi + n_ungene + n_from_uniprot > n_apt:
        raise ValueError("Too many special aptamers for n_aptamers.")

    genes = np.concatenate(
        [np.arange(n_genes), rng.integers(0, n_genes, size=n_apt - n_genes)]
    )
    genes = genes[rng.permutation(n_apt)]
    special = rng.permutation(n_apt)
    multi = set(special[:n_multi].tolist())
    ungene = set(special[n_multi : n_multi + n_ungene].tolist())
    from_uniprot = set(
        special[n_multi + n_ungene : n_multi + n_ungene + n_from_uniprot].tolist()
    )

    rows: list[dict[str, Any]] = []
    primary = np.full(n_apt + n_excl, -1, dtype=int)
    dilution = rng.choice(len(_DILUTIONS), size=n_apt + n_excl, p=_DILUTION_PROBS)
    for j in range(n_apt + n_excl):
        seq_id = f"{10000 + j}-{1 + (j * 7) % 89}"
        organism, kind = "Human", "Protein"
        gene_ids: list[int] = []
        if j >= n_apt:
            organism, kind = _EXCLUDED_KINDS[(j - n_apt) % len(_EXCLUDED_KINDS)]
        elif j not in ungene:
            gene_ids = [int(genes[j])]
            if j in multi:
                other = int(rng.integers(0, n_genes - 1))
                gene_ids.append(other + (other >= gene_ids[0]))
            primary[j] = gene_ids[0]
        symbols = "|".join(gene_symbol(g) for g in gene_ids)
        target = symbols.split("|")[0] if symbols else f"analyte {j + 1}"
        rows.append(
            {
                "Analytes": "seq." + seq_id.replace("-", "."),
                "SeqId": seq_id,
                "SeqIdVersion": int(rng.integers(1, 4)),
                "SomaId": f"SL9{j:05d}",
                "TargetFullName": f"Toy protein {target}",
                "Target": f"Toy {target}",
                "UniProt": "|".join(uniprot_id(g) for g in gene_ids),
                "EntrezGeneID": "|".join(str(900_001 + g) for g in gene_ids),
                "EntrezGeneSymbol": "" if j in from_uniprot else symbols,
                "Organism": organism,
                "Units": "RFU",
                "Type": kind,
                "Dilution": _DILUTIONS[int(dilution[j])],
                "NormGroup": _DILUTIONS[int(dilution[j])],
            }
        )
    return pd.DataFrame(rows), primary


def simulate_pathways(
    rng: np.random.Generator, pathways: Mapping[str, Any], n_genes: int
) -> tuple[list[np.ndarray], list[int], dict[str, list[tuple[str, str, list[str]]]]]:
    """Co-expression modules of genes and random pathways built on them.

    Args:
        rng: Random generator.
        pathways: The ``toy.pathways`` block.
        n_genes: Number of toy genes.

    Returns:
        ``(modules, risk_modules, gmt)``: the gene indices of each module, the
        modules that carry part of the risk factor, and the GMT rows of each
        source (``"kegg"``, ``"reactome"``).
    """
    n_modules = int(pathways["n_modules"])
    low, high = (int(v) for v in pathways["module_size_range"])
    sizes = rng.integers(low, high + 1, size=n_modules)
    if sizes.sum() > n_genes:
        raise ValueError(
            f"The modules need {int(sizes.sum())} genes but there are {n_genes}."
        )
    order = rng.permutation(n_genes)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    modules = [np.sort(order[s : s + k]) for s, k in zip(starts, sizes, strict=True)]
    n_risk = min(int(pathways["n_risk_modules"]), n_modules)
    risk_modules = sorted(rng.choice(n_modules, size=n_risk, replace=False).tolist())

    gene_sets: list[np.ndarray] = []
    lo_k, hi_k = (int(v) for v in pathways["pathways_per_module"])
    lo_f, hi_f = (float(v) for v in pathways["core_fraction_range"])
    extra = float(pathways["random_extra_fraction"])
    for module in modules:
        for _ in range(int(rng.integers(lo_k, hi_k + 1))):
            n_core = max(5, int(round(rng.uniform(lo_f, hi_f) * module.size)))
            core = rng.choice(module, size=min(n_core, module.size), replace=False)
            extras = rng.choice(n_genes, size=int(round(extra * core.size)))
            gene_sets.append(np.union1d(core, extras))
    base = list(gene_sets)
    for _ in range(int(pathways["n_too_small"])):
        gene_sets.append(rng.choice(n_genes, size=3, replace=False))
    for _ in range(int(pathways["n_too_large"])):
        union = np.array([], dtype=int)
        for m in rng.permutation(n_modules):
            union = np.union1d(union, modules[m])
            if union.size >= 260:
                break
        gene_sets.append(union)
    for _ in range(int(pathways["n_duplicates"])):
        gene_sets.append(base[int(rng.integers(len(base)))].copy())
    for _ in range(int(pathways["n_nested"])):
        parent = base[int(rng.integers(len(base)))]
        size = max(5, int(round(rng.uniform(0.4, 0.7) * parent.size)))
        size = min(size, parent.size)
        gene_sets.append(np.sort(rng.choice(parent, size=size, replace=False)))

    order = rng.permutation(len(gene_sets))
    n_kegg = int(round(float(pathways["kegg_fraction"]) * len(gene_sets)))
    gmt: dict[str, list[tuple[str, str, list[str]]]] = {"kegg": [], "reactome": []}
    for rank, k in enumerate(order):
        members = [gene_symbol(int(g)) for g in np.sort(gene_sets[k])]
        if rank < n_kegg:
            gmt["kegg"].append(
                (f"hsa9{rank + 1:04d}", f"Toy KEGG pathway {rank + 1:03d}", members)
            )
        else:
            number = rank - n_kegg + 1
            gmt["reactome"].append(
                (f"R-HSA-9{number:06d}", f"Toy Reactome pathway {number:03d}", members)
            )
    return modules, risk_modules, gmt


# -----------------------------------------------------------------------------
# Proteome.
# -----------------------------------------------------------------------------


def simulate_log2(
    rng: np.random.Generator,
    samples: pd.DataFrame,
    primary_gene: np.ndarray,
    modules: list[np.ndarray],
    risk_modules: list[int],
    n_genes: int,
    proteome: Mapping[str, Any],
) -> np.ndarray:
    """log2 RFU of every sample and analyte (before the empty cells).

    Args:
        rng: Random generator.
        samples: One row per sample with ``z_risk``, ``z_tau`` and ``plate``
            (integer plate index).
        primary_gene: Per analyte, its first gene (``-1`` if none).
        modules: Gene indices of each co-expression module.
        risk_modules: Modules whose factor carries part of the risk factor.
        n_genes: Number of toy genes.
        proteome: The ``toy.proteome`` block.

    Returns:
        Array ``(n_samples, n_analytes)`` of log2 values.
    """
    n_s, p = len(samples), primary_gene.size
    z_risk = samples["z_risk"].to_numpy(float)
    z_tau = samples["z_tau"].to_numpy(float)
    plate = samples["plate"].to_numpy(int)
    n_plates = int(plate.max()) + 1

    module_of_gene = np.full(n_genes, -1, dtype=int)
    for m, genes in enumerate(modules):
        module_of_gene[genes] = m
    module = np.where(
        primary_gene >= 0, module_of_gene[np.maximum(primary_gene, 0)], -1
    )

    factors = rng.normal(size=(n_s, len(modules)))
    for m in risk_modules:
        factors[:, m] = 0.6 * z_risk + 0.8 * factors[:, m]
    on_axis = rng.random(p) < float(proteome["dominant_axis_share"])
    a_tau = np.where(
        on_axis,
        rng.normal(float(proteome["dominant_axis_loading"]), 0.15, size=p),
        rng.normal(0.0, 0.08, size=p),
    )
    a_risk = np.zeros(p)
    n_risk = min(int(proteome["n_risk_proteins"]), p)
    chosen = rng.choice(p, size=n_risk, replace=False)
    signs = np.where(rng.random(n_risk) < 0.6, 1.0, -1.0)
    a_risk[chosen] = signs * float(proteome["risk_loading"])
    a_module = np.where(
        module >= 0, float(proteome["module_loading"]) * rng.uniform(0.7, 1.3, p), 0.0
    )

    signal = np.outer(z_tau, a_tau) + np.outer(z_risk, a_risk)
    has_module = module >= 0
    signal[:, has_module] += factors[:, module[has_module]] * a_module[has_module]
    signal += float(proteome["noise_sd"]) * rng.normal(size=(n_s, p))

    lo_mu, hi_mu = (float(v) for v in proteome["log2_mean_range"])
    lo_sd, hi_sd = (float(v) for v in proteome["log2_scale_range"])
    mean = rng.uniform(lo_mu, hi_mu, size=p)
    scale = rng.uniform(lo_sd, hi_sd, size=p)
    plate_sd = float(proteome["plate_sd"])
    plate_effect = rng.normal(0.0, 0.1, size=(n_plates, 1)) + rng.normal(
        0.0, plate_sd, size=(n_plates, p)
    )
    return mean + scale * signal + plate_effect[plate]


def simulate_matrix(
    rng: np.random.Generator,
    people: pd.DataFrame,
    samples: pd.DataFrame,
    manifest: pd.DataFrame,
    primary_gene: np.ndarray,
    modules: list[np.ndarray],
    risk_modules: list[int],
    proteome: Mapping[str, Any],
) -> pd.DataFrame:
    """The SomaScan matrix: metadata columns and one RFU column per analyte.

    Args:
        rng: Random generator.
        people: Output of :func:`simulate_people`.
        samples: CSF samples (``RID``, ``visit``, ``date``).
        manifest: Output of :func:`simulate_manifest`.
        primary_gene: Per manifest row, its first gene (``-1`` if none).
        modules: Gene indices of each co-expression module.
        risk_modules: Modules whose factor carries part of the risk factor.
        proteome: The ``toy.proteome`` block.

    Returns:
        The matrix, one row per sample in ``RID`` order.
    """
    samples = samples.sort_values("RID").reset_index(drop=True)
    latent = people.set_index("RID").loc[samples["RID"], ["z_risk", "z_tau"]]
    n_s = len(samples)
    n_plates = int(proteome["n_plates"])
    weights = rng.dirichlet(np.full(n_plates, 2.0))
    plate = rng.choice(n_plates, size=n_s, p=weights)
    frame = latent.reset_index(drop=True).assign(plate=plate)
    log2 = simulate_log2(
        rng,
        frame,
        primary_gene,
        modules,
        risk_modules,
        int(proteome["n_genes"]),
        proteome,
    )
    rfu = np.round(np.exp2(log2), 1)
    rfu[rng.random(rfu.shape) < float(proteome["nan_rate"])] = np.nan

    ids = np.arange(1, n_s + 1)
    meta = pd.DataFrame(
        {
            "RID": samples["RID"].astype(int).to_numpy(),
            "EXAMDATE": samples["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "GUSPECID": [f"TOY{k:06d}" for k in ids],
            "Somalogic_Barcode_A": [f"{9_000_000_000 + k}" for k in ids],
            "VISCODE2": samples["visit"].to_numpy(),
            "ExtIdentifier": [f"EXT-{k:06d}" for k in ids],
            "PlateId": [f"P{9_100_001 + int(k):07d}" for k in plate],
        }
    )
    values = pd.DataFrame(rfu, columns=manifest["Analytes"].tolist())
    return pd.concat([meta, values], axis=1)


# -----------------------------------------------------------------------------
# Assembly, checks and writing.
# -----------------------------------------------------------------------------


def simulate_toy_tables(toy: DictConfig | Mapping[str, Any]) -> ToyTables:
    """Every toy table, in memory.

    Args:
        toy: The ``toy`` config block.

    Returns:
        The tables (nothing is written).
    """
    cfg = _plain(toy)
    people_rng, visit_rng, manifest_rng, pathway_rng, matrix_rng = _child_rngs(
        int(cfg["seed"]), 5
    )
    participants = cfg["participants"]
    people = simulate_people(people_rng, participants)
    adnimerge, samples = simulate_adnimerge(
        visit_rng,
        people,
        cfg["followup"],
        cfg["csf"],
        int(participants["n_reverters"]),
    )
    proteome = cfg["proteome"]
    manifest, primary = simulate_manifest(manifest_rng, proteome)
    n_genes = int(proteome["n_genes"])
    modules, risk_modules, gmt = simulate_pathways(
        pathway_rng, cfg["pathways"], n_genes
    )
    matrix = simulate_matrix(
        matrix_rng, people, samples, manifest, primary, modules, risk_modules, proteome
    )
    id_mapping = pd.DataFrame(
        {
            "hgnc_id": [f"HGNC:TOY{g + 1}" for g in range(n_genes)],
            "uniprot": [uniprot_id(g) for g in range(n_genes)],
            "entrez_gene_symbol": [gene_symbol(g) for g in range(n_genes)],
        }
    )
    return ToyTables(
        adnimerge=adnimerge,
        matrix=matrix,
        manifest=manifest,
        id_mapping=id_mapping,
        gmt=gmt,
        people=people,
    )


def check_cohort(tables: ToyTables, followup: Mapping[str, Any]) -> tuple[int, int]:
    """Run the cohort builder on the toy tables and check its size.

    Args:
        tables: Output of :func:`simulate_toy_tables`.
        followup: The ``toy.followup`` block.

    Returns:
        ``(n_cohort, n_events)``.

    Raises:
        RuntimeError: If the cohort does not hold exactly the converters and
            the long-followed censored participants.
    """
    cohort_cfg = OmegaConf.create(
        {
            "cohort": {
                "baseline_dx_allowed": ["EMCI", "LMCI"],
                "min_censored_followup_days": int(followup["min_followup_days"]),
                "baseline_visit_code": "bl",
                "adnimerge_visit_col": "VISCODE",
            }
        }
    )
    matrix = tables.matrix
    baseline_rids = set(matrix.loc[matrix["VISCODE2"] == "bl", "RID"].astype(int))
    cohort = build_cohort_from_tables(tables.adnimerge, baseline_rids, cohort_cfg)
    groups = tables.people.set_index("RID")["group"]
    expected = set(groups.index[groups.isin(["converter", "censored"])].astype(int))
    converters = set(groups.index[groups == "converter"].astype(int))
    found = set(cohort["RID"].astype(int))
    found_events = set(cohort.loc[cohort["event"] == 1, "RID"].astype(int))
    if found != expected or found_events != converters:
        raise RuntimeError(
            f"The toy cohort has {len(found)} patients and {len(found_events)} "
            f"events; the plan has {len(expected)} and {len(converters)}."
        )
    return len(found), len(found_events)


def check_toy_root(root: Path) -> None:
    """Refuse a toy folder that is, or holds, one of the project's own folders.

    Args:
        root: The folder the toy data (and the toy run) would be written to.

    Raises:
        ValueError: If ``root`` is the project root, its ``data``, ``reports``
            or ``outputs`` folder, a folder above them, or a folder inside
            ``data/raw``, ``data/interim``, ``data/processed`` or
            ``data/external``.
    """
    resolved = Path(root).resolve()
    for protected in (_ROOT, _ROOT / "data", _ROOT / "reports", _ROOT / "outputs"):
        target = protected.resolve()
        if resolved == target or resolved in target.parents:
            raise ValueError(f"Refusing to use {resolved} as the toy folder.")
    for real in ("raw", "interim", "processed", "external"):
        target = (_ROOT / "data" / real).resolve()
        if resolved == target or target in resolved.parents:
            raise ValueError(f"Refusing to use {resolved} as the toy folder.")


def _write_text(path: Path, text: str) -> Path:
    """Write UTF-8 text with LF line endings."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def _write_csv(path: Path, frame: pd.DataFrame, float_format: str | None) -> Path:
    """Write a CSV with LF line endings."""
    ensure_dir(path.parent)
    frame.to_csv(path, index=False, float_format=float_format, lineterminator="\n")
    return path


def _write_gmt(path: Path, rows: list[tuple[str, str, list[str]]]) -> Path:
    """Write GMT rows (``id<TAB>name<TAB>members…``)."""
    lines = ["\t".join([pid, name, *members]) for pid, name, members in rows]
    return _write_text(path, "\n".join(lines) + "\n")


def _readme(summary_lines: list[str]) -> str:
    """Text of the top-level README of the toy folder."""
    return "\n".join(
        [
            "# Toy data (random)",
            "",
            _TOY_NOTICE,
            "",
            "Generated by `python scripts/make_toy_data.py`; run the pipeline on",
            "them with `python scripts/run_toy_pipeline.py` (see",
            "`docs/toy_data.md`). Everything under this folder is git-ignored and",
            "can be deleted at any time.",
            "",
            "Contents:",
            "",
            *summary_lines,
            "",
        ]
    )


def _raw_readme(files: Mapping[str, Any]) -> str:
    """Text of the README next to the raw toy CSV files."""
    return "\n".join(
        [
            "# Toy raw files (random)",
            "",
            _TOY_NOTICE,
            "",
            "The file names are those the data config expects "
            "(`configs/data/adni.yaml`):",
            "",
            f"* `{files['adnimerge']}`: longitudinal clinical table, one row per",
            "  visit (only the columns the pipeline reads).",
            f"* `{files['somascan_matrix']}`: CSF proteomics matrix, one row per",
            "  sample: seven metadata columns, then one RFU column per analyte.",
            f"* `{files['somascan_manifest']}`: one row per analyte of the matrix.",
            "",
        ]
    )


def write_toy_dataset(
    toy: DictConfig | Mapping[str, Any], root: Path | None = None
) -> ToySummary:
    """Simulate the toy tables, check the cohort and write every file.

    Args:
        toy: The ``toy`` config block.
        root: Output folder; ``toy.root`` if ``None``.

    Returns:
        What was written (aggregates only).

    Raises:
        ValueError: If the output folder is one of the project's own folders.
        RuntimeError: If the toy cohort does not have the planned size.
    """
    cfg = _plain(toy)
    out = Path(str(cfg["root"])) if root is None else Path(root)
    check_toy_root(out)
    tables = simulate_toy_tables(cfg)
    n_cohort, n_events = check_cohort(tables, cfg["followup"])

    names = cfg["files"]
    raw = ensure_dir(out / "raw" / "adni")
    pathways = ensure_dir(out / "external" / "pathways")
    files: dict[str, Path] = {
        "adnimerge": _write_csv(raw / str(names["adnimerge"]), tables.adnimerge, None),
        "somascan_matrix": _write_csv(
            raw / str(names["somascan_matrix"]), tables.matrix, "%.1f"
        ),
        "somascan_manifest": _write_csv(
            raw / str(names["somascan_manifest"]), tables.manifest, None
        ),
        "raw_readme": _write_text(raw / "README.md", _raw_readme(names)),
        "kegg_gmt": _write_gmt(pathways / str(names["kegg_gmt"]), tables.gmt["kegg"]),
        "reactome_gmt": _write_gmt(
            pathways / str(names["reactome_gmt"]), tables.gmt["reactome"]
        ),
    }
    id_mapping_path = pathways / "id_mapping.parquet"
    tables.id_mapping.to_parquet(id_mapping_path, index=False)
    files["id_mapping"] = id_mapping_path
    manifest = {
        "kegg_version": "toy (random pathways)",
        "reactome_version": "toy (random pathways)",
        "hgnc_download_date": "toy (random gene symbols)",
        "script_git_sha": "none",
        "generator": "scripts/make_toy_data.py",
        "seed": int(cfg["seed"]),
    }
    files["pathway_manifest"] = _write_text(
        pathways / "MANIFEST.json", json.dumps(manifest, indent=2) + "\n"
    )
    n_pathways = len(tables.gmt["kegg"]) + len(tables.gmt["reactome"])
    n_analytes = len(tables.manifest)
    summary_lines = [
        f"* `raw/adni/`: {tables.adnimerge['RID'].nunique()} participants, "
        f"{len(tables.adnimerge)} visits; {len(tables.matrix)} CSF samples x "
        f"{n_analytes} analytes.",
        f"* Main cohort (cohort builder): {n_cohort} patients, {n_events} "
        "converters.",
        f"* `external/pathways/`: {len(tables.gmt['kegg'])} KEGG-like and "
        f"{len(tables.gmt['reactome'])} Reactome-like random pathways over "
        f"{len(tables.id_mapping)} toy genes.",
        f"* Seed: {int(cfg['seed'])}.",
    ]
    files["readme"] = _write_text(out / "README.md", _readme(summary_lines))
    files["gitignore"] = _write_text(out / ".gitignore", "*\n")
    files["marker"] = _write_text(
        out / MARKER_FILE, "Random toy data written by scripts/make_toy_data.py.\n"
    )
    return ToySummary(
        root=out,
        files=files,
        n_participants=int(tables.adnimerge["RID"].nunique()),
        n_samples=len(tables.matrix),
        n_analytes=n_analytes,
        n_cohort=n_cohort,
        n_events=n_events,
        n_pathways=n_pathways,
    )


@hydra.main(version_base=None, config_path="../configs", config_name="toy_data")
def main(cfg: DictConfig) -> None:
    """Write the toy dataset."""
    set_all_seeds(int(cfg.seed))
    summary = write_toy_dataset(cfg.toy)
    logger.info(
        "Toy data written to %s: %d participants, %d samples x %d analytes, "
        "cohort %d patients (%d converters), %d pathways.",
        summary.root,
        summary.n_participants,
        summary.n_samples,
        summary.n_analytes,
        summary.n_cohort,
        summary.n_events,
        summary.n_pathways,
    )


if __name__ == "__main__":
    main()
