"""Local, offline TabPFN with pinned weights (ADR-0023).

Everything the pretrained arm needs before any model sees a patient:

* :func:`configure_tabpfn` points ``tabpfn`` at the pinned weight folder,
  switches off every download path and lifts the CPU row limit;
* :func:`verify_weights` checks the sha256 of each pinned weight file;
* :func:`block_network` refuses every non-loopback connection, so a run that
  finishes inside it is proof that it needed no network;
* :func:`build_classifier` builds a :class:`tabpfn.TabPFNClassifier` from a
  :class:`ModelSpec` (TabPFN-3.5 through ``create_default_for_version``,
  RealTabPFN-2.5 through ``model_path``) on the device and precision asked
  for (:func:`resolve_device`, :func:`resolve_precision`: ``cpu``, or
  ``mps`` on Apple silicon) and checks that the resolved weight file is the
  pinned one;
* :func:`machine_summary` describes the machine (chip, RAM, devices) for logs;
* :func:`member_column_coverage` and :func:`column_modality` read, after
  ``fit``, which ensemble members see a column and how the package typed it;
* :func:`make_synthetic_interval_table` builds a synthetic table shaped like
  the interval table (time column first). It never touches ADNI
  data, so it can run before G0;
* :func:`benchmark_classifier` fits and predicts twice on that table and
  returns wall time, peak memory, member coverage and the determinism check.
  It is meant to run in a fresh process, so the peak memory is its own.

``tabpfn`` is imported lazily, after :func:`configure_tabpfn` has set the
environment that its settings read at import time.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import socket
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from tfm.data.masks import sha256_file

TIME_COLUMN = "t_k"
"""Name of the boundary-time column; it is always the first column (index 0)."""

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


class NetworkBlockedError(RuntimeError):
    """Raised by :func:`block_network` when code tries to reach the network."""


@dataclass
class NetworkGuard:
    """Record of the connection attempts refused by :func:`block_network`."""

    attempts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModelSpec:
    """One pinned TabPFN weight file.

    Attributes:
        key: Short name used in configs and logs.
        version: Name of the ``tabpfn.constants.ModelVersion`` member.
        file: File name inside ``TABPFN_MODEL_CACHE_DIR``.
        sha256: Expected sha256 of the file.
    """

    key: str
    version: str
    file: str
    sha256: str


@dataclass(frozen=True)
class SyntheticTable:
    """Synthetic interval table: time column first, then the features."""

    x_train: npt.NDArray[np.float32]
    y_train: npt.NDArray[np.int64]
    x_test: npt.NDArray[np.float32]
    n_test_patients: int
    boundaries: npt.NDArray[np.float64]
    columns: list[str]


@dataclass(frozen=True)
class BenchmarkSpec:
    """Inputs of one :func:`benchmark_classifier` run (picklable)."""

    model: ModelSpec
    cache_dir: str
    label: str
    n_features: int
    n_train_patients: int
    n_test_patients: int
    boundaries: tuple[float, ...]
    censor_low_years: float
    censor_high_years: float
    seed: int
    data_seed: int
    n_estimators: int | None
    feature_subsampling: str
    max_features_per_estimator: int | None
    ignore_pretraining_limits: bool
    n_threads: int | None
    max_batched_estimator_rows: int | None = 0
    n_runs: int = 2
    device: str = "cpu"
    inference_precision: str = "auto"


@dataclass
class BenchmarkResult:
    """What :func:`benchmark_classifier` measured."""

    label: str
    model_key: str
    weight_file: str
    train_shape: tuple[int, int]
    test_shape: tuple[int, int]
    n_estimators: int
    max_features_per_estimator: list[int]
    feature_subsampling_method: str
    member_sizes: list[int]
    members_seeing_time: int
    feature_coverage: float
    time_modality: str
    fit_seconds: list[float]
    predict_seconds: list[float]
    peak_memory_gb: float
    peak_committed_gb: float
    identical_runs: bool
    max_abs_diff: float
    proba_sha256: str
    clip_fraction: float
    mean_proba_by_boundary: list[float]
    use_autocast: bool
    torch_threads: int
    network_attempts: list[str]
    device: str
    deterministic_mode: str
    mps_allocated_gb: float | None


# -----------------------------------------------------------------------------
# Environment, weights and network.
# -----------------------------------------------------------------------------


def configure_tabpfn(
    cache_dir: str | Path,
    *,
    allow_cpu_large_dataset: bool,
    max_batched_estimator_rows: int | None = 0,
) -> None:
    """Point ``tabpfn`` at the local weights and close every download path.

    Sets the environment read by ``tabpfn`` and ``huggingface_hub`` at import
    time and, if ``tabpfn`` is already imported, its live settings object too.
    ``TABPFN_DISABLE_TELEMETRY`` is set (no data may leave the machine), although
    ``tabpfn`` 10.2.0 has no telemetry code that reads it.

    Args:
        cache_dir: Folder with the pinned weight files.
        allow_cpu_large_dataset: Lift the package's CPU row limit (1,000 rows
            before TabPFN-3, 5,000 from it).
        max_batched_estimator_rows: ``0`` runs every ensemble member in its own
            forward pass. TabPFN-3.x otherwise batches members up to 32,768
            rows, which multiplies the memory by the number of members (about
            18 GB for TabPFN-3.5 on the interval table); TabPFN-2.5 never
            batches. ``None`` keeps the package default.
    """
    folder = Path(cache_dir)
    os.environ["TABPFN_MODEL_CACHE_DIR"] = str(folder)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = (
        "1" if allow_cpu_large_dataset else "0"
    )
    if max_batched_estimator_rows is None:
        os.environ.pop("TABPFN_MAX_BATCHED_ESTIMATOR_ROWS", None)
    else:
        os.environ["TABPFN_MAX_BATCHED_ESTIMATOR_ROWS"] = str(
            max_batched_estimator_rows
        )
    if "tabpfn.settings" in sys.modules:
        from tabpfn.settings import settings

        settings.tabpfn.model_cache_dir = folder
        settings.tabpfn.allow_cpu_large_dataset = allow_cpu_large_dataset
        settings.tabpfn.max_batched_estimator_rows = max_batched_estimator_rows


def verify_weights(cache_dir: str | Path, specs: Sequence[ModelSpec]) -> dict[str, str]:
    """Check that every pinned weight file exists and has its sha256.

    Args:
        cache_dir: Folder with the weight files.
        specs: The pinned files.

    Returns:
        Mapping ``file name -> sha256`` actually read.

    Raises:
        FileNotFoundError: If a file is missing.
        ValueError: If a file's sha256 differs from the pinned one.
    """
    folder = Path(cache_dir)
    digests: dict[str, str] = {}
    for spec in specs:
        path = folder / spec.file
        if not path.is_file():
            raise FileNotFoundError(f"Pinned TabPFN weight file missing: {path}")
        digest = sha256_file(path)
        if digest != spec.sha256:
            raise ValueError(
                f"sha256 of {spec.file} is {digest}, pinned value is {spec.sha256}."
            )
        digests[spec.file] = digest
    return digests


def _host_of(address: object) -> str:
    """Host part of a socket address, as a string."""
    if isinstance(address, tuple) and address:
        return str(address[0])
    return str(address)


@contextlib.contextmanager
def block_network() -> Iterator[NetworkGuard]:
    """Refuse every connection and name lookup outside the loopback interface.

    Patches ``socket.socket.connect``, ``socket.socket.connect_ex``,
    ``socket.create_connection`` and ``socket.getaddrinfo`` for the duration
    of the block. Each refused attempt is recorded (host only) and raises
    :class:`NetworkBlockedError`, so code that needs the network fails loudly.

    Yields:
        The guard whose ``attempts`` list the refused hosts.
    """
    guard = NetworkGuard()
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection
    original_getaddrinfo = socket.getaddrinfo

    def _refuse(host: str) -> None:
        guard.attempts.append(host)
        raise NetworkBlockedError(f"Network access refused (host {host!r}).")

    def _connect(sock: socket.socket, address: Any) -> None:
        if sock.family == getattr(socket, "AF_UNIX", None) or (
            _host_of(address) in LOOPBACK_HOSTS
        ):
            original_connect(sock, address)
            return
        _refuse(_host_of(address))

    def _connect_ex(sock: socket.socket, address: Any) -> int:
        if _host_of(address) in LOOPBACK_HOSTS:
            return original_connect_ex(sock, address)
        _refuse(_host_of(address))
        return 1

    def _create_connection(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        if _host_of(address) in LOOPBACK_HOSTS:
            return original_create_connection(address, *args, **kwargs)
        _refuse(_host_of(address))
        raise AssertionError("unreachable")

    def _getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host is None or str(host) in LOOPBACK_HOSTS:
            return original_getaddrinfo(host, *args, **kwargs)
        _refuse(str(host))
        raise AssertionError("unreachable")

    socket.socket.connect = _connect  # type: ignore[method-assign,assignment]
    socket.socket.connect_ex = _connect_ex  # type: ignore[method-assign,assignment]
    socket.create_connection = _create_connection
    socket.getaddrinfo = _getaddrinfo
    try:
        yield guard
    finally:
        socket.socket.connect = original_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = original_connect_ex  # type: ignore[method-assign]
        socket.create_connection = original_create_connection
        socket.getaddrinfo = original_getaddrinfo


def _windows_memory_counters(pid: int | None) -> tuple[int, int, int, int]:
    """``(working set, peak working set, commit, peak commit)`` of a process.

    Reads ``GetProcessMemoryInfo`` for ``pid`` (``None``: this process).
    Windows only.
    """
    if sys.platform != "win32":
        raise OSError("GetProcessMemoryInfo exists only on Windows.")
    import ctypes.wintypes

    class _Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [
        ctypes.wintypes.DWORD,
        ctypes.wintypes.BOOL,
        ctypes.wintypes.DWORD,
    ]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Counters),
        ctypes.c_ulong,
    ]
    query_limited, vm_read = 0x1000, 0x0010
    if pid is None:
        handle = kernel32.GetCurrentProcess()
    else:
        handle = kernel32.OpenProcess(query_limited | vm_read, False, pid)
        if not handle:
            raise OSError(f"OpenProcess({pid}) failed.")
    try:
        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed.")
    finally:
        if pid is not None:
            kernel32.CloseHandle(handle)
    return (
        int(counters.WorkingSetSize),
        int(counters.PeakWorkingSetSize),
        int(counters.PagefileUsage),
        int(counters.PeakPagefileUsage),
    )


def peak_memory_bytes(kind: Literal["resident", "committed"] = "resident") -> int:
    """Peak memory of the current process, in bytes.

    Windows: ``PeakWorkingSetSize`` (``resident``, what was in RAM) or
    ``PeakPagefileUsage`` (``committed``, private memory the process reserved,
    an upper bound of the RAM it needs) from ``GetProcessMemoryInfo``.
    Elsewhere both read ``ru_maxrss`` (KiB on Linux, bytes on macOS).

    Args:
        kind: Which peak to return.
    """
    if sys.platform == "win32":
        _, peak_resident, _, peak_committed = _windows_memory_counters(None)
        return peak_committed if kind == "committed" else peak_resident

    import resource

    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024


def process_committed_bytes(pid: int) -> int:
    """Current memory of a process: committed (Windows) or resident (elsewhere).

    macOS reads the resident size with ``ps``; on Apple silicon the MPS
    buffers live in the same unified memory, but ``ps`` may not count all of
    them, so on Apple silicon this is a lower bound.

    Args:
        pid: Process id.

    Returns:
        Bytes; 0 if the process is gone.
    """
    try:
        if sys.platform == "win32":
            return _windows_memory_counters(pid)[2]
        if sys.platform == "darwin":
            import subprocess

            out = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(pid)],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            return int(out) * 1024 if out.isdigit() else 0
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return 0
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def _run_text(command: list[str]) -> str:
    """stdout of a short local command, or "" if it fails."""
    import subprocess

    try:
        out = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip()


def _total_ram_bytes() -> int:
    """Physical memory of the machine, in bytes (0 if unknown)."""
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return 0
    if sys.platform == "darwin":
        out = _run_text(["sysctl", "-n", "hw.memsize"])
        return int(out) if out.isdigit() else 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _cpu_name() -> str:
    """Marketing name of the CPU (e.g. "Apple M5"), or the platform string."""
    import platform

    if sys.platform == "darwin":
        name = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        except OSError:
            name = ""
    else:
        name = ""
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    name = line.split(":", 1)[1]
                    break
        except OSError:
            pass
    return name.strip() or platform.processor() or platform.machine()


def machine_summary() -> dict[str, str]:
    """The machine a benchmark ran on: OS, chip, cores, RAM and torch devices."""
    import platform

    import torch

    mps = torch.backends.mps.is_available()
    summary = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "logical_cores": str(os.cpu_count()),
        "ram_gb": f"{_total_ram_bytes() / 2**30:.1f}",
        "torch": str(torch.__version__),
        "cuda_available": str(torch.cuda.is_available()),
        "mps_available": str(mps),
    }
    if mps:
        recommended = getattr(torch.mps, "recommended_max_memory", None)
        if callable(recommended):
            summary["mps_recommended_max_gb"] = f"{recommended() / 2**30:.1f}"
    return summary


# -----------------------------------------------------------------------------
# Classifier construction and inspection.
# -----------------------------------------------------------------------------


def resolve_device(device: str) -> str:
    """Check that a torch device is usable here and return it.

    Args:
        device: ``"cpu"``, ``"mps"`` (Apple silicon) or ``"cuda"``.

    Raises:
        ValueError: If the device is unknown or not available on this machine.
    """
    import torch

    if device == "cpu":
        return device
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("device 'mps' requested, but MPS is not available here.")
        return device
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("device 'cuda' requested, but CUDA is not available here.")
        return device
    raise ValueError(f"Unknown device {device!r}: use 'cpu', 'mps' or 'cuda'.")


def resolve_precision(name: str) -> Any:
    """``inference_precision`` for ``tabpfn`` from its config name.

    Args:
        name: ``"auto"`` (the package decides: full precision on this CPU,
            fp16 autocast on ``mps`` and ``cuda``), ``"autocast"``,
            ``"float32"`` or ``"float64"``.

    Raises:
        ValueError: On an unknown name.
    """
    import torch

    if name in ("auto", "autocast"):
        return name
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unknown inference_precision {name!r}.")


def build_classifier(
    spec: ModelSpec,
    cache_dir: str | Path,
    *,
    seed: int,
    n_estimators: int | None = None,
    feature_subsampling: str = "checkpoint",
    max_features_per_estimator: int | None = None,
    ignore_pretraining_limits: bool = False,
    device: str = "cpu",
    inference_precision: str = "auto",
    fit_mode: str | None = None,
    kv_cache_precision: str | None = None,
    keep_cache_on_device: bool | None = None,
) -> Any:
    """Build a ``TabPFNClassifier`` from a pinned weight file.

    TabPFN-3.5 (``version == "V3_5"``) is selected with
    ``create_default_for_version(ModelVersion.V3_5)``; any other version is
    loaded from ``cache_dir / spec.file`` with ``model_path``. Either way the
    resolved weight file must be the pinned one.

    Args:
        spec: The pinned weight file.
        cache_dir: Folder with the weight files (``TABPFN_MODEL_CACHE_DIR``).
        seed: ``random_state`` of the classifier.
        n_estimators: Ensemble size; ``None`` keeps the checkpoint's value.
        feature_subsampling: ``"checkpoint"`` keeps the checkpoint's method;
            ``"time_first"`` uses ``constant_and_balanced`` with one constant
            column, so every member sees column 0 (the time column).
        max_features_per_estimator: If given, replaces the per-member feature
            budget of every preprocessing config of the checkpoint.
        ignore_pretraining_limits: Passed to the classifier (needed above the
            checkpoint's ``MAX_NUMBER_OF_FEATURES``).
        device: ``"cpu"``, ``"mps"`` or ``"cuda"`` (:func:`resolve_device`).
        inference_precision: See :func:`resolve_precision`.
        fit_mode: ``tabpfn``'s ``fit_mode`` (``"fit_with_cache"`` keeps the
            train context's key-value cache, so each ``predict_proba`` runs
            only the test rows: the permutation importance of the TabPFN arm);
            ``None`` keeps the package default (``"fit_preprocessors"``).
        kv_cache_precision: Precision of that cache. ``"auto"`` keeps the
            computed dtype; ``None`` keeps the package default, which for
            TabPFN-3.x quantizes it to int8 and changes the predictions.
        keep_cache_on_device: Keep that cache on the device (``True``) or in
            CPU memory; ``None`` keeps the package default (``True``).

    Returns:
        An unfitted ``tabpfn.TabPFNClassifier``.

    Raises:
        ValueError: On an unknown ``feature_subsampling``, device or
            precision, or if the resolved weight file is not the pinned one.
    """
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    folder = Path(cache_dir)
    common: dict[str, Any] = {
        "device": resolve_device(device),
        "inference_precision": resolve_precision(inference_precision),
        "random_state": seed,
        "ignore_pretraining_limits": ignore_pretraining_limits,
    }
    if n_estimators is not None:
        common["n_estimators"] = n_estimators
    if fit_mode is not None:
        common["fit_mode"] = fit_mode
    if kv_cache_precision is not None:
        common["kv_cache_precision"] = kv_cache_precision
    if keep_cache_on_device is not None:
        common["keep_cache_on_device"] = keep_cache_on_device

    def _make(**extra: Any) -> Any:
        kwargs = {**common, **extra}
        if spec.version == "V3_5":
            return TabPFNClassifier.create_default_for_version(
                ModelVersion.V3_5, **kwargs
            )
        return TabPFNClassifier(model_path=str(folder / spec.file), **kwargs)

    overrides: dict[str, Any] = {}
    if feature_subsampling == "time_first":
        overrides["FEATURE_SUBSAMPLING_METHOD"] = "constant_and_balanced"
        overrides["FEATURE_SUBSAMPLING_CONSTANT_FEATURE_COUNT"] = 1
    elif feature_subsampling != "checkpoint":
        raise ValueError(f"Unknown feature_subsampling: {feature_subsampling!r}")
    if max_features_per_estimator is not None:
        transforms = _make().get_inference_config().PREPROCESS_TRANSFORMS
        width = max_features_per_estimator
        overrides["PREPROCESS_TRANSFORMS"] = [
            dataclasses.replace(t, max_features_per_estimator=width) for t in transforms
        ]
    clf = _make(inference_config=overrides) if overrides else _make()

    resolved = Path(str(clf.model_path))
    if resolved.resolve() != (folder / spec.file).resolve():
        raise ValueError(
            f"{spec.key} resolved to {resolved}, not the pinned {folder / spec.file}."
        )
    return clf


def member_column_coverage(clf: Any, n_columns: int) -> tuple[list[int], int, float]:
    """Which columns each ensemble member of a fitted classifier sees.

    Args:
        clf: A fitted ``TabPFNClassifier``.
        n_columns: Number of input columns.

    Returns:
        ``(member_sizes, members_seeing_column_0, share_of_columns_covered)``,
        where a member without subsampling sees every column.
    """
    indices = clf.ensemble_preprocessor_.subsample_feature_indices
    sizes: list[int] = []
    sees_first = 0
    covered: set[int] = set()
    for member in indices:
        if member is None:
            sizes.append(n_columns)
            sees_first += 1
            covered.update(range(n_columns))
            continue
        members = {int(i) for i in member}
        sizes.append(len(members))
        sees_first += int(0 in members)
        covered.update(members)
    return sizes, sees_first, len(covered) / n_columns


def column_modality(clf: Any, column: int = 0) -> str:
    """Modality (``numerical``, ``categorical`` …) the package gave a column."""
    feature = clf.inferred_feature_schema_.features[column]
    modality = feature.modality
    return str(getattr(modality, "value", modality))


# -----------------------------------------------------------------------------
# Synthetic interval table and benchmark.
# -----------------------------------------------------------------------------


def make_synthetic_interval_table(
    *,
    n_features: int,
    n_train_patients: int,
    n_test_patients: int,
    boundaries: Sequence[float],
    censor_low_years: float,
    censor_high_years: float,
    seed: int,
) -> SyntheticTable:
    """Synthetic table with the shape of the interval table.

    Features have one dominant shared factor (loadings 0.2–0.9), like the CSF
    proteome; 20 of them drive an exponential event time T. Censoring times C
    are uniform on ``[censor_low_years, censor_high_years]``. Training rows
    exist for each boundary t_k < C_i, with label 1(T_i ≤ t_k); test patients
    get one row per boundary. The time column (years) is column 0.

    Args:
        n_features: Number of feature columns besides the time column.
        n_train_patients: Patients whose rows form the training table.
        n_test_patients: Patients predicted at every boundary.
        boundaries: Boundary times t_k in years.
        censor_low_years: Lower end of the censoring distribution.
        censor_high_years: Upper end of the censoring distribution.
        seed: Seed of ``np.random.default_rng``.

    Returns:
        The table, test rows ordered patient by patient and boundary by
        boundary.
    """
    rng = np.random.default_rng(seed)
    bnd = np.asarray(boundaries, dtype=np.float64)
    n_total = n_train_patients + n_test_patients
    factor = rng.standard_normal((n_total, 1))
    loadings = rng.uniform(0.2, 0.9, n_features)
    noise = rng.standard_normal((n_total, n_features))
    x = factor * loadings + noise * np.sqrt(1.0 - loadings**2)
    beta = np.zeros(n_features)
    n_signal = min(20, n_features)
    beta[:n_signal] = rng.normal(0.0, 0.35, n_signal)
    event_time = rng.exponential(2.5 * np.exp(-(x @ beta)))
    censor_time = rng.uniform(censor_low_years, censor_high_years, n_total)

    train_x, train_y = [], []
    for i in range(n_train_patients):
        for t_k in bnd[bnd < censor_time[i]]:
            train_x.append(np.concatenate(([t_k], x[i])))
            train_y.append(int(event_time[i] <= t_k))
    test_x = [
        np.concatenate(([t_k], x[i]))
        for i in range(n_train_patients, n_total)
        for t_k in bnd
    ]
    columns = [TIME_COLUMN] + [f"f{j:05d}" for j in range(n_features)]
    return SyntheticTable(
        x_train=np.asarray(train_x, dtype=np.float32),
        y_train=np.asarray(train_y, dtype=np.int64),
        x_test=np.asarray(test_x, dtype=np.float32),
        n_test_patients=n_test_patients,
        boundaries=bnd,
        columns=columns,
    )


def clip_fraction(proba: npt.NDArray[np.float64], n_boundaries: int) -> float:
    """Share of predictions changed by the monotone clip S = 1 − cummax p.

    Args:
        proba: P(converted by t_k), patient-major with ``n_boundaries`` rows
            per patient.
        n_boundaries: Number of boundaries.
    """
    by_patient = proba.reshape(-1, n_boundaries)
    clipped = np.maximum.accumulate(by_patient, axis=1)
    return float(np.mean(clipped > by_patient))


def benchmark_classifier(spec: BenchmarkSpec) -> BenchmarkResult:
    """Fit and predict on a synthetic interval table, offline, ``n_runs`` times.

    Runs inside :func:`block_network`; each run builds a fresh classifier with
    the same seed. Call it in a fresh process so that the peak memory belongs
    to this benchmark alone.

    Args:
        spec: Model, table size and ensemble settings.

    Returns:
        Timings, peak memory, member coverage of the time column, the
        determinism check and synthetic diagnostics of the use of t_k.
    """
    configure_tabpfn(
        spec.cache_dir,
        allow_cpu_large_dataset=True,
        max_batched_estimator_rows=spec.max_batched_estimator_rows,
    )
    import pandas as pd
    import torch

    from tfm.utils.seeds import set_all_seeds

    set_all_seeds(spec.seed)
    # set_all_seeds asks torch for deterministic algorithms and raises on an
    # op without one. On CPU that never happens here; on MPS or CUDA some ops
    # may lack one, so they warn instead, and the repeated runs below measure
    # whether the probabilities are in fact identical.
    deterministic_mode = "strict"
    if spec.device != "cpu":
        torch.use_deterministic_algorithms(True, warn_only=True)
        deterministic_mode = "warn_only"
    if spec.n_threads is not None:
        torch.set_num_threads(spec.n_threads)
    table = make_synthetic_interval_table(
        n_features=spec.n_features,
        n_train_patients=spec.n_train_patients,
        n_test_patients=spec.n_test_patients,
        boundaries=spec.boundaries,
        censor_low_years=spec.censor_low_years,
        censor_high_years=spec.censor_high_years,
        seed=spec.data_seed,
    )
    x_train = pd.DataFrame(table.x_train, columns=table.columns)
    x_test = pd.DataFrame(table.x_test, columns=table.columns)

    probas: list[npt.NDArray[np.float64]] = []
    fit_s: list[float] = []
    predict_s: list[float] = []
    clf: Any = None
    with block_network() as guard:
        for _ in range(spec.n_runs):
            clf = build_classifier(
                spec.model,
                spec.cache_dir,
                seed=spec.seed,
                n_estimators=spec.n_estimators,
                feature_subsampling=spec.feature_subsampling,
                max_features_per_estimator=spec.max_features_per_estimator,
                ignore_pretraining_limits=spec.ignore_pretraining_limits,
                device=spec.device,
                inference_precision=spec.inference_precision,
            )
            start = time.perf_counter()
            clf.fit(x_train, table.y_train)
            fitted = time.perf_counter()
            proba = np.asarray(clf.predict_proba(x_test)[:, 1], dtype=np.float64)
            done = time.perf_counter()
            fit_s.append(fitted - start)
            predict_s.append(done - fitted)
            probas.append(proba)

    mps_allocated_gb: float | None = None
    if spec.device == "mps":
        mps_allocated_gb = float(torch.mps.driver_allocated_memory()) / 2**30
    n_columns = len(table.columns)
    sizes, sees_time, coverage = member_column_coverage(clf, n_columns)
    config = clf.inference_config_
    first = probas[0]
    max_diff = max((float(np.max(np.abs(p - first))) for p in probas[1:]), default=0.0)
    by_boundary = first.reshape(-1, len(table.boundaries)).mean(axis=0)
    return BenchmarkResult(
        label=spec.label,
        model_key=spec.model.key,
        weight_file=Path(str(clf.model_path)).name,
        train_shape=(int(table.x_train.shape[0]), int(table.x_train.shape[1])),
        test_shape=(int(table.x_test.shape[0]), int(table.x_test.shape[1])),
        n_estimators=int(clf.n_estimators_),
        max_features_per_estimator=[
            int(t.max_features_per_estimator) for t in config.PREPROCESS_TRANSFORMS
        ],
        feature_subsampling_method=str(config.FEATURE_SUBSAMPLING_METHOD),
        member_sizes=sizes,
        members_seeing_time=sees_time,
        feature_coverage=coverage,
        time_modality=column_modality(clf, 0),
        fit_seconds=fit_s,
        predict_seconds=predict_s,
        peak_memory_gb=peak_memory_bytes("resident") / 2**30,
        peak_committed_gb=peak_memory_bytes("committed") / 2**30,
        identical_runs=all(np.array_equal(p, first) for p in probas[1:]),
        max_abs_diff=max_diff,
        proba_sha256=hashlib.sha256(first.tobytes()).hexdigest(),
        clip_fraction=clip_fraction(first, len(table.boundaries)),
        mean_proba_by_boundary=[float(v) for v in by_boundary],
        use_autocast=bool(getattr(clf, "use_autocast_", False)),
        torch_threads=int(torch.get_num_threads()),
        network_attempts=list(guard.attempts),
        device=spec.device,
        deterministic_mode=deterministic_mode,
        mps_allocated_gb=mps_allocated_gb,
    )


def _benchmark_to_queue(spec: BenchmarkSpec, queue: Any) -> None:
    """Child-process entry of :func:`run_benchmark_isolated`."""
    try:
        queue.put(("ok", benchmark_classifier(spec)))
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


def run_benchmark_isolated(
    spec: BenchmarkSpec, *, timeout_s: float, memory_cap_gb: float
) -> BenchmarkResult | str:
    """Run :func:`benchmark_classifier` in a fresh spawned process, with limits.

    The parent polls the child's committed memory every two seconds and kills
    it above ``memory_cap_gb`` or after ``timeout_s``, so a configuration that
    does not fit cannot push the machine into heavy paging.

    Args:
        spec: The benchmark.
        timeout_s: Wall-clock limit.
        memory_cap_gb: Committed-memory limit of the child.

    Returns:
        The result, or a string that says why there is none.
    """
    import multiprocessing
    import queue as queue_module

    context = multiprocessing.get_context("spawn")
    results: Any = context.Queue()
    process = context.Process(target=_benchmark_to_queue, args=(spec, results))
    start = time.monotonic()
    process.start()
    peak_gb = 0.0
    try:
        while True:
            try:
                status, payload = results.get(timeout=2.0)
            except queue_module.Empty:
                pass
            else:
                if status == "ok":
                    result: BenchmarkResult = payload
                    return result
                return f"failed: {payload}"
            minutes = (time.monotonic() - start) / 60
            committed_gb = process_committed_bytes(int(process.pid or 0)) / 2**30
            peak_gb = max(peak_gb, committed_gb)
            if committed_gb > memory_cap_gb:
                return (
                    f"stopped after {minutes:.1f} min: committed memory "
                    f"{committed_gb:.1f} GB above the {memory_cap_gb:g} GB cap"
                )
            if minutes * 60 > timeout_s:
                return (
                    f"stopped: did not finish within {timeout_s / 60:.0f} min "
                    f"(committed memory peak {peak_gb:.1f} GB)"
                )
            if not process.is_alive() and results.empty():
                return f"failed: the process exited with code {process.exitcode}"
    finally:
        if process.is_alive():
            process.kill()
        process.join()


def inference_config_summary(clf: Any) -> dict[str, Any]:
    """Fields of the active inference config that matter for the feasibility check.

    Args:
        clf: A ``TabPFNClassifier`` (fitted or not).

    Returns:
        Ensemble size, feature budgets and subsampling settings, the
        pretraining limits and the categorical-detection thresholds.
    """
    config = clf.get_inference_config()
    return {
        "N_ESTIMATORS": config.N_ESTIMATORS,
        "max_features_per_estimator": [
            int(t.max_features_per_estimator) for t in config.PREPROCESS_TRANSFORMS
        ],
        "preprocess_transforms": [str(t) for t in config.PREPROCESS_TRANSFORMS],
        "FEATURE_SUBSAMPLING_METHOD": config.FEATURE_SUBSAMPLING_METHOD,
        "FEATURE_SUBSAMPLING_CONSTANT_FEATURE_COUNT": (
            config.FEATURE_SUBSAMPLING_CONSTANT_FEATURE_COUNT
        ),
        "FEATURE_SHIFT_METHOD": config.FEATURE_SHIFT_METHOD,
        "FINGERPRINT_FEATURE": config.FINGERPRINT_FEATURE,
        "MAX_NUMBER_OF_FEATURES": config.MAX_NUMBER_OF_FEATURES,
        "MAX_NUMBER_OF_SAMPLES": config.MAX_NUMBER_OF_SAMPLES,
        "MAX_CPU_SAMPLES": config.MAX_CPU_SAMPLES,
        "MIN_UNIQUE_FOR_NUMERICAL_FEATURES": config.MIN_UNIQUE_FOR_NUMERICAL_FEATURES,
        "MAX_UNIQUE_FOR_CATEGORICAL_FEATURES": (
            config.MAX_UNIQUE_FOR_CATEGORICAL_FEATURES
        ),
        "SOFTMAX_TEMPERATURE": config.SOFTMAX_TEMPERATURE,
    }


def env_snapshot(keys: Sequence[str]) -> dict[str, str | None]:
    """Current values of the given environment variables (``None`` if unset)."""
    return {key: os.environ.get(key) for key in keys}
