"""I/O helpers shared across scripts and notebooks."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, cast

import pandas as pd
from omegaconf import OmegaConf


def project_root() -> Path:
    """Return the repository root path.

    Returns:
        Absolute path to the project root directory.
    """
    return Path(__file__).resolve().parents[3]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist.

    Args:
        path: Directory path to create.

    Returns:
        The normalized directory path.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and require a mapping at the root.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML contents as a dictionary.

    Raises:
        TypeError: If the YAML root is not a mapping.
    """
    yaml_path = Path(path)
    data = OmegaConf.to_container(OmegaConf.load(yaml_path), resolve=True)

    if not isinstance(data, dict):
        raise TypeError(
            f"Expected YAML root mapping in '{yaml_path}', "
            f"got {type(data).__name__}."
        )

    return cast(dict[str, Any], data)


def save_pickle(obj: Any, path: str | Path) -> Path:
    """Serialize an object to disk using pickle.

    Args:
        obj: Python object to serialize.
        path: Destination file path.

    Returns:
        The normalized output file path.
    """
    output_path = Path(path)
    ensure_dir(output_path.parent)

    with output_path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return output_path


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Save a dataframe as a parquet file.

    Args:
        df: Dataframe to persist.
        path: Destination file path.

    Returns:
        The normalized output file path.
    """
    output_path = Path(path)
    ensure_dir(output_path.parent)
    df.to_parquet(output_path)
    return output_path
