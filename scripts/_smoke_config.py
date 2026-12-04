"""Smoke test: compose and print the resolved base Hydra config."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from tfm.utils.logging import get_logger

logger = get_logger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="base")
def main(cfg: DictConfig) -> None:
    """Resolve every interpolation and dump the config to stdout and the log file."""
    resolved = OmegaConf.to_yaml(cfg, resolve=True)
    logger.info("Resolved base config:\n%s", resolved)
    print(resolved)


if __name__ == "__main__":
    main()
