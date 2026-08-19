from __future__ import annotations

import logging

import hydra
from omegaconf import DictConfig

from surv_mm.training import data as training_data
from surv_mm.training import runner as training_runner
from surv_mm.training.utils import set_seed

LOGGER = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../../configs", config_name="exp/clin_wsi")
def main(cfg: DictConfig) -> None:
    if 'data' not in cfg and 'exp' in cfg:
        cfg = cfg.exp  # type: ignore[assignment]
    set_seed(cfg.get("seed", 42))

    data_bundle = training_data.prepare_data(cfg, LOGGER)
    training_runner.run_training(cfg, data_bundle, LOGGER)


if __name__ == "__main__":
    main()
