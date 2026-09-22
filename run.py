"""Load config and launch the experiment: python run.py --config-name=phi4_1 exp_type=phi4_1 ..."""

import hydra

from experiments.best.experiment import BestThermalizationExperiment
from experiments.detbal.experiment import DetailedBalanceExperiment
from experiments.neff.experiment import (
    NeffATAOExperiment,
    NeffIIAATAOExperiment,
    NeffIIAExperiment,
    NeffNoMixingExperiment,
)
from experiments.phi4.experiment import Phi4SingleExperiment
from experiments.phi4.experiment_n import Phi4NExperiment

EXPERIMENTS = {
    "detbal": DetailedBalanceExperiment,
    "phi4_1": Phi4SingleExperiment,
    "phi4_n": Phi4NExperiment,
    "neff": NeffNoMixingExperiment,
    "neff_atao": NeffATAOExperiment,
    "neff_iia": NeffIIAExperiment,  # BSM EoS on the no-mixing leg (the archived plane)
    "neff_iia_atao": NeffIIAATAOExperiment,  # ...and on the ATAO mixing leg
    "best_2to2": BestThermalizationExperiment,
    "best_2to3": BestThermalizationExperiment,
}


@hydra.main(config_path="config", config_name="detbal", version_base=None)
def main(cfg):
    if cfg.exp_type not in EXPERIMENTS:
        raise ValueError(f"exp_type {cfg.exp_type} not implemented")
    EXPERIMENTS[cfg.exp_type](cfg)()


if __name__ == "__main__":
    main()
