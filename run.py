"""Load config and launch the experiment: python run.py --config-name=phi4_1 exp_type=phi4_1 ..."""

import os

# MC draws resized every step fragment torch's default CUDA cache; expandable segments do not
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import hydra

from experiments.bimodal.experiment import BimodalExperiment
from experiments.coscattering.experiment import CoscatteringExperiment
from experiments.cosimp.experiment import CosimpExperiment
from experiments.detbal.experiment import DetailedBalanceExperiment
from experiments.neff.experiment import NeffATAOExperiment, NeffNoMixingExperiment
from experiments.neff.experiment_reheating import (
    NeffReheatingATAOExperiment,
    NeffReheatingExperiment,
)
from experiments.neff.experiment_thermalscalar import NeffThermalScalarExperiment
from experiments.neff_alp.experiment import NeffAlpExperiment
from experiments.noble_gas.experiment import NobleGasExperiment
from experiments.phi4.experiment import Phi4SingleExperiment
from experiments.semiproduction.experiment import SemiproductionExperiment
from experiments.subthreshold.experiment import SubthresholdExperiment
from experiments.thermalisation.experiment import ThermalisationExperiment
from experiments.vanilla_leptogenesis.experiment import VanillaLeptogenesisExperiment

EXPERIMENTS = {
    "detbal": DetailedBalanceExperiment,
    "phi4_1": Phi4SingleExperiment,
    "neff": NeffNoMixingExperiment,
    "neff_atao": NeffATAOExperiment,
    "neff_thermalscalar": NeffThermalScalarExperiment,
    "neff_reheating": NeffReheatingExperiment,
    "neff_reheating_atao": NeffReheatingATAOExperiment,
    "neff_alp": NeffAlpExperiment,
    "thermalisation_2to2": ThermalisationExperiment,
    "thermalisation_2to3": ThermalisationExperiment,
    "thermalisation_side": ThermalisationExperiment,
    "noble_gas": NobleGasExperiment,
    "vanilla_leptogenesis": VanillaLeptogenesisExperiment,
    "subthreshold": SubthresholdExperiment,
    "semiproduction": SemiproductionExperiment,
    "coscattering": CoscatteringExperiment,
    "cosimp": CosimpExperiment,
    "bimodal": BimodalExperiment,
}


@hydra.main(config_path="config", config_name="detbal", version_base=None)
def main(cfg):
    if cfg.exp_type not in EXPERIMENTS:
        raise ValueError(f"exp_type {cfg.exp_type} not implemented")
    EXPERIMENTS[cfg.exp_type](cfg)()


if __name__ == "__main__":
    main()
