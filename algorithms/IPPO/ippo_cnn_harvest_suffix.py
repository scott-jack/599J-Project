"""599J: IPPO on Harvest (harvest_common_open) with the observed-only orchestrator suffix.
Same training code as ippo_cnn_cleanup_suffix.py (one code path); conditions A0, A3o, A3oF.
Config: config/ippo_cnn_harvest_suffix.yaml. Launch: scripts/launch.py --env harvest_suffix --condition A3oF ..."""
from algorithms.IPPO.ippo_cnn_cleanup_suffix import evaluate, make_train  # noqa: F401

SINGLE_RUN_KWARGS = {"wandb_name": "ippo_cnn_harvest_suffix", "evaluate_fn": evaluate}
TUNE_KWARGS = {"sweep_name": "harvest_suffix"}
