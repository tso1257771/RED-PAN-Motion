# The base block library / ancestor model (provides the conv blocks the
# production model is built from).
from redpan_motion.models.mtan_r2unet import MTAN_R2UNet

# The 90 s model of the redpan_motion checkpoint.
from redpan_motion.models.mtan_r2unet_rp90_motion import (
    MTAN_R2UNet_RP90_Motion,
    build_mtan_r2unet_rp90_motion,
)

# The edge-deployable 90 s model (model_type edge_rp90).
from redpan_motion.models.edge_rp90 import (
    EdgeRP90,
    build_edge_rp90,
)

# Pure-torch port of the RED-PAN 60 s architecture (TF60), 2-head (picker +
# detector), no polarity. For GPU inference / GMAC-measurement / benchmark parity.
from redpan_motion.models.redpan_60s import (
    Redpan60s,
    build_redpan_60s,
)

# Older checkpoints, the shipped edge_rp90 weights among them, name the edge
# model "edge_rp90_v1" in their config.
_OLD_MODEL_TYPES = {'edge_rp90_v1': 'edge_rp90'}


def canonical_model_type(name):
    """The current name of a checkpoint's ``model_type``."""
    return _OLD_MODEL_TYPES.get(name, name)


__all__ = [
    'canonical_model_type',
    'MTAN_R2UNet',
    'MTAN_R2UNet_RP90_Motion',
    'build_mtan_r2unet_rp90_motion',
    'EdgeRP90',
    'build_edge_rp90',
    'Redpan60s',
    'build_redpan_60s',
]
