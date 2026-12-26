# Iris 360 support for Forge Neo
# How a checkpoint says it is an Iris 360.
#
# The model is a FLUX.2 [klein] Base 9B with other weights: the same tensors, names and shapes, so nothing in the file
# itself tells the two apart. The converter (tools/convert_iris_360.py) adds one tiny tensor whose name is the variant.
# A tensor and not only metadata: Forge's detection sees the state dict alone, and tools that quantize or resave a
# checkpoint rebuild the metadata but keep the model's tensors.

FAST = "fast"
DEV = "dev"
VARIANTS = (FAST, DEV)
PREFIX = "iris360_"


def name(variant: str) -> str:
    return f"{PREFIX}{variant}"


def variant_of(names, key_prefix: str = "") -> str | None:
    """The Iris 360 variant a state dict (or a header's names) is marked with, or None."""
    return next((v for v in VARIANTS if f"{key_prefix}{name(v)}" in names), None)
