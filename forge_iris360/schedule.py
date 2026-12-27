# Iris 360 support for Forge Neo
# The sigma schedules: an even grid from 1 to 1/steps, moved toward the noisy end by the flow shift the model was
# trained with at 3200x1600. Forge's own "Flux2" schedule derives the shift from the image's area, which at this size
# gives about 3.9 instead of 3.
#
# "Iris 360 Fast" is for the fast model, distilled at eight fixed points of the 50-step grid: it is always 8 steps.

import math

SHIFT = 3.0

NAME, LABEL = "iris_360", "Iris 360"
FAST_NAME, FAST_LABEL = "iris_360_fast", "Iris 360 Fast"
FAST_NODES = (0, 6, 12, 19, 28, 37, 44, 48)
FAST_GRID = 50


def _sigmas(steps, nodes, device):
    import torch

    grid = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
    if nodes is not None:
        grid = grid[list(nodes)]
    shift = math.exp(SHIFT)
    shifted = shift * grid / (1.0 + (shift - 1.0) * grid)
    return torch.cat((shifted, shifted.new_zeros(1))).to(torch.float32).to(device or "cpu")


def timestep(sigma):
    """The step as the transformer is told it: rounded to 16 bits, 0-1000 to 0-1 and back, as in the diffusers
    pipelines (993.26 becomes 992). Forge passes the exact number, and the panorama then drifts away from the one the
    model's own code makes."""
    import torch

    rounded = (sigma * 1000).to(torch.bfloat16) / 1000
    return (rounded * 1000).float() / 1000


def sigmas(n, sigma_min=None, sigma_max=None, device=None):
    return _sigmas(n, None, device)


def fast_sigmas(n, sigma_min=None, sigma_max=None, device=None):
    if n != len(FAST_NODES):
        raise ValueError(f'[Iris 360] the "{FAST_LABEL}" schedule type is {len(FAST_NODES)} steps, not {n}: set '
                         f'Sampling steps to {len(FAST_NODES)}, or use the "{LABEL}" schedule type.')
    return _sigmas(FAST_GRID, FAST_NODES, device)
