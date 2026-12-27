# Iris 360 support for Forge Neo
# The Iris 360 diffusion engine: Forge's FLUX.2 [klein] engine (text encoder, VAE, predictor), without reference
# images, and with a decode that closes the panorama (geometry.py).

import torch
from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.flux2 import Flux2

from .. import geometry, schedule
from .model import Iris360

# The memory a whole decode needs, per latent cell and byte of the VAE's type: 27.4 GiB for a 3200x1600 panorama in
# 32-bit, as measured by the model's authors.
DECODE_BYTES = 320_000
MEMORY_SHARE = 0.85


class Iris360Error(RuntimeError):
    """A message the user can act on."""


class Iris360Engine(Flux2):
    matched_guesses = [Iris360]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)
        self.is_iris_360 = True
        self.iris360_variant = estimated_config.iris360_variant
        self.iris360_canvas = None  # rows and columns of the panorama being made
        # the shift is part of the schedule and never the user's: without this Forge would replace it with the
        # Shift slider's value
        self.use_shift = False
        self.forge_objects.unet.model.predictor.timestep = schedule.timestep

    def fix_dimensions(self, width, height):
        """Forge calls this before every generation. It refuses what the model cannot do here and not in the script,
        whose exceptions Forge would swallow."""
        from .. import script

        problem = script.refusal() or geometry.size_problem(width, height)
        if problem:
            raise Iris360Error(f"[Iris 360] {problem}")
        self.iris360_canvas = geometry.canvas(width, height)
        return width, height

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        dynamic_args.ref_latents.clear()
        return self.text_processing_engine_qwen(prompt)

    @torch.inference_mode()
    def decode_first_stage(self, x: torch.Tensor):
        if tuple(x.shape[-2:]) != self.iris360_canvas:
            raise Iris360Error("[Iris 360] the latent has no seam overlap, so the panorama would not close: is the "
                               "Iris 360 script disabled?")
        vae = self.forge_objects.vae
        latents = vae.first_stage_model.process_out(geometry.extend(x))
        pixels = (vae.decode_tiled if self._needs_tiles(latents) else vae.decode)(latents)
        return geometry.close(pixels.movedim(-1, 1).mul_(2.0).sub_(1.0)).to(x)

    def _needs_tiles(self, latents) -> bool:
        """Whether a whole decode cannot fit the card. Forge falls back to tiles by itself when the memory runs out,
        but a driver that spills into system memory never says so, and the decode takes many minutes instead."""
        vae = self.forge_objects.vae
        rows, columns = latents.shape[-2:]
        needed = DECODE_BYTES * rows * columns * memory_management.dtype_size(vae.vae_dtype)
        return needed > MEMORY_SHARE * memory_management.get_total_memory(vae.device)
