# Iris 360 support for Forge Neo
# huggingface_guess registration. Iris 360 is FLUX.2 [klein] Base 9B underneath: the same transformer, text encoder
# (Qwen3 8B), VAE and latent format, so the guess is Forge's own Klein 9B under its own model name.
#
# huggingface_repo stays Forge's FLUX.2-klein-9B folder: the loader reads the tokenizer, VAE and text encoder
# configurations from it.

from huggingface_guess import model_list

from .. import schedule


class Iris360(model_list.Flux2K9B):
    unet_config = {"image_model": "iris_360"}

    # the schedule types that ask the model for its sigmas (Simple, Normal, Beta...) get the trained shift too
    sampling_settings = {"shift": schedule.SHIFT}

    def __init__(self, unet_config):
        unet_config = dict(unet_config)
        self.iris360_variant = unet_config.pop("iris360_variant")
        super().__init__(unet_config)
