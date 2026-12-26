# Iris 360 support for Forge Neo
# Runtime hooks into Forge Neo's loader. Every hook hands anything that is not an Iris 360 to the original function
# untouched; Forge Neo itself stays unchanged. Same mechanism as the Iris-Z extension's patches.py.

import functools
import logging

import torch
from backend import loader
from huggingface_guess import detection, model_list

from .. import marker, schedule
from .engine import Iris360Engine
from .model import Iris360

logger = logging.getLogger("forge_iris360")

_applied = False


def _hook_detection() -> None:
    original = detection.detect_unet_config

    @functools.wraps(original)
    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        config = original(state_dict, key_prefix, *args, **kwargs)
        variant = marker.variant_of(state_dict, key_prefix)
        if variant and config and config.get("image_model") == "flux2":
            config = {**config, "image_model": "iris_360", "iris360_variant": variant}
        return config

    detection.detect_unet_config = detect_unet_config


def _hook_components() -> None:
    original = loader.load_huggingface_component

    # wraps leaves __wrapped__ behind, which inspect.getsource follows: the compat checks of the other extensions
    # that read Forge's loader source still reach it through this hook
    @functools.wraps(original)
    def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        if not (isinstance(guess, Iris360) and cls_name == "Flux2Transformer2DModel"):
            return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)
        name = marker.name(guess.iris360_variant)
        mark = state_dict.pop(name)
        model = original(guess, component_name, lib_name, cls_name, repo_path, state_dict)
        # a buffer, so a checkpoint saved or quantized from the loaded model is still marked
        model.register_buffer(name, mark)
        return model

    loader.load_huggingface_component = load_huggingface_component


def _register_schedules() -> None:
    from modules import sd_schedulers, shared

    for name, label, function in ((schedule.NAME, schedule.LABEL, schedule.sigmas),
                                  (schedule.FAST_NAME, schedule.FAST_LABEL, schedule.fast_sigmas)):
        if label in sd_schedulers.schedulers_map:
            continue
        entry = sd_schedulers.Scheduler(name, label, function)
        sd_schedulers.all_schedulers.append(entry)
        if entry.label not in shared.opts.hide_schedulers:
            sd_schedulers.schedulers.append(entry)
        sd_schedulers.schedulers_map.update({entry.name: entry, entry.label: entry})


def apply() -> None:
    global _applied
    if _applied:
        return

    _register_schedules()
    _hook_detection()
    if Iris360 not in model_list.models:
        model_list.models.append(Iris360)
    if Iris360Engine not in loader.possible_models:
        loader.possible_models = (*loader.possible_models, Iris360Engine)
    _hook_components()
    try:
        from . import presets

        presets.register()
    except Exception as e:
        # the model still works: the README has the settings
        logger.warning(f"[Iris 360] could not add the iris_360 UI preset: {e}")

    _applied = True
    print(f"[Iris 360] native backend enabled (torch {torch.__version__})")
