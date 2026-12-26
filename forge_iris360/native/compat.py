# Iris 360 support for Forge Neo
# Checks that the installed Forge Neo has every piece the backend builds on, before anything is patched.
# Same mechanism as the Iris-Z extension's compat.py.

import importlib
import inspect

REQUIRED = {
    "backend.args": ("dynamic_args",),
    "backend.memory_management": ("load_model_gpu", "get_total_memory", "dtype_size"),
    "backend.loader": ("load_huggingface_component", "possible_models"),
    "backend.nn.flux": ("IntegratedFluxTransformer2DModel",),
    "backend.diffusion_engine.flux2": ("Flux2",),
    "backend.patcher.vae": ("VAE",),
    "modules.processing": ("process_images_inner",),
    "modules.rng": ("ImageRNG",),
    "modules.sd_schedulers": ("Scheduler", "all_schedulers", "schedulers", "schedulers_map"),
    "huggingface_guess.detection": ("detect_unet_config",),
    "huggingface_guess.model_list": ("models", "Flux2K9B"),
}

# the transformer goes through Forge's FLUX.2 branch of the loader
LOADER_SOURCE = '"Flux2Transformer2DModel"'
# where the engine refuses what the model cannot do
PROCESSING_SOURCE = "sd_model.fix_dimensions("


def check() -> list[str]:
    problems: list[str] = []

    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")

    if not problems:
        from backend import loader
        from modules import processing

        # whole modules, not their functions: an extension that loaded first may have put its own wrapper there
        if LOADER_SOURCE not in inspect.getsource(loader):
            problems.append("the model loader does not know FLUX.2")
        if PROCESSING_SOURCE not in inspect.getsource(processing):
            problems.append("the image pipeline never calls fix_dimensions")

    return problems


def report(problems: list[str]) -> None:
    print("[Iris 360] this WebUI is not a Forge Neo the extension knows (too old, too new, or another WebUI), so the "
          "extension stays disabled and everything else works as usual:")
    for problem in problems:
        print(f"           {problem}")
