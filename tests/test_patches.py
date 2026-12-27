# Iris 360 support for Forge Neo
# The loader hooks and the engine with Forge Neo's modules stubbed: only a marked FLUX.2 becomes an Iris 360, its mark
# stays on the model, everything registers once, and the engine refuses or closes the panorama.

import importlib
import sys
import types
import unittest
from unittest import mock

import torch

from forge_iris360 import geometry, marker, schedule, script

OURS = ("patches", "engine", "model", "presets")


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


class Flux2K9B:
    huggingface_repo = "black-forest-labs/FLUX.2-klein-9B"
    unet_config = {"image_model": "flux2", "hidden_size": 4096}
    sampling_settings = {"shift": 2.02}

    def __init__(self, unet_config):
        self.unet_config = dict(unet_config)


class Flux2:
    def __init__(self, config, components):
        self.use_shift = True
        model = types.SimpleNamespace(predictor=types.SimpleNamespace(timestep=lambda sigma: sigma))
        self.forge_objects = types.SimpleNamespace(unet=types.SimpleNamespace(model=model), vae=VAE())


class Scheduler:
    def __init__(self, name, label, function):
        self.name, self.label, self.function = name, label, function


class VAE:
    """Decodes a latent cell into 16x16 pixels of its first three channels, in [0, 1], channels last."""
    vae_dtype, device = torch.float32, "cpu"

    def __init__(self):
        self.calls = []
        self.first_stage_model = types.SimpleNamespace(process_out=lambda x: x)

    def decode(self, x, tiled=False):
        self.calls.append((tuple(x.shape), tiled))
        return x[:, :3].repeat_interleave(16, 2).repeat_interleave(16, 3).movedim(1, -1).mul(0.5).add(0.5)

    def decode_tiled(self, x):
        return self.decode(x, tiled=True)


class TestPatches(unittest.TestCase):
    def setUp(self):
        self.memory = module("backend.memory_management", get_total_memory=lambda device: 32 * 2 ** 30,
                             dtype_size=lambda dtype: 4, load_model_gpu=lambda patcher: None)
        self.loader = module("backend.loader", possible_models=("Flux2",),
                             load_huggingface_component=lambda guess, name, lib, cls, path, sd: self.built(sd))
        self.model_list = module("huggingface_guess.model_list", Flux2K9B=Flux2K9B, models=[Flux2K9B])
        self.detection = module("huggingface_guess.detection",
                                detect_unet_config=lambda sd, prefix: dict(self.detected))
        self.detected = {"image_model": "flux2", "hidden_size": 4096}
        self.schedulers = module("modules.sd_schedulers", Scheduler=Scheduler, all_schedulers=[], schedulers=[],
                                 schedulers_map={})
        shared = module("modules.shared", opts=types.SimpleNamespace(hide_schedulers=[]))
        self.preset = {}
        choices = types.SimpleNamespace(choices=lambda: list(self.preset))
        presets = module("modules_forge.presets", PresetArch=choices, register_arch=self.preset.__setitem__)
        args = module("backend.args", dynamic_args=types.SimpleNamespace(ref_latents=[1]))
        stubs = {
            "backend": module("backend", loader=self.loader, memory_management=self.memory, args=args),
            "backend.loader": self.loader, "backend.memory_management": self.memory, "backend.args": args,
            "backend.diffusion_engine": module("backend.diffusion_engine"),
            "backend.diffusion_engine.flux2": module("backend.diffusion_engine.flux2", Flux2=Flux2),
            "huggingface_guess": module("huggingface_guess", model_list=self.model_list, detection=self.detection),
            "huggingface_guess.model_list": self.model_list, "huggingface_guess.detection": self.detection,
            "modules": module("modules", sd_schedulers=self.schedulers, shared=shared),
            "modules.sd_schedulers": self.schedulers, "modules.shared": shared,
            "modules_forge": module("modules_forge", presets=presets), "modules_forge.presets": presets,
        }
        patched = mock.patch.dict(sys.modules, stubs)
        patched.start()
        self.addCleanup(patched.stop)
        self.forget()
        self.addCleanup(self.forget)
        self.seen = []
        self.patches = importlib.import_module("forge_iris360.native.patches")
        with mock.patch("builtins.print"):
            self.patches.apply()
            self.patches._applied = False
            hooks = (self.detection.detect_unet_config, self.loader.load_huggingface_component)
            self.patches._applied = True
            self.patches.apply()
        self.assertEqual(hooks, (self.detection.detect_unet_config, self.loader.load_huggingface_component))

    def forget(self):
        package = sys.modules.get("forge_iris360.native")
        for name in OURS:
            sys.modules.pop(f"forge_iris360.native.{name}", None)
            if package is not None and hasattr(package, name):
                delattr(package, name)

    def built(self, state_dict):
        self.seen.append(dict(state_dict))
        return torch.nn.Module()

    def guess(self, variant="fast"):
        return self.patches.Iris360({"iris360_variant": variant, "hidden_size": 4096})

    def engine(self):
        return self.patches.Iris360Engine(self.guess(), {})

    def test_only_a_marked_flux2_is_an_iris_360(self):
        detect = self.detection.detect_unet_config
        name = f"p.{marker.name('dev')}"
        self.assertEqual(detect({name: 1}, "p."),
                         {"image_model": "iris_360", "iris360_variant": "dev", "hidden_size": 4096})
        self.assertEqual(detect({"p.img_in.weight": 1}, "p."), self.detected)
        self.detected = {"image_model": "flux"}
        self.assertEqual(detect({name: 1}, "p."), self.detected)

    def test_the_mark_stays_on_the_model(self):
        load = self.loader.load_huggingface_component
        mark = torch.ones(1, dtype=torch.uint8)
        transformer = load(self.guess(), "transformer", "diffusers", "Flux2Transformer2DModel", "",
                           {"w": 1, marker.name("fast"): mark})
        self.assertEqual(self.seen, [{"w": 1}])  # Forge would report it as an unexpected tensor
        self.assertEqual(list(transformer.state_dict()), [marker.name("fast")])
        klein = load(Flux2K9B({}), "transformer", "diffusers", "Flux2Transformer2DModel", "", {"w": 1})
        vae = load(self.guess(), "vae", "diffusers", "AutoencoderKLFlux2", "", {"v": 1})
        self.assertEqual((list(klein.state_dict()), list(vae.state_dict())), ([], []))

    def test_registered_once(self):
        self.assertEqual([m.__name__ for m in self.model_list.models], ["Flux2K9B", "Iris360"])
        self.assertEqual(len(self.loader.possible_models), 2)
        self.assertEqual([s.label for s in self.schedulers.schedulers], [schedule.LABEL, schedule.FAST_LABEL])
        self.assertIs(self.schedulers.schedulers_map["Iris 360 Fast"].function, schedule.fast_sigmas)

    def test_preset(self):
        presets = importlib.import_module("forge_iris360.native.presets")
        presets._register_arch()
        presets._register_arch()  # the next UI build
        first = self.preset["iris_360"]["t2i"]
        self.assertEqual((first["scheduler"], first["step"], first["cfg"], first["width"], first["height"]),
                         ("Iris 360 Fast", 8, 1.0, 3200, 1600))

    def test_the_trained_shift(self):
        self.assertEqual(self.guess().sampling_settings, {"shift": 3.0})
        self.assertEqual(self.guess("dev").unet_config, {"hidden_size": 4096})
        self.assertFalse(self.engine().use_shift)

    def test_the_rounded_timestep(self):
        told = self.engine().forge_objects.unet.model.predictor.timestep(torch.tensor([0.970389]))
        self.assertAlmostEqual(told.item(), 0.972, places=6)

    def test_engine_refuses(self):
        engine = self.engine()
        self.addCleanup(script.before_process, types.SimpleNamespace())
        script.before_process(types.SimpleNamespace(enable_hr=True))
        with self.assertRaisesRegex(RuntimeError, "Hires"):
            engine.fix_dimensions(3200, 1600)
        script.before_process(types.SimpleNamespace())
        with self.assertRaisesRegex(RuntimeError, "twice as wide"):
            engine.fix_dimensions(1024, 1024)
        self.assertEqual(engine.fix_dimensions(3200, 1600), (3200, 1600))
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            engine.decode_first_stage(torch.zeros(1, 128, 100, 200))

    def test_decode_closes_the_panorama(self):
        engine = self.engine()
        engine.fix_dimensions(1024, 512)
        ring = torch.rand(2, 128, 32, 64) * 2 - 1
        canvas = torch.cat((ring, ring[..., :geometry.OVERLAP]), -1)
        image = engine.decode_first_stage(canvas)
        expected = ring[:, :3].repeat_interleave(16, 2).repeat_interleave(16, 3)
        self.assertTrue(torch.allclose(image, expected, atol=1e-6))
        self.assertEqual(engine.forge_objects.vae.calls, [((2, 128, 32, 98), False)])

    def test_decode_uses_tiles_when_the_card_is_small(self):
        engine = self.engine()
        full = torch.zeros(1, 128, 100, 234)
        self.assertEqual(engine._needs_tiles(full), True)  # 27.9 GiB in 32-bit on a 32 GiB card
        self.memory.get_total_memory = lambda device: 48 * 2 ** 30
        self.assertEqual(engine._needs_tiles(full), False)
        self.memory.get_total_memory = lambda device: 8 * 2 ** 30
        engine.fix_dimensions(3200, 1600)
        engine.decode_first_stage(torch.zeros(1, 128, 100, 202))
        self.assertEqual(engine.forge_objects.vae.calls, [((1, 128, 100, 234), True)])


if __name__ == "__main__":
    unittest.main()
