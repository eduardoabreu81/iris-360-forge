# Iris 360 support for Forge Neo
# The generation callbacks with Forge's processing object stubbed.

import sys
import types
import unittest
from unittest import mock

from PIL import Image

from forge_iris360 import photosphere, prompt, schedule, script


class ImageRNG:
    def __init__(self, shape, seeds, **kwargs):
        self.shape, self.seeds, self.kwargs = shape, seeds, kwargs


def processing(variant="fast", iris=True, **fields):
    model = types.SimpleNamespace(
        is_iris_360=iris, iris360_variant=variant, ref_latents=[],
        text_processing_engine_qwen=types.SimpleNamespace(tokenize=lambda text: text.split()))
    p = types.SimpleNamespace(
        sd_model=model, width=3200, height=1600, steps=8, scheduler=schedule.FAST_LABEL, prompts=["a hall", "a hall"],
        seeds=[1, 2], subseeds=[3, 4], subseed_strength=0, seed_resize_from_h=-1, seed_resize_from_w=-1,
        rng=ImageRNG((128, 100, 200), [1, 2]), extra_generation_params={}, comments=[])
    p.comment = p.comments.append
    for key, value in fields.items():
        setattr(p, key, value)
    return p


class TestScript(unittest.TestCase):
    def setUp(self):
        rng = types.ModuleType("modules.rng")
        rng.ImageRNG = ImageRNG
        modules = types.ModuleType("modules")
        modules.rng = rng
        patched = mock.patch.dict(sys.modules, {"modules": modules, "modules.rng": rng})
        patched.start()
        self.addCleanup(patched.stop)
        self.addCleanup(script.before_process, processing())

    def test_the_noise_covers_the_overlap(self):
        p = processing()
        script.before_process_batch(p)
        self.assertEqual((p.rng.shape, p.rng.seeds), ((128, 100, 202), [1, 2]))
        self.assertEqual((p.width, p.comments), (3200, []))

    def test_other_models_are_left_alone(self):
        p = processing(iris=False, scheduler="Automatic")
        rng = p.rng
        script.before_process_batch(p)
        script.process_batch(p)
        self.assertIs(p.rng, rng)
        self.assertEqual((p.scheduler, p.prompts), ("Automatic", ["a hall", "a hall"]))

    def test_automatic_schedule(self):
        for variant, steps, label in (("fast", 8, schedule.FAST_LABEL), ("fast", 12, schedule.LABEL),
                                      ("dev", 8, schedule.LABEL)):
            p = processing(variant, steps=steps, scheduler="Automatic")
            script.before_process_batch(p)
            self.assertEqual(p.scheduler, label)
        p = processing(scheduler="Beta")
        script.before_process_batch(p)
        self.assertEqual(p.scheduler, "Beta")

    def test_notes(self):
        p = processing(width=2048, height=1024)
        p.sd_model.ref_latents = [object()]
        script.before_process_batch(p)
        self.assertEqual(len(p.comments), 2)

    def test_prompts(self):
        p = processing()
        script.process_batch(p)
        self.assertEqual(p.prompts, [prompt.compose("a hall")] * 2)
        self.assertEqual(p.extra_generation_params, {})
        p = processing()
        script.process_batch(p, people=True)
        self.assertEqual(p.prompts[0], prompt.compose("a hall", no_people=False))
        self.assertEqual(p.extra_generation_params, {script.INFO_PEOPLE: True})
        p = processing()
        script.process_batch(p, raw=True, people=True)
        self.assertEqual(p.prompts[0], "a hall")
        self.assertEqual(p.extra_generation_params, {script.INFO_RAW: True})

    def test_refusals_last_one_generation(self):
        script.before_process(processing(init_images=[object()]))
        self.assertIn("txt2img", script.refusal())
        script.before_process(processing(enable_hr=True))
        self.assertIn("Hires", script.refusal())
        script.before_process(processing(enable_hr=False))
        self.assertIsNone(script.refusal())

    def test_only_finished_panoramas_are_marked(self):
        def saved(p, size=(64, 32), filename="a.png"):
            params = types.SimpleNamespace(p=p, image=Image.new("RGB", size), filename=filename, pnginfo={})
            script.before_image_saved(params)
            return photosphere.XMP_KEY in params.pnginfo

        p = processing(width=64, height=32)
        self.assertTrue(saved(p))
        self.assertFalse(saved(p, size=(128, 64)))  # a grid of four
        self.assertFalse(saved(p, filename="a.jpg"))
        self.assertFalse(saved(processing(iris=False, width=64, height=32)))
        self.assertFalse(saved(None))


if __name__ == "__main__":
    unittest.main()
