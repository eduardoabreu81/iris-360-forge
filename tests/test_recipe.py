# Iris 360 support for Forge Neo
# The numbers and texts the model was trained with: schedules, prompt template, seam and size rules, 360 metadata.
# The schedule and prompt values were checked against the model's own SDK.

import io
import math
import unittest
from xml.etree import ElementTree

import torch
from PIL import Image, PngImagePlugin

from forge_iris360 import geometry, marker, photosphere, prompt, schedule


class TestSchedule(unittest.TestCase):
    def test_fast(self):
        expected = [1.0, 0.993257, 0.984521, 0.970389, 0.940411, 0.875886, 0.732544, 0.455604, 0.0]
        self.assertTrue(torch.allclose(schedule.fast_sigmas(8), torch.tensor(expected), atol=1e-6))

    def test_fast_points_are_the_dev_grid(self):
        dev = schedule.sigmas(50)
        self.assertTrue(torch.equal(schedule.fast_sigmas(8)[:-1], dev[list(schedule.FAST_NODES)]))

    def test_dev(self):
        sigmas = schedule.sigmas(50)
        self.assertEqual((len(sigmas), sigmas[0].item(), sigmas[-1].item()), (51, 1.0, 0.0))
        self.assertTrue(bool((sigmas[1:] < sigmas[:-1]).all()))
        t = 0.5  # step 25 of 50 sits at 0.5 before the shift
        self.assertAlmostEqual(sigmas[25].item(), math.exp(3) / (math.exp(3) + 1 / t - 1), places=6)

    def test_timestep_is_rounded_as_the_model_saw_it(self):
        told = schedule.timestep(schedule.fast_sigmas(8)) * 1000
        self.assertEqual([round(t, 2) for t in told.tolist()], [1000, 992, 984, 972, 940, 876, 732, 456, 0])
        self.assertEqual(told.dtype, torch.float32)

    def test_fast_is_eight_steps(self):
        with self.assertRaisesRegex(ValueError, "8 steps, not 20"):
            schedule.fast_sigmas(20)


class TestPrompt(unittest.TestCase):
    def test_template(self):
        self.assertEqual(
            prompt.compose("a salt mine turned into a concert hall."),
            "A seamless 360-degree equirectangular panorama of a salt mine turned into a concert hall. No people are "
            "present anywhere in the space, with continuous left-right wrap, a stable horizon, natural lighting, and "
            "detailed textures.")

    def test_people(self):
        self.assertNotIn("No people", prompt.compose("a busy market", no_people=False))
        said = prompt.compose("a hall. No people are present anywhere in the space.")
        self.assertEqual(said.count("No people"), 1)

    def test_sentence_ends_the_first_paragraph(self):
        text = prompt.compose("A long hall\n\nTall windows on the left")
        self.assertIn("of A long hall. No people are present anywhere in the space. Tall windows on the left,", text)

    def test_never_wrapped_twice(self):
        whole = prompt.compose("a mossy ravine")
        self.assertEqual(prompt.compose(whole), whole)
        self.assertEqual(prompt.compose("A 360-degree panorama of a mossy ravine"), whole)

    def test_empty(self):
        self.assertTrue(prompt.compose("  ").startswith("A seamless 360-degree equirectangular panorama, with"))

    def test_long_captions_lose_their_last_words(self):
        def count(text):
            return len(text.split())

        caption = " ".join(f"w{i}" for i in range(600))
        text, dropped = prompt.fit(caption, True, count)
        self.assertLessEqual(count(text), prompt.MAX_TOKENS)
        self.assertTrue(text.endswith(prompt.CLOSING))
        self.assertIn(f"w{599 - dropped}. No people", text)
        self.assertGreater(count(prompt.compose(" ".join(caption.split()[:601 - dropped]))), prompt.MAX_TOKENS)
        self.assertEqual(prompt.fit("a mossy ravine", True, count), (prompt.compose("a mossy ravine"), 0))


class TestGeometry(unittest.TestCase):
    def test_canvas(self):
        self.assertEqual(geometry.canvas(3200, 1600), (100, 202))

    def test_sizes(self):
        self.assertIsNone(geometry.size_problem(3200, 1600))
        self.assertIsNone(geometry.size_problem(1024, 512))
        for size in ((1024, 1024), (1600, 3200), (3216, 1608), (512, 256), (8224, 4112)):
            self.assertIn("3200x1600", geometry.size_problem(*size), size)

    def test_a_ring_comes_back_whole(self):
        # columns numbered around the ring: the canvas repeats the first two, the context the ones across the seam
        width = 1024
        columns = torch.arange(width // 16)
        ring = columns[torch.arange(width // 16 + geometry.OVERLAP) % len(columns)]
        extended = geometry.extend(ring[None].float())[0]
        start = torch.arange(-geometry.CONTEXT, width // 16 + geometry.OVERLAP + geometry.CONTEXT)
        self.assertTrue(torch.equal(extended, columns[start % len(columns)].float()))
        pixels = extended.repeat_interleave(16)[None]
        self.assertTrue(torch.allclose(geometry.close(pixels)[0], columns.float().repeat_interleave(16)))

    def test_the_repeated_strip_fades_into_the_start(self):
        width, context, overlap = 1024, 256, 32
        pixels = torch.zeros(1, context + width + overlap + context)
        pixels[:, context + width:context + width + overlap] = 1.0
        closed = geometry.close(pixels)
        self.assertEqual(closed.shape, (1, width))
        self.assertTrue(torch.allclose(closed[0, :overlap], 1 - torch.arange(overlap) / overlap))
        self.assertEqual(closed[0, overlap:].abs().max().item(), 0)


class TestMarks(unittest.TestCase):
    def test_variant(self):
        self.assertEqual(marker.variant_of({"model.iris360_dev": 1}, "model."), "dev")
        self.assertIsNone(marker.variant_of({"img_in.weight": 1}))

    def test_photo_sphere(self):
        info = PngImagePlugin.PngInfo()
        info.add_text(photosphere.XMP_KEY, photosphere.xmp(3200, 1600))  # what Forge does with pnginfo
        stream = io.BytesIO()
        Image.new("RGB", (8, 4)).save(stream, "PNG", pnginfo=info)
        self.assertIn(b"iTXtXML:com.adobe.xmp\0", stream.getvalue())
        text = Image.open(stream).info[photosphere.XMP_KEY]
        tree = ElementTree.fromstring(text[text.index("<x:"):text.index("<?xpacket end")])
        space = "{http://ns.google.com/photos/1.0/panorama/}"
        self.assertEqual(tree.find(f".//{space}ProjectionType").text, "equirectangular")
        self.assertEqual(tree.find(f".//{space}FullPanoWidthPixels").text, "3200")


if __name__ == "__main__":
    unittest.main()
