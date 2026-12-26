# Iris 360 support for Forge Neo
# The converter on a toy model in the diffusers layout: every tensor goes to its Forge name with its own bytes, the
# parts Forge joins or orders differently included, and anything that is not a complete Iris 360 is refused.

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file

from forge_iris360 import marker
from tools import convert_iris_360 as convert

H = 8  # the toy's hidden size


def toy(double=2, single=3):
    def tensor(rows, columns=None):
        return torch.randn((rows, columns) if columns else (rows,)).to(torch.bfloat16)

    weights = {
        "x_embedder.weight": tensor(H, 4), "context_embedder.weight": tensor(H, 6),
        "time_guidance_embed.timestep_embedder.linear_1.weight": tensor(H, 5),
        "time_guidance_embed.timestep_embedder.linear_2.weight": tensor(H, H),
        "double_stream_modulation_img.linear.weight": tensor(6 * H, H),
        "double_stream_modulation_txt.linear.weight": tensor(6 * H, H),
        "single_stream_modulation.linear.weight": tensor(3 * H, H),
        "norm_out.linear.weight": tensor(2 * H, H), "proj_out.weight": tensor(4, H),
    }
    for i in range(double):
        block = f"transformer_blocks.{i}."
        for name in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_out.0", "to_add_out"):
            weights[f"{block}attn.{name}.weight"] = tensor(H, H)
        for name in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
            weights[f"{block}attn.{name}.weight"] = tensor(4)
        for name in ("ff", "ff_context"):
            weights[f"{block}{name}.linear_in.weight"] = tensor(6 * H, H)
            weights[f"{block}{name}.linear_out.weight"] = tensor(H, 3 * H)
    for i in range(single):
        block = f"single_transformer_blocks.{i}.attn."
        weights[f"{block}to_qkv_mlp_proj.weight"] = tensor(9 * H, H)
        weights[f"{block}to_out.weight"] = tensor(H, 4 * H)
        weights[f"{block}norm_q.weight"], weights[f"{block}norm_k.weight"] = tensor(4), tensor(4)
    return weights


class TestConvert(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        torch.manual_seed(0)

    def folder(self, weights, name="Iris-360-fast", files=3):
        folder = self.root / name
        folder.mkdir()
        names, weight_map = list(weights), {}
        for i in range(files):
            part = f"diffusion_pytorch_model-{i + 1:05}-of-{files:05}.safetensors"
            shard = {n: weights[n].contiguous() for n in names[i::files]}
            save_file(shard, folder / part)
            weight_map.update(dict.fromkeys(shard, part))
        index = folder / "diffusion_pytorch_model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": weight_map}))
        return folder

    def run_tool(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            convert.main([str(a) for a in args])

    def refused(self, text, *args):
        with self.assertRaises(SystemExit) as raised:
            self.run_tool(*args)
        self.assertIn(text, str(raised.exception))
        self.assertEqual(list(self.root.glob("*.partial")), [])

    def test_every_tensor_arrives(self):
        weights, output = toy(), self.root / "out.safetensors"
        self.run_tool(self.folder(weights), output)
        result = load_file(output)
        self.assertTrue(torch.equal(result.pop(marker.name("fast")), torch.ones(1, dtype=torch.uint8)))
        self.assertEqual(sum(t.numel() for t in result.values()), sum(t.numel() for t in weights.values()))
        self.assertEqual({t.dtype for t in result.values()}, {torch.bfloat16})

        def same(name, *sources):
            self.assertTrue(torch.equal(result[name], torch.cat([weights[s] for s in sources])), name)

        same("img_in.weight", "x_embedder.weight")
        same("time_in.out_layer.weight", "time_guidance_embed.timestep_embedder.linear_2.weight")
        same("final_layer.linear.weight", "proj_out.weight")
        block = "transformer_blocks.1.attn."
        same("double_blocks.1.img_attn.qkv.weight", *(f"{block}to_{x}.weight" for x in "qkv"))
        same("double_blocks.1.txt_attn.qkv.weight", *(f"{block}add_{x}_proj.weight" for x in "qkv"))
        same("double_blocks.1.txt_attn.norm.key_norm.scale", f"{block}norm_added_k.weight")
        same("double_blocks.0.txt_mlp.2.weight", "transformer_blocks.0.ff_context.linear_out.weight")
        same("single_blocks.2.linear1.weight", "single_transformer_blocks.2.attn.to_qkv_mlp_proj.weight")
        # diffusers keeps (scale, shift), Forge reads (shift, scale)
        scale, shift = weights["norm_out.linear.weight"].chunk(2)
        self.assertTrue(torch.equal(result["final_layer.adaLN_modulation.1.weight"], torch.cat((shift, scale))))

    def test_metadata_and_variant(self):
        output = self.root / "out.safetensors"
        self.run_tool(self.folder(toy(), "renamed", files=1), output, "--variant", "dev")
        with safe_open(output, "pt") as f:
            self.assertEqual(marker.variant_of(f.keys()), "dev")
            self.assertEqual(f.metadata()["iris360_variant"], "dev")
            self.assertIn("Noncommercial", f.metadata()["license"])

    def test_single_file_without_index(self):
        folder = self.root / "Iris-360-dev"
        folder.mkdir()
        save_file(toy(), folder / "model.safetensors")
        self.run_tool(folder, self.root / "out.safetensors")
        self.assertIn(marker.name("dev"), load_file(self.root / "out.safetensors"))

    def test_refusals(self):
        output = self.root / "out.safetensors"
        good = self.folder(toy())
        self.refused("--variant", self.folder(toy(), "renamed"), output)
        self.refused("dev-base", self.folder(toy(), "Iris-360-dev-base"), output)
        self.refused("must be a .safetensors", good, self.root / "out.bin")
        quantized = {**toy(), "proj_out.weight_scale": torch.ones(4)}
        self.refused("8-bit", self.folder(quantized, "Iris-360-fast-int8"), output)
        self.refused("unknown tensors", self.folder({**toy(), "other.weight": torch.ones(1)}, "fast-other"), output)
        for missing in ("proj_out.weight", "transformer_blocks.0.attn.to_k.weight",
                        "single_transformer_blocks.1.attn.to_out.weight"):
            weights = toy()
            del weights[missing]
            self.refused("incomplete", self.folder(weights, f"fast-{missing}"), output)
        next(good.glob("*00002-of*")).unlink()
        self.refused("incomplete download", good, output)
        self.assertFalse(output.exists())
        output.write_bytes(b"mine")
        self.refused("already exists", self.folder(toy(), "fast-again"), output)
        self.assertEqual(output.read_bytes(), b"mine")

    def test_truncated_file(self):
        folder = self.folder(toy(), files=1)
        part = next(folder.glob("*.safetensors"))
        part.write_bytes(part.read_bytes()[:-50])
        self.refused("ends early", folder, self.root / "out.safetensors")
        self.assertFalse((self.root / "out.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
