"""Convert an Iris 360 transformer (speridlabs/iris-360, diffusers layout) into one checkpoint Forge Neo loads.

    python convert_iris_360.py <Iris-360-fast or Iris-360-dev folder> <output.safetensors>

The weights keep their exact values: tensors are renamed, each block's separate q, k and v become one qkv, and the two
halves of the output modulation change places (diffusers stores scale and shift, Forge shift and scale). All of it is
a copy of bytes, so no torch is needed and memory use stays low. One small tensor marks the file as an Iris 360 (see
forge_iris360/marker.py).
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_iris360 import marker

CHUNK = 64 * 1024 * 1024
FLOATS = ("BF16", "F16", "F32")
LICENSE = "Iris 360 DEV Noncommercial Open Weights License; FLUX Non-Commercial License v2.1"

TOP = {
    "x_embedder": "img_in",
    "context_embedder": "txt_in",
    "time_guidance_embed.timestep_embedder.linear_1": "time_in.in_layer",
    "time_guidance_embed.timestep_embedder.linear_2": "time_in.out_layer",
    "double_stream_modulation_img.linear": "double_stream_modulation_img.lin",
    "double_stream_modulation_txt.linear": "double_stream_modulation_txt.lin",
    "single_stream_modulation.linear": "single_stream_modulation.lin",
    "norm_out.linear": "final_layer.adaLN_modulation.1",
    "proj_out": "final_layer.linear",
}
DOUBLE = {
    "attn.norm_q.weight": "img_attn.norm.query_norm.scale",
    "attn.norm_k.weight": "img_attn.norm.key_norm.scale",
    "attn.norm_added_q.weight": "txt_attn.norm.query_norm.scale",
    "attn.norm_added_k.weight": "txt_attn.norm.key_norm.scale",
    "attn.to_out.0.weight": "img_attn.proj.weight",
    "attn.to_add_out.weight": "txt_attn.proj.weight",
    "ff.linear_in.weight": "img_mlp.0.weight",
    "ff.linear_out.weight": "img_mlp.2.weight",
    "ff_context.linear_in.weight": "txt_mlp.0.weight",
    "ff_context.linear_out.weight": "txt_mlp.2.weight",
}
SINGLE = {
    "attn.to_qkv_mlp_proj.weight": "linear1.weight",
    "attn.to_out.weight": "linear2.weight",
    "attn.norm_q.weight": "norm.query_norm.scale",
    "attn.norm_k.weight": "norm.key_norm.scale",
}
SWAPPED = "final_layer.adaLN_modulation.1.weight"
_BLOCK = re.compile(r"(single_)?transformer_blocks\.(\d+)\.(.+)")
_QKV = re.compile(r"attn\.(?:to_([qkv])|add_([qkv])_proj)\.weight")


def target(name):
    """Where a diffusers tensor goes: (Forge name, position in it), or None for a name the model does not have."""
    if block := _BLOCK.fullmatch(name):
        single, index, rest = block.groups()
        if single:
            return (f"single_blocks.{index}.{SINGLE[rest]}", 0) if rest in SINGLE else None
        if part := _QKV.fullmatch(rest):
            stream = "img" if part[1] else "txt"
            return f"double_blocks.{index}.{stream}_attn.qkv.weight", "qkv".index(part[1] or part[2])
        return (f"double_blocks.{index}.{DOUBLE[rest]}", 0) if rest in DOUBLE else None
    module, _, leaf = name.rpartition(".")
    return (f"{TOP[module]}.weight", 0) if module in TOP and leaf == "weight" else None


def read_header(path):
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header, 8 + length


def shards(folder):
    """The folder's weight files: the ones its index names, or its only .safetensors file."""
    index = sorted(folder.glob("*.safetensors.index.json"))
    if index:
        weight_map = json.loads(index[0].read_text(encoding="utf-8"))["weight_map"]
        files = [folder / name for name in sorted(set(weight_map.values()))]
    else:
        weight_map, files = None, sorted(folder.glob("*.safetensors"))
        if len(files) != 1:
            raise SystemExit(f"{folder} has no .safetensors.index.json and {len(files)} .safetensors files")
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise SystemExit(f"incomplete download, missing: {', '.join(missing)}")
    return files, weight_map


def plan(headers):
    """The output's tensors from the shards' headers: {name: (dtype, shape, [(file, position, size), ...])}."""
    parts, unknown = {}, []
    for file, (header, start) in headers.items():
        for name, entry in header.items():
            place = target(name)
            if place is None:
                unknown.append(name)
                continue
            begin, end = entry["data_offsets"]
            parts.setdefault(place[0], {})[place[1]] = (entry, (file, start + begin, end - begin))
    if any(name.endswith("_scale") for name in unknown):
        raise SystemExit("this is an 8-bit folder, in a format Forge Neo does not read: use the full precision one "
                         "(Iris-360-fast or Iris-360-dev)")
    if unknown:
        raise SystemExit(f"not an Iris 360 transformer, unknown tensors: {sorted(unknown)[:5]}")

    planned = {}
    for name, found in sorted(parts.items()):
        wanted = 3 if name.endswith("qkv.weight") else 1
        if sorted(found) != list(range(wanted)):
            raise SystemExit(f"{name} is incomplete: {len(found)} of {wanted} parts")
        entries = [found[i][0] for i in range(wanted)]
        sources = [found[i][1] for i in range(wanted)]
        dtype, shape = entries[0]["dtype"], list(entries[0]["shape"])
        if dtype not in FLOATS or any(e["dtype"] != dtype or e["shape"] != shape for e in entries):
            raise SystemExit(f"{name}: unexpected type or shape {[(e['dtype'], e['shape']) for e in entries]}")
        if name == SWAPPED:
            file, position, size = sources[0]
            half = size // 2
            if shape[0] % 2:
                raise SystemExit(f"{name}: unexpected shape {shape}")
            sources = [(file, position + half, half), (file, position, half)]
        shape[0] *= wanted
        planned[name] = (dtype, shape, sources)
    check_complete(planned)
    return planned


def check_complete(planned):
    """Every tensor of the model is there: the ones outside the blocks, and the same set in every block."""
    missing = {f"{name}.weight" for name in TOP.values()} - set(planned)
    leaves = {"double_blocks": {*DOUBLE.values(), "img_attn.qkv.weight", "txt_attn.qkv.weight"},
              "single_blocks": set(SINGLE.values())}
    for kind, names in leaves.items():
        blocks = {int(name.split(".")[1]) for name in planned if name.startswith(f"{kind}.")}
        count = max(blocks, default=0) + 1
        missing |= {f"{kind}.{i}.{leaf}" for i in range(count) for leaf in names} - set(planned)
    if missing:
        raise SystemExit(f"incomplete model, missing: {sorted(missing)[:5]}")


def variant_from(folder):
    name = folder.name.lower()
    if "base" in name:
        raise SystemExit("Iris-360-dev-base needs a guidance Forge Neo does not have: use Iris-360-fast or "
                         "Iris-360-dev")
    return next((v for v in marker.VARIANTS if v in name), None)


def write(planned, variant, output, source):
    layout, offset = {}, 0
    for name, (dtype, shape, sources) in planned.items():
        size = sum(s[2] for s in sources)
        layout[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    layout[marker.name(variant)] = {"dtype": "U8", "shape": [1], "data_offsets": [offset, offset + 1]}
    metadata = {"format": "pt", "iris360_variant": variant, "source": f"speridlabs/iris-360 {source}",
                "license": LICENSE}
    header = json.dumps({"__metadata__": metadata, **layout}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    expected = 8 + len(header) + offset + 1

    output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output.parent).free
    if free < expected:
        raise SystemExit(f"not enough disk space: {expected / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
    partial = output.with_name(output.name + ".partial")
    handles = {}
    try:
        with open(partial, "wb") as out:
            out.write(struct.pack("<Q", len(header)))
            out.write(header)
            for i, (_, _, sources) in enumerate(planned.values(), 1):
                for file, position, left in sources:
                    handle = handles.get(file) or handles.setdefault(file, open(file, "rb"))
                    handle.seek(position)
                    while left:
                        block = handle.read(min(CHUNK, left))
                        if not block:
                            raise SystemExit(f"{file.name} ends early: download it again")
                        out.write(block)
                        left -= len(block)
                if i % 25 == 0 or i == len(planned):
                    print(f"{i}/{len(planned)} tensors", flush=True)
            out.write(b"\x01")
        if partial.stat().st_size != expected:
            raise SystemExit(f"wrote {partial.stat().st_size} bytes instead of {expected}")
        os.replace(partial, output)
    finally:
        for handle in handles.values():
            handle.close()
        partial.unlink(missing_ok=True)
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert an Iris 360 transformer for Forge Neo.")
    parser.add_argument("folder", type=Path, help="the downloaded Iris-360-fast or Iris-360-dev folder")
    parser.add_argument("output", type=Path, help="the .safetensors file to write")
    parser.add_argument("--variant", choices=marker.VARIANTS, help="which model it is, when the folder was renamed")
    args = parser.parse_args(argv)

    folder = args.folder.resolve()
    if not folder.is_dir():
        raise SystemExit(f"no such folder: {folder}")
    if args.output.suffix.lower() != ".safetensors":
        raise SystemExit("the output must be a .safetensors file")
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists")
    variant = args.variant or variant_from(folder)
    if variant is None:
        raise SystemExit("cannot tell the model from the folder's name: add --variant fast or --variant dev")

    files, weight_map = shards(folder)
    headers = {file: read_header(file) for file in files}
    if weight_map is not None and {n for header, _ in headers.values() for n in header} != set(weight_map):
        raise SystemExit("the index and the weight files disagree: download the folder again")
    planned = plan(headers)
    size = write(planned, variant, args.output, folder.name)
    print(f"wrote {args.output}: Iris 360 {variant}, {len(planned)} tensors, {size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
