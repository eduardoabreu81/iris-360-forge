# Iris 360 support for Forge Neo
# The script's generation callbacks: the canvas with its overlap past the seam, the model's prompt template, the
# schedule behind "Automatic", and what the model cannot do.

from . import geometry, photosphere, prompt, schedule

INFO_RAW = "Iris 360 raw prompt"
INFO_PEOPLE = "Iris 360 people"

_refusal = None


def refusal() -> str | None:
    return _refusal


def is_iris_360(sd_model) -> bool:
    return getattr(sd_model, "is_iris_360", False)


def before_process(p) -> None:
    """Note what this generation asks for that an Iris 360 cannot do. Forge loads the checkpoint after this, so
    p.sd_model is still the previous model: only the Iris 360 engine ever reads the note."""
    global _refusal
    _refusal = None
    if getattr(p, "init_images", None) is not None:
        _refusal = "it paints a panorama from a prompt: use the txt2img tab."
    elif getattr(p, "enable_hr", False):
        _refusal = "turn off Hires. fix: a second pass would break the seam. Upscale the panorama in Extras."


def before_process_batch(p) -> None:
    if not is_iris_360(p.sd_model):
        return
    from modules import rng

    channels = p.rng.shape[0]
    p.rng = rng.ImageRNG((channels, *geometry.canvas(p.width, p.height)), p.seeds, subseeds=p.subseeds,
                         subseed_strength=p.subseed_strength, seed_resize_from_h=p.seed_resize_from_h,
                         seed_resize_from_w=p.seed_resize_from_w)
    if (p.scheduler or "Automatic") == "Automatic":
        # Forge would take "Flux2", whose shift is not this model's
        fast = p.sd_model.iris360_variant == "fast" and p.steps == len(schedule.FAST_NODES)
        p.scheduler = schedule.FAST_LABEL if fast else schedule.LABEL
    if p.width != geometry.WIDTH:
        p.comment(f"Iris 360 was made for {geometry.WIDTH}x{geometry.HEIGHT}: other sizes are untested.")
    if getattr(p.sd_model, "ref_latents", None):
        p.comment("Iris 360: the reference images are ignored, the panorama comes from the prompt alone.")


def process_batch(p, raw: bool = False, people: bool = False) -> None:
    """The prompts as the model expects them. Forge restores the user's own text before it writes the infotext."""
    if not is_iris_360(p.sd_model):
        return
    if raw:
        p.extra_generation_params[INFO_RAW] = True
        return
    if people:
        p.extra_generation_params[INFO_PEOPLE] = True

    def count(text):
        return len(p.sd_model.text_processing_engine_qwen.tokenize(text))

    texts = {}
    for caption in dict.fromkeys(p.prompts):
        texts[caption], dropped = prompt.fit(caption, not people, count)
        if dropped:
            p.comment(f"Iris 360: the prompt is longer than the model reads, its last {dropped} words were left out.")
    p.prompts = [texts[caption] for caption in p.prompts]


def before_image_saved(params) -> None:
    """Mark the saved PNG as a 360 panorama."""
    p = params.p
    if (p is None or not is_iris_360(getattr(p, "sd_model", None)) or params.image.size != (p.width, p.height)
            or not params.filename.lower().endswith(".png")):
        return
    params.pnginfo[photosphere.XMP_KEY] = photosphere.xmp(*params.image.size)
