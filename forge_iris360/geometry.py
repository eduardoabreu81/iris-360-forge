# Iris 360 support for Forge Neo
# The panorama's canvas, and how its decode closes the ring.
#
# A panorama W pixels wide is sampled on a canvas of W + 32: the last 32 pixels go past the seam and paint the start
# of the image a second time. Decoding takes three steps:
#   - extend: 256 pixels of the opposite side are added at each edge, so the VAE's convolutions see a closed ring;
#   - the VAE decodes;
#   - close: the added context is cut, and the repeated 32 pixels fade into the start of the image.
#
# Everything here counts in tokens of 16 pixels, the size of Forge's FLUX.2 latent cells.

TOKEN = 16
OVERLAP = 2
CONTEXT = 16

WIDTH, HEIGHT = 3200, 1600  # the size the model was made for
MIN_WIDTH, MAX_WIDTH, WIDTH_STEP = 1024, 8192, 32


def size_problem(width: int, height: int) -> str | None:
    """What is wrong with a panorama size, or None."""
    if width != 2 * height:
        return f"a panorama is twice as wide as it is tall, not {width}x{height}: use {WIDTH}x{HEIGHT}."
    if width % WIDTH_STEP or not MIN_WIDTH <= width <= MAX_WIDTH:
        return (f"the width must be a multiple of {WIDTH_STEP} from {MIN_WIDTH} to {MAX_WIDTH}, not {width}: "
                f"use {WIDTH}x{HEIGHT}.")
    return None


def canvas(width: int, height: int) -> tuple[int, int]:
    """Rows and columns of the latent canvas of a panorama."""
    return height // TOKEN, width // TOKEN + OVERLAP


def extend(latents):
    """The canvas [..., columns] with the context of the opposite side at each edge."""
    import torch

    period = latents.shape[-1] - OVERLAP
    before = latents[..., period - CONTEXT:period]
    after = latents[..., OVERLAP:OVERLAP + CONTEXT]
    return torch.cat((before, latents, after), dim=-1)


def close(pixels):
    """The finished panorama from the decode of an extended canvas, [..., width]."""
    import torch

    context, overlap = CONTEXT * TOKEN, OVERLAP * TOKEN
    ring = pixels[..., context:-context]
    start, repeated = ring[..., :overlap], ring[..., -overlap:]
    # the first column is all from the repeated strip, which is the true neighbour of the image's last column
    weight = torch.arange(overlap, device=pixels.device, dtype=pixels.dtype) / overlap
    return torch.cat((torch.lerp(repeated, start, weight), ring[..., overlap:-overlap]), dim=-1)
