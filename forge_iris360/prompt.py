# Iris 360 support for Forge Neo
# The text the model expects around the user's caption. Every caption it was trained on opens and closes with the
# same words, and by default says that nobody is in the scene.

import re
from bisect import bisect_right

OPENING = "A seamless 360-degree equirectangular panorama"
CLOSING = (", with continuous left-right wrap, a stable horizon, natural lighting, and detailed textures.")
NO_PEOPLE = "No people are present anywhere in the space."
MAX_TOKENS = 512

# an opening the user typed; the template says the same, so it goes
_TYPED = re.compile(r"(?:A (?:high-quality )?360-degree panorama of"
                    r"|A complete equirectangular 360 scene:"
                    r"|A panoramic 360-degree environment of"
                    r"|A seamless 360-degree equirectangular panorama of)(?: |$)")
_PARAGRAPHS = re.compile(r"[ \t]*\n[ \t]*\n\s*")
_FINISHED = re.compile("[.!?][\"'\u201d\u2019)\\]]*$")


def _flat(text: str) -> str:
    return " ".join(text.split())


def is_complete(text: str) -> bool:
    """Whether the text already carries the template."""
    flat = _flat(text)
    return flat.startswith(OPENING) and flat.endswith(CLOSING)


def compose(caption: str, no_people: bool = True) -> str:
    """The full prompt of a caption."""
    if is_complete(caption):
        return _flat(caption)
    caption = caption.strip()
    if no_people and caption and NO_PEOPLE.rstrip(".") not in _flat(caption):
        # after the first paragraph, which describes the place; the ones after it go into details
        first, *rest = _PARAGRAPHS.split(caption, maxsplit=1)
        stop = "" if _FINISHED.search(first) else "."
        caption = " ".join((f"{first}{stop} {NO_PEOPLE}", *rest))
    caption = _TYPED.sub("", _flat(caption), count=1) if _TYPED.match(_flat(caption)) else _flat(caption)
    caption = caption.rstrip(".!?").rstrip()
    return f"{OPENING} of {caption}{CLOSING}" if caption else f"{OPENING}{CLOSING}"


def fit(caption: str, no_people: bool, count) -> tuple[str, int]:
    """The full prompt and how many words were dropped from the caption's end so that `count(prompt)` stays within
    the model's 512 tokens: without this a long caption would push the closing words out of the training length."""
    whole = compose(caption, no_people)
    if count(whole) <= MAX_TOKENS or is_complete(caption):
        return whole, 0
    ends = [word.end() for word in re.finditer(r"\S+", caption)]
    kept = bisect_right(ends, MAX_TOKENS, key=lambda end: count(compose(caption[:end], no_people)))
    if not kept:
        return whole, 0
    return compose(caption[:ends[kept - 1]], no_people), len(ends) - kept
