"""Vectorize an image on an NVIDIA GPU with the standalone, merged checkpoint."""
import argparse
import re
from pathlib import Path
from PIL import Image
from defusedxml.ElementTree import fromstring
from engine import load, generate

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path(__file__).parent/"checkpoint")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    a = p.parse_args()
    model, tok = load(a.model)
    with Image.open(a.image) as image:
        original, = generate(model, tok, [image], a.max_new_tokens)
        raw = model.select_svg(image, original)
    match = re.search(r"<svg\b.*?</svg\s*>", raw, re.S)
    if not match:
        raise SystemExit("The model did not complete an SVG within the token limit.")
    fromstring(match.group())
    a.output.write_text(match.group(), encoding="utf-8")
