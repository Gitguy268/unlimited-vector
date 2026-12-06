"""Measure the released reconstructor on four published Observable Plot fixtures."""
import hashlib
import io
import re
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity
from engine import load, generate, render

REV = "2245188895e95ef2043f0ad12c2f900d6e48ef1a"

def light_theme(svg):
    # CairoSVG does not implement intrinsic CSS sizing or the light-dark function.
    # Preserve the explicit SVG viewport and select the fixture’s light-mode color.
    svg = re.sub(r"height:\s*(auto|intrinsic);", "", svg)
    return re.sub(r"light-dark\(([^,]+),[^)]+\)", r"\1", svg).replace("var(--plot-background)", "white")

def run(fixtures):
    model, tokenizer = load(Path("/store/release/unlimited-vector/checkpoint"))
    images = []
    for svg in fixtures.values():
        native = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=light_theme(svg).encode(), background_color="white")))
        if (np.array(native.convert("RGB")).min(2) < 225).sum() < 100:
            raise ValueError("Chart fixture rendered with too few foreground pixels")
        images.append(ImageOps.pad(native.convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS, color="white"))
    originals = generate(model, tokenizer, images, 4096)
    results = []
    for (name, fixture), image, original in zip(fixtures.items(), images, originals):
        selected = model.select_svg(image, original)
        reference = np.array(image.resize((256,256), Image.Resampling.LANCZOS))
        row = dict(name=name, source=f"https://github.com/observablehq/plot/blob/{REV}/test/output/{name}",
                   sha256=hashlib.sha256(fixture.encode()).hexdigest(), used_chart_head=selected!=original)
        for tag, text in [("base",original),("unlimited-vector",selected)]:
            found=re.search(r"<svg\b.*?</svg\s*>", text, re.S)
            metrics=dict(renderable_vector=False,ink_iou=0.,ssim=0.)
            if found:
                from defusedxml.ElementTree import fromstring
                try:
                    root=fromstring(found.group())
                    if any(n.tag.split("}")[-1].lower() in {"image","script","foreignobject"} for n in root.iter()):
                        raise ValueError("Non-vector content")
                    predicted=np.array(render(found.group(),256))
                    a,b=reference.min(2)<225,predicted.min(2)<225
                    metrics=dict(renderable_vector=True,ink_iou=float((a&b).sum()/max(1,(a|b).sum())),
                                 ssim=float(structural_similarity(reference,predicted,channel_axis=2,data_range=255)))
                except (ValueError,TypeError,SyntaxError,OSError,RuntimeError,OverflowError):
                    pass
            row[tag]=metrics
        results.append(row)
    summary={}
    for tag in ("base","unlimited-vector"):
        summary[tag]={key:float(np.mean([r[tag][key] for r in results])) for key in ("ink_iou","ssim","renderable_vector")}
    return dict(corpus="Observable Plot",revision=REV,greedy_max_new_tokens=4096,
                preprocessing="Use light theme and explicit SVG viewport, render at native size, pad to 512 by 512 on white, score against 256-pixel input.",
                summary=summary,samples=results)
