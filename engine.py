"""Image-conditioned adapter training and paired evaluation for Unlimited SVG."""
import contextlib
import io
import json
import math
import re
from pathlib import Path

import cairosvg
import numpy as np
import torch
from defusedxml import ElementTree
from PIL import Image, ImageOps
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file
from skimage.metrics import structural_similarity
from transformers import AutoModel, AutoTokenizer

BASE_ID = "baidu/Unlimited-SVG"
REV = "b639846504cd82058351bd2db65da17c4a848b6c"
STORE = Path("/store")
OUT = STORE / "unlimited-vector"
BASE = STORE / "base"
IMAGE_TOKEN = 128815
IMAGE_LENGTH = 32 * 33 + 1
DECODE_LIMIT = 1536

def load(base=BASE, device="cuda"):
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    weights = list(Path(base).glob("model*.safetensors"))
    opts = {"low_cpu_mem_usage": True}
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as f:
            if f.metadata() is None:
                opts = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
    model = AutoModel.from_pretrained(base, trust_remote_code=True, use_safetensors=True,
                                      torch_dtype=torch.bfloat16, attn_implementation="eager", **opts)
    return model.eval().to(device), tok

def render(svg, size):
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=size, output_height=size,
                           background_color="white")
    return Image.open(io.BytesIO(png)).convert("RGB")

def inputs(tok, image, target=None):
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    rgb = ImageOps.pad(rgb, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127,127,127))
    px = torch.from_numpy(np.array(rgb)).permute(2,0,1).float().div_(127.5).sub_(1)
    px = px.to(device="cuda", dtype=torch.bfloat16).unsqueeze(0)
    prefix = [0] + [IMAGE_TOKEN]*IMAGE_LENGTH + tok.encode(" SVG:", add_special_tokens=False)
    answer = [] if target is None else tok.encode(target, add_special_tokens=False) + [tok.eos_token_id]
    ids = torch.tensor([prefix+answer], device="cuda")
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, 1:1+IMAGE_LENGTH] = True
    args = dict(input_ids=ids, attention_mask=torch.ones_like(ids), images_seq_mask=mask,
                images=[(px.new_zeros(1), px)], images_spatial_crop=torch.tensor([[1,1]]))
    if answer:
        labels = ids.clone()
        labels[:, :len(prefix)] = -100
        args["labels"] = labels
    return args

def read_rows(split):
    rows = (json.loads(s) for s in Path(__file__).with_name("pairs.jsonl").read_text().splitlines())
    return [r for r in rows if r["split"] == split]

def loss(model, tok, row):
    args = inputs(tok, render(row["svg"], 512), row["svg"])
    with contextlib.redirect_stdout(io.StringIO()), torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**args, use_cache=False).loss

def validate(model, tok):
    model.eval()
    with torch.no_grad():
        return float(np.mean([loss(model,tok,row).item() for row in read_rows("validation")]))

def train(commit):
    torch.manual_seed(73141)
    base, tok = load()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                     target_modules=r"model\.layers\.(?:8|9|10|11)\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)")
    model = get_peft_model(base, cfg)
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.00025)
    rows = read_rows("train")
    OUT.mkdir(exist_ok=True)
    history = []
    baseline = validate(model, tok)
    best = math.inf
    print(f"Base validation loss {baseline:.4f}", flush=True)
    for i, row in enumerate(rows, 1):
        # Frozen layers can use the upstream inference routing path. The adapted
        # layers use differentiable expert routing for exact attention gradients.
        model.eval()
        for block in base.model.layers[8:]:
            block.train()
        l = loss(model, tok, row)
        if not torch.isfinite(l):
            raise ValueError(f"Nonfinite loss on {row['id']}")
        (l/2).backward()
        if i % 2 == 0:
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0,
                                          error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if i % 20 == 0:
            print(f"Trained {i}/{len(rows)} examples, loss {l.item():.4f}", flush=True)
        if i % 60 == 0:
            score = validate(model,tok)
            history.append({"examples":i, "mean_validation_loss":score})
            if score < best:
                best = score
                cfg.base_model_name_or_path = BASE_ID
                cfg.revision = REV
                model.save_pretrained(OUT / "adapter")
                (OUT/"adapter"/"README.md").write_text('---\nbase_model: baidu/Unlimited-SVG\nlibrary_name: peft\nlicense: mit\n---\n\n# unlimited-vector\n\nA rank-16 LoRA adapter for image-to-SVG reconstruction of line icons and small charts.\nApply it to Baidu Unlimited-SVG revision `b639846504cd82058351bd2db65da17c4a848b6c`.\nThe accompanying project contains the paired training data, benchmark results, and inference script.\n')
            (OUT/"training.json").write_text(json.dumps(dict(base=BASE_ID,revision=REV,
                base_validation_loss=baseline,validation=history,selected=min(history,key=lambda r:r["mean_validation_loss"]),
                train_examples=len(rows),seed=73141),indent=2))
            commit()
            print(f"Validation after {i}: {score:.4f}", flush=True)

@torch.inference_mode()
def generate(model, tok, images, limit):
    rows = [inputs(tok, image) for image in images]
    args = {k: torch.cat([r[k] for r in rows]) for k in ("input_ids","attention_mask","images_seq_mask","images_spatial_crop")}
    args["images"] = [r["images"][0] for r in rows]
    with contextlib.redirect_stdout(io.StringIO()), torch.autocast("cuda",dtype=torch.bfloat16):
        output = model.generate(**args, max_new_tokens=limit, do_sample=False, use_cache=True,
                                repetition_penalty=1.0, no_repeat_ngram_size=0,
                                pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    return tok.batch_decode(output[:, args["input_ids"].shape[1]:], skip_special_tokens=True)

def score(text, ref):
    found = re.search(r"<svg\b.*?</svg\s*>",text,re.S)
    bad = {"renderable_vector":0,"ssim":0.0,"ink_iou":0.0}
    if not found:
        return bad
    try:
        svg = found.group()
        root = ElementTree.fromstring(svg)
        if any(node.tag.split("}")[-1].lower() in {"image","script","foreignobject"} for node in root.iter()):
            return bad
        if re.search(r"""(?:href\s*=\s*["'](?!#)|@import|url\(\s*[^#])""", svg, re.I):
            return bad
        pred = np.array(render(svg, 256))
    except (ValueError, OSError, TypeError, SyntaxError, RuntimeError, OverflowError):
        return bad
    target = np.array(render(ref, 256))
    ink = pred.min(2) < 225
    true = target.min(2) < 225
    return {"renderable_vector":1, "ssim":float(structural_similarity(target,pred,channel_axis=2,data_range=255)),
            "ink_iou":float((ink & true).sum() / max(1,(ink | true).sum()))}

def evaluate(commit):
    model,tok = load()
    rows = read_rows("test")
    samples = OUT/"evaluation"
    samples.mkdir(exist_ok=True, parents=True)
    results = []
    for name in ("base","unlimited-vector"):
        if name == "unlimited-vector":
            model = PeftModel.from_pretrained(model, OUT/"adapter").merge_and_unload().eval()
        for start in range(0,len(rows),4):
            chunk = rows[start:start+4]
            texts = generate(model,tok,[render(r["svg"],512) for r in chunk],DECODE_LIMIT)
            for row,raw in zip(chunk,texts):
                (samples/f"{name}-{row['id']}.txt").write_text(raw)
                results.append(dict(model=name,id=row["id"],family=row["family"],**score(raw,row["svg"])))
            print(f"{name} scored {start+len(chunk)}/{len(rows)}",flush=True)
            commit()
    summary = {}
    for name in ("base","unlimited-vector"):
        summary[name] = {}
        for family in ("all","icon","chart"):
            subset = [r for r in results if r["model"]==name and family in ("all",r["family"])]
            summary[name][family] = {k:float(np.mean([r[k] for r in subset])) for k in ("renderable_vector","ssim","ink_iou")}
    report = dict(base_revision=REV,greedy_max_new_tokens=DECODE_LIMIT,summary=summary,samples=results)
    (OUT/"benchmark.json").write_text(json.dumps(report,indent=2))
    commit()
    print(json.dumps(summary),flush=True)
