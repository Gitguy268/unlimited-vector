from pathlib import Path
import modal

BASE = "baidu/Unlimited-SVG"
REV = "b639846504cd82058351bd2db65da17c4a848b6c"
app = modal.App("unlimited-vector")
volume = modal.Volume.from_name("unlimited-vector-models", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libcairo2")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "transformers==4.46.3",
                 "tokenizers==0.20.3", "safetensors==0.5.3", "pillow==11.3.0",
                 "einops==0.8.1", "addict==2.4.0", "easydict==1.13",
                 "accelerate==1.6.0", "huggingface_hub==0.36.0",
                 "peft==0.14.0", "cairosvg==2.8.2", "numpy==1.26.4",
                 "scikit-image==0.25.2")
    .env({"HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false"})
)

@app.function(image=image, volumes={"/store": volume}, timeout=1800)
def prepare():
    from huggingface_hub import snapshot_download
    snapshot_download(BASE, revision=REV, local_dir="/store/base", ignore_patterns=["assets/*", ".git*"])
    volume.commit()
    print("Pinned base checkpoint ready.", flush=True)

here = Path(__file__).resolve().parent
worker = image.add_local_file(here/"engine.py", "/root/engine.py").add_local_file(here/"pairs.jsonl", "/root/pairs.jsonl")

@app.function(image=worker, gpu=["A100-80GB", "H100", "L40S"], memory=32768, volumes={"/store":volume}, timeout=3600, retries=0)
def train():
    from engine import train as fit
    fit(volume.commit)

@app.function(image=worker, gpu=["A100-80GB", "H100", "L40S"], memory=32768, volumes={"/store":volume}, timeout=3600, retries=0)
def evaluate():
    from engine import evaluate as compare
    compare(volume.commit)

@app.function(image=worker, memory=40960, cpu=4, volumes={"/store":volume}, timeout=1800)
def export():
    import hashlib
    import json
    import shutil
    from engine import load, OUT
    from peft import PeftModel
    base_dir = Path("/store/base")
    dest = OUT/"checkpoint"
    dest.mkdir(exist_ok=True)
    base,tok = load(base_dir, device="cpu")
    merged = PeftModel.from_pretrained(base,OUT/"adapter").merge_and_unload(safe_merge=True).eval()
    merged.save_pretrained(dest,safe_serialization=True,max_shard_size="1GB")
    tok.save_pretrained(dest)
    for src in [*base_dir.glob("*.py"), base_dir/"LICENSE", base_dir/"processor_config.json"]:
        shutil.copyfile(src, dest/src.name)
    import gc
    import torch
    expected = merged.model.layers[-1].self_attn.q_proj.weight.detach().clone()
    del merged, base
    gc.collect()
    restored, restored_tok = load(dest, device="cpu")
    if not torch.equal(expected, restored.model.layers[-1].self_attn.q_proj.weight):
        raise RuntimeError("Merged weights did not survive checkpoint export")
    if restored_tok.encode(" SVG:") != tok.encode(" SVG:"):
        raise RuntimeError("Tokenizer did not survive checkpoint export")
    manifest = {}
    for p in sorted(dest.iterdir()):
        if p.is_file():
            with p.open("rb") as f:
                manifest[p.name] = hashlib.file_digest(f,"sha256").hexdigest()
    (OUT/"checkpoint-sha256.json").write_text(json.dumps(manifest,indent=2))
    volume.commit()
    print(f"Exported {len(manifest)} verified files.", flush=True)

refit_image = worker
for source in ["refit.py", "modeling_unlimited_vector.py", "confirmation.jsonl", "build_data.py"]:
    refit_image = refit_image.add_local_file(here/source, "/root/"+source)

@app.function(image=refit_image,gpu=["A100-80GB","H100","L40S"],memory=32768,volumes={"/store":volume},timeout=1800,retries=0)
def train_head():
    from refit import fit
    fit(volume.commit)

@app.function(image=refit_image,gpu=["A100-80GB","H100","L40S"],memory=32768,volumes={"/store":volume},timeout=1800,retries=0)
def confirm():
    from refit import evaluate
    evaluate(volume.commit)

@app.function(image=refit_image,memory=40960,cpu=4,volumes={"/store":volume},timeout=1800,retries=0)
def export_release():
    from refit import export
    export(volume.commit)

smoke_image=refit_image.add_local_file(here/"predict.py","/root/predict.py")

@app.function(image=smoke_image,gpu=["A100-80GB","H100","L40S"],memory=24576,volumes={"/store":volume},timeout=300,retries=0)
def verify():
    import tempfile
    import subprocess
    import sys
    from build_data import chart
    from engine import render, score
    reference=chart(82436)
    checkpoint="/store/release/unlimited-vector/checkpoint"
    with tempfile.TemporaryDirectory() as tmp:
        img=Path(tmp)/"input.png"
        svg=Path(tmp)/"prediction.svg"
        render(reference,512).save(img)
        subprocess.run([sys.executable,"/root/predict.py",str(img),str(svg),"--model",checkpoint,
                        "--max-new-tokens","1536"],check=True)
        measured=score(svg.read_text(),reference)
        if measured["renderable_vector"] != 1 or measured["ink_iou"] < 0.9:
            raise RuntimeError(f"Exported-model check failed: {measured}")
        print("Exported predict.py result",measured,flush=True)

@app.function(image=refit_image,gpu=["A100-80GB","H100","L40S"],memory=24576,volumes={"/store":volume},timeout=1800,retries=0)
def convert(image_bytes: bytes, max_new_tokens: int):
    import io
    import re
    from PIL import Image
    from defusedxml.ElementTree import fromstring
    from engine import load, generate

    model, tokenizer = load(Path("/store/release/unlimited-vector/checkpoint"))
    with Image.open(io.BytesIO(image_bytes)) as img:
        original, = generate(model, tokenizer, [img], max_new_tokens)
        selected = model.select_svg(img, original)
    match = re.search(r"<svg\b.*?</svg\s*>", selected, re.S)
    if match is None:
        raise ValueError("The decoder did not complete an SVG within the token limit.")
    fromstring(match.group())
    return match.group()

@app.local_entrypoint()
def vectorize(input_file: str, output_file: str, max_new_tokens: int = 8192):
    target = Path(output_file)
    result = convert.remote(Path(input_file).read_bytes(), max_new_tokens)
    target.write_text(result, encoding="utf-8")
    print(f"Wrote {target}")

@app.function(image=refit_image.add_local_file(here/"published_check.py","/root/published_check.py"),
              gpu=["A100-80GB","H100","L40S"],memory=24576,volumes={"/store":volume},timeout=900,retries=0)
def check_published(fixtures: dict):
    from published_check import run
    return run(fixtures)

@app.local_entrypoint()
def published(fixtures_dir: str, report_path: str):
    import json
    fixtures = {p.name:p.read_text() for p in sorted(Path(fixtures_dir).glob("*.svg"))}
    if len(fixtures) != 4:
        raise ValueError("Expected the four Observable Plot fixtures.")
    report = check_published.remote(fixtures)
    Path(report_path).write_text(json.dumps(report,indent=2))
    print(report["summary"])
