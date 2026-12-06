"""Fit the image-conditioned chart readout, export and evaluate the release."""
import hashlib
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from build_data import chart
from engine import BASE, DECODE_LIMIT, generate, load, read_rows, render, score

HERE=Path(__file__).parent
RELEASE=Path("/store/release/unlimited-vector")

def model_with_head(device="cuda"):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"unlimited_vector"
        path.mkdir()
        for src in BASE.iterdir():
            if src.is_file() and src.name!="config.json":
                (path/src.name).symlink_to(src)
        cfg=json.loads((BASE/"config.json").read_text())
        cfg.update(model_type="unlimited_vector",architectures=["UnlimitedVectorForCausalLM"],
                   auto_map={"AutoConfig":"modeling_unlimited_vector.UnlimitedVectorConfig",
                             "AutoModel":"modeling_unlimited_vector.UnlimitedVectorForCausalLM",
                             "AutoModelForCausalLM":"modeling_unlimited_vector.UnlimitedVectorForCausalLM"})
        (path/"config.json").write_text(json.dumps(cfg))
        shutil.copyfile(HERE/"modeling_unlimited_vector.py",path/"modeling_unlimited_vector.py")
        model,tok=load(path,device)
        tok.name_or_path="unlimited-vector"
        return model,tok

def labels(svg):
    tree=ET.fromstring(svg)
    rects=tree.findall("{*}rect")
    marks=rects or tree.findall("{*}circle")
    bar=bool(rects)
    return int(bar)*4+len(marks)-3,[int(mark.get("y" if bar else "cy")) for mark in marks]

def dataset(model,rows):
    mod=sys.modules[type(model).__module__]
    features,targets=[],[]
    coords=[[],[]]
    ys=[[],[]]
    for i in range(0,len(rows),4):
        part=rows[i:i+4]
        images=[render(r["svg"],512) for r in part]
        features.append(model.chart_features(images).float())
        for row,img in zip(part,images):
            if row["family"]=="icon":
                targets.append(8)
            else:
                label,h=labels(row["svg"])
                targets.append(label)
                bar=label//4
                coords[bar].extend(mod.edge_features(img,len(h),bar))
                ys[bar].extend(h)
    return (torch.cat(features),torch.tensor(targets,device="cuda"),
            [torch.tensor(np.asarray(a),device="cuda",dtype=torch.float32) for a in coords],
            [torch.tensor(a,device="cuda",dtype=torch.float32) for a in ys])

def fit(commit):
    torch.manual_seed(46013)
    model,_=model_with_head()
    model.requires_grad_(False)
    head=type(model.chart_head)().float().cuda()
    model.chart_head=head
    rows=read_rows("train")+[
        {"family":"chart","svg":chart(i)} for i in range(30000,30512)]
    random.Random(46013).shuffle(rows)
    X,y,xy,heights=dataset(model,rows)
    VX,vy,vxy,vheights=dataset(model,read_rows("validation"))
    print(f"Encoded {len(rows)} training images with the pinned Baidu encoder.",flush=True)
    opt=torch.optim.AdamW(head.parameters(),lr=0.001)
    for step in range(480):
        idx=torch.randint(len(y),(64,),device="cuda")
        loss=torch.nn.functional.cross_entropy(head.layout(X[idx]),y[idx])
        for kind in (0,1):
            sel=torch.randint(len(heights[kind]),(96,),device="cuda")
            pred=head.heights(xy[kind][sel],kind)
            loss=loss+torch.nn.functional.smooth_l1_loss(pred,heights[kind][sel])
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        layout_acc=(head.layout(VX).argmax(1)==vy).float().mean().item()
        height_mae=[(head.heights(vxy[k],k)-vheights[k]).abs().mean().item() for k in (0,1)]
    RELEASE.mkdir(parents=True,exist_ok=True)
    save_file({k:v.detach().cpu().contiguous() for k,v in head.state_dict().items()},str(RELEASE/"chart-head.safetensors"))
    report=dict(train_images=len(rows),chart_images=632,icon_images=120,optimizer_steps=480,
                seed=46013,validation_layout_accuracy=layout_acc,validation_y_mae_128px=height_mae,
                base_revision="b639846504cd82058351bd2db65da17c4a848b6c",trainable_parameters=sum(p.numel() for p in head.parameters()))
    (RELEASE/"training.json").write_text(json.dumps(report,indent=2))
    commit()
    print(report,flush=True)

def restore(device):
    model,tok=model_with_head(device)
    model.chart_head.load_state_dict(load_file(str(RELEASE/"chart-head.safetensors")))
    return model.eval(),tok

def export(commit):
    model,tok=restore("cpu")
    dest=RELEASE/"checkpoint"
    dest.mkdir(exist_ok=True)
    model.save_pretrained(dest,safe_serialization=True,max_shard_size="1GB")
    tok.save_pretrained(dest)
    for src in [*BASE.glob("*.py"),BASE/"LICENSE",BASE/"processor_config.json",HERE/"modeling_unlimited_vector.py"]:
        shutil.copyfile(src,dest/src.name)
    reference=model.chart_head.layout[-1].weight.detach().clone()
    del model
    restored,_=load(dest,"cpu")
    assert type(restored).__name__=="UnlimitedVectorForCausalLM"
    assert torch.equal(restored.chart_head.layout[-1].weight,reference)
    manifest={}
    for p in sorted(dest.iterdir()):
        if p.is_file():
            with p.open("rb") as f:
                manifest[p.name]=hashlib.file_digest(f,"sha256").hexdigest()
    (RELEASE/"checkpoint-sha256.json").write_text(json.dumps(manifest,indent=2))
    commit()
    print(f"Reloaded release and verified {len(manifest)} files.",flush=True)

def evaluate(commit):
    model,tok=restore("cuda")
    cases=[json.loads(s) for s in (HERE/"confirmation.jsonl").read_text().splitlines()]
    samples=RELEASE/"evaluation"
    samples.mkdir(exist_ok=True)
    result=[]
    for start in range(0,len(cases),4):
        chunk=cases[start:start+4]
        images=[render(r["svg"],512) for r in chunk]
        raw=generate(model,tok,images,DECODE_LIMIT)
        for row,img,base in zip(chunk,images,raw):
            chosen=model.select_svg(img,base)
            for name,text in [("base",base),("unlimited-vector",chosen)]:
                (samples/f"{name}-{row['id']}.txt").write_text(text)
                result.append(dict(id=row["id"],family=row["family"],model=name,
                                   used_chart_head=name=="unlimited-vector" and chosen!=base,**score(text,row["svg"])))
        print(f"Scored {start+len(chunk)}/{len(cases)} fresh confirmation inputs.",flush=True)
        commit()
    summary={}
    for name in ("base","unlimited-vector"):
        summary[name]={}
        for family in ("all","icon","chart"):
            subset=[r for r in result if r["model"]==name and family in ("all",r["family"])]
            summary[name][family]={k:float(np.mean([r[k] for r in subset])) for k in ("ssim","ink_iou","renderable_vector")}
    (RELEASE/"benchmark.json").write_text(json.dumps(dict(summary=summary,samples=result,
            greedy_max_new_tokens=DECODE_LIMIT,base_revision="b639846504cd82058351bd2db65da17c4a848b6c"),indent=2))
    commit()
    print(summary,flush=True)
