"""Unlimited-SVG decoder plus a supervised, image-conditioned chart head."""
import io
import re
from pathlib import Path

import cairosvg
import numpy as np
import torch
from PIL import Image, ImageOps
from defusedxml.ElementTree import fromstring
from torch import nn
from .modeling_unlimitedsvg import UnlimitedSVGConfig, UnlimitedSVGForCausalLM

# Transformers 4.46 copies direct imports when resolving a local custom model.
from .configuration_deepseek_v2 import DeepseekV2Config
from .modeling_deepseekv2 import DeepseekV2Model
from .deepencoder import MlpProjector
from .conversation import get_conv_template

class UnlimitedVectorConfig(UnlimitedSVGConfig):
    model_type = "unlimited_vector"

def white_rgb(image):
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    out = Image.new("RGB",rgba.size,"white")
    out.paste(rgba,mask=rgba.getchannel("A"))
    return out

def pixels(svg, size=256):
    png = cairosvg.svg2png(bytestring=svg.encode(),output_width=size,output_height=size,background_color="white")
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))

def compare_raster(reference, svg):
    found = re.search(r"<svg\b.*?</svg\s*>",svg,re.S)
    if not found:
        return -1.0
    try:
        root = fromstring(found.group())
        if any(n.tag.split("}")[-1].lower() in {"image","script","foreignobject"} for n in root.iter()):
            return -1.0
        if re.search(r"""(?:href\s*=\s*["'](?!#)|@import|url\(\s*[^#])""",found.group(),re.I):
            return -1.0
        pred = pixels(found.group(), reference.shape[0])
    except Exception:
        return -1.0
    a,b = reference.min(2)<225, pred.min(2)<225
    iou = np.count_nonzero(a & b)/max(1,np.count_nonzero(a | b))
    rgb_error = np.abs(reference.astype(np.float32)-pred).mean()/255
    return float(iou - rgb_error)

def x_positions(n):
    return [16+int(i*96/(n-1)) for i in range(n)]

def edge_features(image,n,bar):
    p = np.array(image.resize((512,512), Image.Resampling.BICUBIC))
    mask = p.min(2)<175
    features=[]
    for x in x_positions(n):
        low,high=[],[]
        for dx in [-12,-8,-4,-1,0,3,7,11]:
            ink = np.flatnonzero(mask[32:430,4*x+dx])
            low.append((ink[0]+32)/4 if len(ink) else 64.)
            high.append((ink[-1]+33)/4 if len(ink) else 64.)
        center = np.median(low[2:6]) if bar else (np.median(low[2:6])+np.median(high[2:6]))/2
        features.append([center, *np.clip(np.array(low)-center,-32,32), *np.clip(np.array(high)-center,-32,32)])
    return np.asarray(features, dtype=np.float32)

def paint(image):
    a=np.asarray(image.resize((256,256), Image.Resampling.BICUBIC))[20:218,25:240]
    fg=a[a.min(2)<180]
    if not len(fg):
        return "#111827"
    rgb,counts=np.unique(fg.reshape(-1,3),axis=0,return_counts=True)
    return "#"+"".join(f"{c:02x}" for c in rgb[counts.argmax()])

def draw_chart(ys,bar,color):
    xs=x_positions(len(ys))
    if bar:
        marks=[f'<rect x="{x-5}" y="{y}" width="10" height="{112-y}" fill="{color}"/>' for x,y in zip(xs,ys)]
    else:
        points=" ".join(f"{x},{y}" for x,y in zip(xs,ys))
        marks=[f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="4"/>']
        marks.extend(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>' for x,y in zip(xs,ys))
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128"><path d="M8 8V112H120" fill="none" stroke="#111827" stroke-width="2"/>'+"".join(marks)+"</svg>"

class ChartHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layout=nn.Sequential(nn.Conv2d(1280,32,1),nn.GELU(),nn.Flatten(),nn.Linear(32*8*8,9))
        self.offset=nn.ModuleList(nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,1)) for _ in range(2))

    def heights(self, f, bar):
        return f[:,0]+self.offset[int(bar)](f[:,1:]).squeeze(-1)

class UnlimitedVectorForCausalLM(UnlimitedSVGForCausalLM):
    config_class=UnlimitedVectorConfig

    def __init__(self,config):
        super().__init__(config)
        self.chart_head=ChartHead()

    @torch.no_grad()
    def chart_features(self,images):
        enc=self.model
        p=np.stack([np.asarray(i.resize((512,512),Image.Resampling.BICUBIC)) for i in images])
        px=torch.from_numpy(p).permute(0,3,1,2).float().div_(127.5).sub_(1).to(enc.image_newline)
        s=enc.sam_model(px)
        v=enc.vision_model(px,s)
        z=enc.projector(torch.cat((v[:,1:],s.flatten(2).transpose(1,2)),dim=-1))
        return z.transpose(1,2).reshape(len(images),1280,8,8)

    @torch.no_grad()
    def select_svg(self,image,original):
        image=white_rgb(image)
        if image.width != image.height:
            return original
        head=self.chart_head
        features=self.chart_features([image]).to(next(head.parameters()))
        classes=head.layout(features)[0].argsort(descending=True)[:3].tolist()
        reference=np.array(image.resize((256,256),Image.Resampling.LANCZOS))
        best, choice = compare_raster(reference,original),original
        color=paint(image)
        for label in classes:
            if label==8:
                continue
            bar,n=divmod(label,4)
            f=torch.from_numpy(edge_features(image,n+3,bar)).to(next(head.parameters()))
            ys=head.heights(f,bar).float().round().int().clamp(8,108).tolist()
            candidate=draw_chart(ys,bar,color)
            score=compare_raster(reference,candidate)
            if score>best+0.002:
                best,choice=score,candidate
        return choice

    def infer(self, tokenizer, *args, **kwargs):
        raw=super().infer(tokenizer,*args,**kwargs)
        path=kwargs.get("image_file",args[1] if len(args)>1 else "")
        if isinstance(raw,str) and path:
            with Image.open(Path(path)) as image:
                return self.select_svg(image,raw)
        return raw
