"""Rebuild the paired corpus from the lucide-static 0.468.0 npm tarball."""
import hashlib
import json
import random
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).parent
ET.register_namespace("", "http://www.w3.org/2000/svg")
COLORS = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#111827"]
def chart(index):
    rng = random.Random(39071 + index)
    n = rng.randrange(3, 7)
    values = [rng.randrange(16, 94, 2) for _ in range(n)]
    x = [16 + int(i*96/(n-1)) for i in range(n)]
    color = rng.choice(COLORS)
    if index % 2:
        marks = [f'<rect x="{p-5}" y="{112-h}" width="10" height="{h}" fill="{color}"/>' for p,h in zip(x, values)]
    else:
        points = " ".join(f"{p},{112-h}" for p,h in zip(x, values))
        marks = [f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="4"/>']
        marks.extend(f'<circle cx="{p}" cy="{112-h}" r="4" fill="{color}"/>' for p,h in zip(x, values))
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128"><path d="M8 8V112H120" fill="none" stroke="#111827" stroke-width="2"/>' + "".join(marks) + "</svg>"

def build(source):
    icons = []
    with tarfile.open(source) as pkg:
        (OUT / "LICENSE-lucide").write_bytes(pkg.extractfile("package/LICENSE").read())
        seen = set()
        for name in sorted(pkg.getnames()):
            if not (name.startswith("package/icons/") and name.endswith(".svg")):
                continue
            root = ET.fromstring(pkg.extractfile(name).read())
            for key in ["class", "width", "height"]:
                root.attrib.pop(key, None)
            root.set("stroke", "#111827")
            ET.indent(root, space="")
            svg = ET.tostring(root, encoding="unicode").replace("\n","").replace(" />","/>")
            if svg in seen or len(svg) > 680:
                continue
            seen.add(svg)
            icons.append({"id": "icon-"+Path(name).stem, "family": "icon", "svg": svg})
    random.Random(73141).shuffle(icons)
    rows = []
    offset = 0
    for split, ni, nc, start in [("train",120,120,0),("validation",4,4,10000),("test",8,8,20000)]:
        part = icons[offset:offset+ni] + [{"id":f"chart-{i}", "family":"chart", "svg":chart(i)} for i in range(start,start+nc)]
        offset += ni
        random.Random(9271).shuffle(part)
        rows.extend(dict(r, split=split) for r in part)
    confirmation = [dict(r, split="confirmation") for r in icons[offset:offset+16]]
    for i in range(60000,60016):
        svg = chart(i)
        if i % 4 < 2:
            for a,b in zip(COLORS[:5],["#168a83","#9d325d","#51711e","#535cbb","#c0761d"]):
                svg = svg.replace(a,b)
        confirmation.append(dict(id=f"chart-{i}", family="chart", svg=svg, split="confirmation"))
    assert len({r["svg"] for r in rows+confirmation}) == len(rows+confirmation)
    (OUT/"confirmation.jsonl").write_text("\n".join(json.dumps(r) for r in confirmation)+"\n")
    assert len({r["svg"] for r in rows}) == len(rows)
    data = "\n".join(json.dumps(r) for r in rows) + "\n"
    (OUT / "pairs.jsonl").write_text(data)
    print(len(rows), hashlib.sha256(data.encode()).hexdigest())

if __name__ == "__main__":
    build(sys.argv[1])
