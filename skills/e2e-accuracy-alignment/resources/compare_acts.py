import sys, pickle
import torch

def load(p):
    print(f"loading {p} ...", flush=True)
    with open(p, "rb") as f:
        d = pickle.load(f)
    print(f"  loaded {len(d)} keys", flush=True)
    return d

a = load(sys.argv[1])
b = load(sys.argv[2])

names = set(a) | set(b)
common = [n for n in names if n in a and b[n] is not None and b.get(n) is not None]
print(f"GPU tensors: {sum(1 for n in a if a[n] is not None)}  NPU tensors: {sum(1 for n in b if b[n] is not None)}  common: {len(common)}", flush=True)

rows = []
for n in common:
    ta = a[n].reshape(-1)
    tb = b[n].reshape(-1)
    if ta.shape != tb.shape:
        continue
    na = float((ta.float()*ta.float()).sum())
    if na < 1e-20:
        continue
    diff = (ta.float()-tb.float())
    d = float((diff*diff).sum())
    rel = (d/na)**0.5
    rows.append([n, rel, ta.numel(), float(ta.float().mean()), float(tb.float().mean()), na**0.5])
    del diff

rows.sort(key=lambda r: -r[1])
print(f"\n=== top-30 layers by cross-vendor rel L2 error ===", flush=True)
print(f"{'rel%':>8} {'nelem':>10} {'gpu_mean':>11} {'npu_mean':>11} {'norm':>11}  name")
for n, rel, sz, ma, mb, nr in rows[:30]:
    print(f"{rel*100:8.3f} {sz:10d} {ma:11.5f} {mb:11.5f} {nr:11.4e}  {n}")

def band(lo,hi): return [r for r in rows if lo<=r[1]<hi]
print(f"\n=== error histogram ===")
print(f"  <0.1%:  {len(band(0,0.001))}")
print(f"  0.1-0.5%: {len(band(0.001,0.005))}")
print(f"  0.5-1%:   {len(band(0.005,0.01))}")
print(f"  1-2%:     {len(band(0.01,0.02))}")
print(f"  2-5%:     {len(band(0.02,0.05))}")
print(f"  >5%:      {len(band(0.05,2))}")

# sort by name (topological-ish) and print error along the marking path
def focus(kw):
    rs=[r for r in rows if kw in r[0]]
    if not rs: return
    print(f"\n=== focus '{kw}' ===")
    for n,rel,sz,ma,mb,nr in rs[:15]:
        print(f"{rel*100:8.3f} {sz:10d} {nr:11.4e}  {n}")
for k in ["img_backbone","img_neck","depth_net","img_view_transformer","pts_backbone","pts_neck","sd_bev_fusion","img_bev_encoder","occ_bev","occformer","sd_feature_extractor","bev_road_geometry_head","marking_hm","marking_reg","marking_wh","marking_ang","marking_vis"]:
    focus(k)
print("DONE")
