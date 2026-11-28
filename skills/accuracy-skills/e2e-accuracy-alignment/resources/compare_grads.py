import pickle, sys, math

gpu_path, npu_path = sys.argv[1], sys.argv[2]
ga = pickle.load(open(gpu_path, "rb"))
gb = pickle.load(open(npu_path, "rb"))
print(f"gpu grads: {len(ga)} tensors, npu grads: {len(gb)} tensors")
if len(ga) != len(gb):
    print(f"!!! COUNT MISMATCH {len(ga)} vs {len(gb)}")

worst = []
tot_sq = 0.0
diff_sq = 0.0
n_none = 0
n_skip = 0
n_shape_bad = 0
for i in range(min(len(ga), len(gb))):
    a, b = ga[i], gb[i]
    if a is None or b is None:
        n_none += 1
        continue
    if a.shape != b.shape:
        n_shape_bad += 1
        if n_shape_bad <= 10:
            print(f"  [{i}] SHAPE MISMATCH {tuple(a.shape)} vs {tuple(b.shape)}")
        continue
    ad = a.double()
    bd = b.double()
    na = float((ad * ad).sum().item())
    if na < 1e-14:
        n_skip += 1
        continue
    d = float(((ad - bd) * (ad - bd)).sum().item())
    tot_sq += na
    diff_sq += d
    rel = math.sqrt(d / na)
    worst.append((rel, i, tuple(a.shape), math.sqrt(na)))

if tot_sq > 0:
    overall = math.sqrt(diff_sq / tot_sq)
    print(f"\nmatched tensors: {len(worst)}, none: {n_none}, shape_bad: {n_shape_bad}, skipped(near0): {n_skip}")
    print(f"OVERALL raw-grad rel L2 error: {overall*100:.4f}%   (bar 0.2%)")
    if worst:
        mean_rel = sum(w[0] for w in worst) / len(worst)
        print(f"mean per-tensor rel: {mean_rel*100:.4f}%")
        wmax = max(worst, key=lambda w: w[0])
        print(f"max  per-tensor rel: {wmax[0]*100:.4f}%  @ idx{wmax[1]} shape{wmax[2]} norm{wmax[3]:.4g}")
        print(f">0.2%: {sum(1 for w in worst if w[0] > 0.002)} / {len(worst)}")
        print(f">1%:   {sum(1 for w in worst if w[0] > 0.01)} / {len(worst)}")
        print(f">5%:   {sum(1 for w in worst if w[0] > 0.05)} / {len(worst)}")
        worst.sort(key=lambda w: -w[0])
        print("\ntop 15 worst tensors:")
        for rel, i, sh, nm in worst[:15]:
            print(f"  [{i}] {rel*100:8.4f}%  shape={sh}  norm={nm:.4g}")
