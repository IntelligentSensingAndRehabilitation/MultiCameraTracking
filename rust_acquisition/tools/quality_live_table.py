"""Summarise quality_live.py output: each encoder family at Python's SSIM (and at Python's PSNR)."""
import json, sys, collections, math
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
fps = float(sys.argv[2]) if len(sys.argv) > 2 else 29.08
cams = sorted({r['serial'] for r in rows})
agg = collections.defaultdict(list)
for r in rows: agg[(r['family'], r['q'])].append(r)
def mean(rs, k): return float(np.mean([x[k] for x in rs]))
def stats(rs):
    return (mean(rs, 'bpf'), float(np.mean([x['ssim_psnr'][0] for x in rs])), float(np.mean([x['ssim_psnr'][1] for x in rs])), len(rs))
py = stats(agg[('python', None)])
print(f'{len(cams)} cameras, {rows and len(agg)} settings; Python mp4v: {py[0]/1e3:.1f} kB/frame, SSIM {py[1]:.4f}, PSNR {py[2]:.2f} dB\n')
fams = [f for f in dict.fromkeys(r['family'] for r in rows) if f != 'python']
mbmin = lambda bpf: bpf * fps * 60 / 1e6
print('| encoder | setting at Python SSIM | MB / camera / min | size vs Python | PSNR there (dB) | setting at Python PSNR | MB / camera / min at Python PSNR |')
print('|---|---|---|---|---|---|---|')
for f in fams:
    pts = sorted((q, *stats(agg[(f, q)])) for (ff, q) in agg if ff == f)
    if any(p[4] != len(cams) for p in pts): print(f'| {f} | incomplete |'); continue
    q = np.array([p[0] for p in pts], float); b = np.array([p[1] for p in pts]); s = np.array([p[2] for p in pts]); ps = np.array([p[3] for p in pts])
    def at(metric, target):
        # quality falls as q rises: interpolate q, log(size) and the other metric over the metric
        order = np.argsort(metric)
        m = metric[order]
        if not (m[0] <= target <= m[-1]): return None
        qq = float(np.interp(target, m, q[order])); bb = float(np.exp(np.interp(target, m, np.log(b[order]))))
        return qq, bb
    a = at(s, py[1]); c = at(ps, py[2])
    psnr_at = float(np.interp(a[0], q, ps)) if a else None
    fmt = lambda v, n: '-' if v is None else f'{v:.{n}f}'
    print(f"| {f} | {'out of range' if not a else f'q {a[0]:.1f}'} | {fmt(a and mbmin(a[1]),1)} | {fmt(a and a[1]/py[0],2)} | {fmt(psnr_at,2)} | {'out of range' if not c else f'q {c[0]:.1f}'} | {fmt(c and mbmin(c[1]),1)} |")
print(f'\nPython mp4v: {mbmin(py[0]):.1f} MB / camera / min')
