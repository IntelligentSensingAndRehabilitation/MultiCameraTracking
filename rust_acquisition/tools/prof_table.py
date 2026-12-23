"""Read-only: table for prof-20261210.jsonl runs (prof.sh)."""
import json, glob, os, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
from ramp_table import sidecar, sidecar_metrics, cfg_s, load
import numpy as np
ROOT = '/data/rust_acq_tests'
NCPU = os.cpu_count()

def cpu_series(path):
    t, busy, tot = [], [], []
    for line in open(path):
        p = line.split()
        if len(p) < 9: continue
        v = list(map(int, p[2:12]))
        idle = v[3] + v[4]
        t.append(float(p[0])); busy.append(sum(v) - idle); tot.append(sum(v))
    t, busy, tot = map(np.array, (t, busy, tot))
    return t[1:], np.diff(busy) / np.maximum(np.diff(tot), 1) * NCPU

def sustained(x, w):
    """mean of the busiest contiguous w samples (the recording phase)."""
    if len(x) < w: return float(np.mean(x)) if len(x) else None
    c = np.convolve(x, np.ones(w) / w, 'valid'); return float(c.max())

rows = [json.loads(l) for l in open(f'{ROOT}/prof-20261210.jsonl')]
seen = {}
for r in rows: seen[r['tag']] = r          # last run of a tag wins
print('| run | cams | encoder | codec | status | lanes | frames | gaps | skip events | missed pkts | NIC drops | cfg (s) | CPU cores (of %d) | NVENC util %% (max GPU) | video MB / cam / min | rig GB / hour |' % NCPU)
print('|' + '---|' * 16)
for tag, r in seen.items():
    d = f"{ROOT}/{r['run']}"; arm = r['arm']
    rep = load(f'{d}/REPORT.json') or {}
    p, sc = sidecar(d)
    ncam = int(r['step'][1:])
    frames = gaps = skips = None; dur = None
    if sc:
        ts = np.array(sc['timestamps'], float); frames = len(ts)
        dur = (np.nanmax(ts[-1]) - np.nanmin(ts[0])) / 1e9
        gaps = sidecar_metrics(sc)['frame_id_gaps']; skips = len(sc.get('frame_skip_events') or [])
    tl = rep.get('tl_stream_delta') or {}
    missed = sum(v.get('StreamMissedPacketCount', 0) for v in tl.values()) if tl else None
    lanes = collections.Counter(l.get('assigned_encoder', '?').split(':')[0] for l in rep.get('lanes', []))
    vids = glob.glob(f'{d}/*/*.mkv') + glob.glob(f'{d}/*/*.mp4')
    mb = sum(os.path.getsize(v) for v in vids) / 1e6
    per = mb / ncam / (dur / 60) if dur and vids else None
    t, cores = cpu_series(f"{ROOT}/{r['run']}.prof.cpu")
    cpu = sustained(cores, 25)
    g = collections.defaultdict(list)
    for line in open(f"{ROOT}/{r['run']}.prof.gpu"):
        try: i, e, u = [int(x) for x in line.split(',')]
        except ValueError: continue
        g[i].append(e)
    nv = max((sustained(np.array(v, float), 25) or 0) for v in g.values()) if g else None
    log = f"{d}/{'rust' if arm == 'rs' else 'python'}_write_log.jsonl"
    cfg = cfg_s(log)
    enc = 'Python (FlirRecorder)' if arm == 'py' else ('NVENC' if 'production' in r['args'] else 'CPU')
    codec = 'mp4v' if arm == 'py' else ('h265' if 'h265' in r['args'] else 'h264')
    f = lambda v, n=1: '-' if v is None else (f'{v:.{n}f}' if isinstance(v, float) else str(v))
    print(f"| {tag} | {ncam} | {enc} | {codec} | {rep.get('status', 'rc=%s' % r['rc'])} | {dict(lanes) or '-'} | {f(frames)} | {f(gaps)} | {f(skips)} | {f(missed)} | {r['rx_dropped']} | {f(cfg)} | {f(cpu)} | {f(nv, 0)} | {f(per)} | {f(per * ncam * 60 / 1000 if per else None, 1)} |")
