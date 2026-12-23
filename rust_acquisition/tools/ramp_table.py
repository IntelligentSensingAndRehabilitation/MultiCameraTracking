#!/usr/bin/env python3
"""Read-only summary of H4 throughput-ramp campaigns: one row per camera-count step, Python vs Rust.

usage: python3 ramp_table.py RUN [RUN ...]      (RUN = campaign run id under /data/rust_acq_tests)

Sources (nothing is written, no camera / network access):
  * campaign  /data/rust_acq_tests/RUN/REPORT.json  stages.<h4*>.steps[]: per-arm metrics computed
    by harness/run_diff.py (frame_id_gaps, spread_ms.p99, host_delta) -- reused as-is.
    If the campaign REPORT.json is missing (unfinished campaign), arm dirs RUN-h4*-cNN-{py,rs} are
    globbed and gaps / spread p99 are computed from the sidecar like hw-20261210-reset/tools/h4_step.py.
  * arm REPORT.json (Rust): tl_stream_delta, recorder_overflow_drops, grab_start_delay_ns, nvenc_sessions,
    lane_count, lanes[].assigned_encoder, plus any other encoder-ish key found.
  * write log (python_write_log.jsonl / rust_write_log.jsonl): cfg = first Init -> first BeginAcquisition
    (same rule as h4_step.py).
  * sidecar: dt = first real_times row - file-name time (h4_step.py rule; real_times UTC, names CST).
  * .mkv outputs: one ffprobe per file (codec_name + MCT_ENCODER tag, via tools/equiv mct_tags).
"""
import collections
import datetime
import glob
import json
import os
import re
import subprocess
import sys

ROOT = '/data/rust_acq_tests'
TOOLS = '/workspaces/MultiCameraTracking/rust_acquisition/tools'
sys.path.insert(0, TOOLS)
try:
    from equiv.video_equiv import FFPROBE, mct_tags  # reuse the equiv tag helper
except Exception:  # noqa: BLE001
    FFPROBE = 'ffprobe'

    def mct_tags(probe):
        tags = dict(probe.get('format', {}).get('tags') or {})
        tags.update(probe.get('stream', {}).get('tags') or {})
        return {k.upper(): v for k, v in tags.items() if k.upper().startswith('MCT_')}

KNOWN_RS_KEYS = {'nvenc_sessions', 'lane_count', 'lanes', 'recorder_overflow_drops', 'encoder',
                 'encoder_topology', 'codec', 'task_affinity'}
ENC_KEY = re.compile(r'encod|nvenc|lane|backlog|queue|cpu|spill|rusage', re.I)


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def sidecar(arm_dir):
    for p in sorted(glob.glob(os.path.join(arm_dir, '*', '*.json'))):
        if 'raw_tap' in p:
            continue
        d = load(p)
        if isinstance(d, dict) and 'real_times' in d:
            return p, d
    return None, None


def dt_s(path, sc):
    """h4_step.py: first real_times row (UTC) - file-name time (local CST, UTC-6), 1 s resolution."""
    m = re.search(r'(\d{8}_\d{6})', os.path.basename(path))
    if not m or not sc.get('real_times'):
        return None
    fname_t = datetime.datetime.strptime(m.group(1), '%Y%m%d_%H%M%S')
    rt0 = datetime.datetime.strptime(str(sc['real_times'][0])[:19], '%Y-%m-%d %H:%M:%S')
    delta = (rt0 - fname_t).total_seconds() - 6 * 3600
    if abs(delta) > 3 * 3600:
        delta = (rt0 - fname_t).total_seconds()
    return int(delta)


def sidecar_metrics(sc):
    """Fallback when the campaign REPORT.json has no metrics (h4_step.py rule)."""
    import numpy as np
    fid = np.array(sc['frame_id'], float)
    ts = np.array(sc['timestamps'], float)
    return {'frame_id_gaps': int((np.diff(fid, axis=0) != 1).sum()),
            'spread_ms': {'p99': float(np.percentile((ts.max(1) - ts.min(1)) / 1e6, 99))}}


def cfg_s(log):
    """First Init -> first BeginAcquisition in the write log, seconds (h4_step.py rule)."""
    ti = tb = None
    try:
        with open(log) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if 't_ns' not in r:
                    continue
                op = r.get('op')
                if ti is None and op in ('init', 'Init'):
                    ti = r['t_ns']
                elif tb is None and op in ('begin_acquisition', 'BeginAcquisition'):
                    tb = r['t_ns']
                if ti is not None and tb is not None:
                    break
    except OSError:
        return None
    return (tb - ti) / 1e9 if ti is not None and tb is not None else None


def probe_mkvs(arm_dir):
    codecs, encs = collections.Counter(), collections.Counter()
    for p in sorted(glob.glob(os.path.join(arm_dir, '*', '*.mkv'))):
        cmd = ['nice', FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
               'format_tags:stream=codec_name:stream_tags', '-of', 'json', p]
        try:
            out = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            codecs['?'] += 1
            continue
        st = (out.get('streams') or [{}])[0]
        codecs[st.get('codec_name', '?')] += 1
        encs[mct_tags({'format': out.get('format', {}), 'stream': st}).get('MCT_ENCODER', '?')] += 1
    return codecs, encs


def fmt(v, nd=1):
    if v is None:
        return '-'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def pair(a, b, nd=1):
    return f'{fmt(a, nd)} / {fmt(b, nd)}'


def short(v):
    if isinstance(v, dict) and 'p99' in v:
        return f"p99 {v['p99']:.4g} max {v.get('max', 0):.4g}"
    return json.dumps(v)[:80]


def counter(c):
    return ', '.join(f'{k} x{v}' for k, v in sorted(c.items())) or '-'


def steps_of(run):
    """Yield (stage, label, py_dir, rs_dir, py_metrics, rs_metrics, py_host, rs_host)."""
    rep = load(os.path.join(ROOT, run, 'REPORT.json'))
    found = False
    if rep:
        for stage, body in (rep.get('stages') or {}).items():
            for s in (body or {}).get('steps') or []:
                py, rs = s.get('python') or {}, s.get('rust') or {}
                if not (py.get('run_id') or rs.get('run_id')):
                    continue
                found = True
                yield (stage, s.get('label'),
                       os.path.join(ROOT, py['run_id']) if py.get('run_id') else None,
                       os.path.join(ROOT, rs['run_id']) if rs.get('run_id') else None,
                       py.get('metrics'), rs.get('metrics'), py.get('host_delta'), rs.get('host_delta'))
    if found:
        return
    groups = collections.defaultdict(dict)
    for d in glob.glob(os.path.join(ROOT, f'{run}-h4*-c[0-9][0-9]-*')):
        m = re.search(r'-(h4\w*)-(c\d\d)-(py|rs)$', d)
        if m:
            groups[(m.group(1), m.group(2))][m.group(3)] = d
    for (stage, label), arms in sorted(groups.items()):
        yield (stage, label, arms.get('py'), arms.get('rs'), None, None,
               (load(os.path.join(arms['py'], 'wp70_host.json')) or {}).get('host_delta') if 'py' in arms else None,
               (load(os.path.join(arms['rs'], 'wp70_host.json')) or {}).get('host_delta') if 'rs' in arms else None)


def arm_row(arm_dir, metrics, log_name):
    out = {'dt': None, 'gaps': None, 'p99': None, 'cfg': None}
    if not arm_dir or not os.path.isdir(arm_dir):
        return out
    p, sc = sidecar(arm_dir)
    if sc:
        out['dt'] = dt_s(p, sc)
        if not metrics:
            metrics = sidecar_metrics(sc)
    if metrics:
        out['gaps'] = metrics.get('frame_id_gaps')
        out['p99'] = (metrics.get('spread_ms') or {}).get('p99')
        out['py_tqo'] = sum((v or {}).get('TransferQueueOverflowCount') or 0
                            for v in (metrics.get('camera_stream_stats') or {}).values())
    out['cfg'] = cfg_s(os.path.join(arm_dir, log_name))
    return out


def extra_enc_fields(r):
    """Any encoder-ish key in the Rust REPORT.json beyond the known ones (top level and metrics)."""
    out = {}
    for scope, d in (('', r), ('metrics.', r.get('metrics') or {})):
        for k, v in d.items():
            if ENC_KEY.search(k) and k not in KNOWN_RS_KEYS and k != 'per_camera':
                out[scope + k] = v
    return out


def rust_details(rs_dir):
    r = load(os.path.join(rs_dir, 'REPORT.json')) if rs_dir else None
    if not r:
        return {}
    tl = r.get('tl_stream_delta') or {}
    tot = lambda k: sum((x or {}).get(k) or 0 for x in tl.values())  # noqa: E731
    g = r.get('grab_start_delay_ns') or {}
    lanes = r.get('lanes') or []
    assigned = collections.Counter(str(x.get('assigned_encoder')) for x in lanes)
    return {
        'tl': (tot('StreamLostFrameCount'), tot('StreamMissedPacketCount'), tot('TransferQueueOverflowCount')),
        'rec_overflow': r.get('recorder_overflow_drops'),
        'gsd_max': max(g.values()) / 1e6 if g else None,
        'status': r.get('status'),
        'encoder': r.get('encoder') or (r.get('plan') or {}).get('encoder'),
        'codec': r.get('codec') or (r.get('plan') or {}).get('codec'),
        'nvenc': r.get('nvenc_sessions'),
        'lane_count': r.get('lane_count'),
        'assigned': assigned,
        'nvenc_lanes': sum(v for k, v in assigned.items() if k.startswith('nvenc')),
        'cpu_lanes': assigned.get('cpu', 0),
        'per_cam_overflow': sum(1 for c in ((r.get('metrics') or {}).get('per_camera') or {}).values()
                                if (c or {}).get('recorder_overflow_drops')),
        'extra': extra_enc_fields(r),
    }


def main(runs):
    t1 = ['| run | stage | step | dt py/rs (s) | gaps py/rs | spread p99 py/rs (ms) | TL lost/missed/overflow (rs) '
          '| TQO py | rec overflow | UdpRcvbuf py/rs (time_squeeze) | grab_start_delay max (ms) | cfg py/rs (s) |',
          '|' + '---|' * 12]
    t2 = ['| run | step | status | codec / encoder req | nvenc opened/closed | lane_count | assigned encoders '
          '| nvenc / cpu lanes | mkv codec | MCT_ENCODER | lanes w/ overflow | other encoder fields |',
          '|' + '---|' * 12]
    for run in runs:
        for stage, label, py_dir, rs_dir, pym, rsm, pyh, rsh in steps_of(run):
            py = arm_row(py_dir, pym, 'python_write_log.jsonl')
            rs = arm_row(rs_dir, rsm, 'rust_write_log.jsonl')
            d = rust_details(rs_dir)
            pyh, rsh = pyh or {}, rsh or {}
            udp = (f"{fmt(pyh.get('udp_rcvbuf_errors'))} / {fmt(rsh.get('udp_rcvbuf_errors'))}"
                   f" ({fmt(pyh.get('time_squeeze'))} / {fmt(rsh.get('time_squeeze'))})")
            tl = '/'.join(map(str, d['tl'])) if d.get('tl') else '-'
            t1.append(f"| {run} | {stage} | {label} | {pair(py['dt'], rs['dt'])} | {pair(py['gaps'], rs['gaps'])} "
                      f"| {pair(py['p99'], rs['p99'], 4)} | {tl} | {fmt(py.get('py_tqo'))} | {fmt(d.get('rec_overflow'))} "
                      f"| {udp} | {fmt(d.get('gsd_max'))} | {pair(py['cfg'], rs['cfg'])} |")
            codecs, encs = probe_mkvs(rs_dir) if rs_dir else (collections.Counter(), collections.Counter())
            nv = d.get('nvenc') or {}
            extra = '; '.join(f'{k}={short(v)}' for k, v in (d.get('extra') or {}).items() if v) or '-'
            t2.append(f"| {run} | {label} | {fmt(d.get('status'))} | {fmt(d.get('codec'))} / {fmt(d.get('encoder'))} "
                      f"| {fmt(nv.get('opened'))}/{fmt(nv.get('closed'))} | {fmt(d.get('lane_count'))} "
                      f"| {counter(d.get('assigned') or {})} | {fmt(d.get('nvenc_lanes'))} / {fmt(d.get('cpu_lanes'))} "
                      f"| {counter(codecs)} (hevc {codecs.get('hevc', 0)}) | {counter(encs)} "
                      f"| {fmt(d.get('per_cam_overflow'))} | {extra} |")
    print('\n'.join(t1))
    print()
    print('Rust arm encoder')
    print()
    print('\n'.join(t2))
    print()
    print('CPU usage: not recorded in the arm REPORT.json (task_affinity only lists thread CPU masks).')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
