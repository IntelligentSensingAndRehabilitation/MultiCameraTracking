#!/usr/bin/env python3
"""NVENC hevc bench on real camera frames (2048x1536 NV12) with the Rust encoder's options.

usage: nvenc_bench.py PRESET N0 N1 MODE(max|rt) SECONDS

Input: NVBENCH_RAW (default ./real_nv12.raw), raw 2048x1536 NV12 frames, e.g.
    ffmpeg -i <recording>.mkv -frames:v 120 -pix_fmt nv12 -f rawvideo real_nv12.raw
Output: NVBENCH_OUT (default ./bench); one JSON line per run on stdout.
max: unthrottled, measures capacity.  rt: each session paced at 30 fps (-re), checks it sustains it.
"""
import os, subprocess, sys, time, glob, shutil, json

RAW = os.environ.get("NVBENCH_RAW", "real_nv12.raw")
preset, n0, n1, mode, secs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5])
out = os.path.join(os.environ.get("NVBENCH_OUT", "bench"), f"{preset}_{n0}+{n1}_{mode}")
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
frames = int(secs * (30 if mode == "rt" else 150))

procs = {}
for gpu, n in ((0, n0), (1, n1)):
    for i in range(n):
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error"]
        if mode == "rt":
            cmd.append("-re")
        cmd += ["-stream_loop", "-1", "-f", "rawvideo", "-pix_fmt", "nv12", "-s", "2048x1536",
                "-framerate", "30", "-i", RAW, "-frames:v", str(frames),
                "-c:v", "hevc_nvenc", "-gpu", str(gpu), "-preset", preset, "-rc", "vbr", "-cq", "23",
                "-b:v", "0", "-bf", "0", "-forced-idr", "1", "-f", "matroska", "-y",
                os.path.join(out, f"o_{gpu}_{i}.mkv")]
        err = open(os.path.join(out, f"e_{gpu}_{i}"), "w")
        p = subprocess.Popen(cmd, stderr=err, stdout=subprocess.DEVNULL)
        procs[p.pid] = dict(gpu=gpu, i=i, t0=time.monotonic(), err=err.name)

smi = []
def sample():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,encoder.stats.sessionCount,utilization.encoder,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    smi.append([[x.strip() for x in l.split(",")] for l in r.strip().splitlines()])

res = []
next_sample = time.monotonic() + 3
while procs:
    pid, status, ru = os.wait4(-1, os.WNOHANG)
    if pid == 0:
        if time.monotonic() > next_sample:
            sample(); next_sample = time.monotonic() + 3
        time.sleep(0.05); continue
    info = procs.pop(pid)
    el = time.monotonic() - info["t0"]
    failed = os.path.getsize(info["err"]) > 0 or status != 0
    res.append(dict(gpu=info["gpu"], fps=frames / el, cpu=(ru.ru_utime + ru.ru_stime) / el, failed=failed))

n = n0 + n1
size = sum(os.path.getsize(f) for f in glob.glob(os.path.join(out, "o_*.mkv")))
probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=has_b_frames,pix_fmt,profile",
                        "-of", "compact", os.path.join(out, "o_0_0.mkv")], capture_output=True, text=True).stdout.strip()
ok = [r for r in res if not r["failed"]]
vram = {g: max(int(s[g][3]) for s in smi) for g in (0, 1)} if smi else {}
util = {g: max(int(s[g][2]) for s in smi) for g in (0, 1)} if smi else {}
per_gpu = {g: sum(r["fps"] for r in ok if r["gpu"] == g) for g in (0, 1)}
summary = dict(preset=preset, layout=f"{n0}+{n1}", mode=mode, failed=n - len(ok),
               total_fps=round(sum(r["fps"] for r in ok), 1),
               fps_gpu0=round(per_gpu[0], 1), fps_gpu1=round(per_gpu[1], 1),
               min_session_fps=round(min((r["fps"] for r in ok), default=0), 1),
               cpu_cores=round(sum(r["cpu"] for r in ok), 2),
               MB_per_frame=round(size / (frames * n) / 1e6, 3),
               vram_MiB_max=vram, enc_util_max=util, probe=probe)
print(json.dumps(summary))
for f in glob.glob(os.path.join(out, "o_*.mkv")):
    os.remove(f)
