"""Size vs quality per encoder setting, offline (no camera).

QUALITY_RAW: raw 2048x1536 NV12 frames (default real_nv12.raw); QUALITY_OUT: work dir.
Needs ffmpeg with hevc_nvenc/h264_nvenc/libx265/libx264 and OpenCV (for the Python mp4v arm).
"""
import subprocess, os, re, sys, json, numpy as np, cv2
RAW = os.environ.get('QUALITY_RAW', 'real_nv12.raw'); Q = os.environ.get('QUALITY_OUT', 'quality_out'); os.makedirs(Q, exist_ok=True)
W, H, FPS = 2048, 1536, 30
N = os.path.getsize(RAW) // (W * H * 3 // 2)
src = ['-f', 'rawvideo', '-pix_fmt', 'nv12', '-s', f'{W}x{H}', '-r', str(FPS), '-i', RAW]
def ff(*a): return subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', *a], capture_output=True, text=True)
REF = f'{Q}/ref.yuv'
if not os.path.exists(REF): ff(*src, '-pix_fmt', 'yuv420p', '-f', 'rawvideo', REF)
def metrics(path):
    dec = f'{Q}/dec.yuv'
    ff('-i', path, '-vsync', 'passthrough', '-pix_fmt', 'yuv420p', '-f', 'rawvideo', dec)
    assert os.path.getsize(dec) == os.path.getsize(REF), (path, os.path.getsize(dec), os.path.getsize(REF))
    yuv = ['-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-r', str(FPS), '-i']
    r = subprocess.run(['ffmpeg', '-hide_banner', *yuv, dec, *yuv, REF, '-lavfi',
        '[0:v][1:v]ssim;[0:v][1:v]psnr', '-f', 'null', '-'], capture_output=True, text=True).stderr
    ssim = float(re.search(r'SSIM .*All:([\d.]+)', r).group(1)); psnr = re.search(r'PSNR .*average:([\d.inf]+)', r).group(1)
    return ssim, float(psnr)
variants = []
for cq in (23, 28, 29, 30, 31, 32, 36):
    variants.append((f'hevc_nvenc p3 cq{cq}', ['-c:v', 'hevc_nvenc', '-preset', 'p3', '-rc', 'vbr', '-cq', str(cq), '-b:v', '0', '-bf', '0'], 'mkv'))
for cq in (23, 26, 27, 28, 32):
    variants.append((f'h264_nvenc p3 cq{cq}', ['-c:v', 'h264_nvenc', '-preset', 'p3', '-rc', 'vbr', '-cq', str(cq), '-b:v', '0', '-bf', '0'], 'mkv'))
for crf in (16, 18, 20):
    variants.append((f'libx265 ultrafast crf{crf}', ['-c:v', 'libx265', '-preset', 'ultrafast', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-x265-params', 'log-level=error'], 'mkv'))
for crf in (18, 21, 24):
    variants.append((f'libx264 ultrafast crf{crf}', ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', str(crf), '-pix_fmt', 'yuv420p'], 'mkv'))
variants += [('libx265 ultrafast crf24 (Rust CPU)', ['-c:v', 'libx265', '-preset', 'ultrafast', '-crf', '24', '-pix_fmt', 'yuv420p', '-x265-params', 'log-level=error'], 'mkv'),
             ('libx264 ultrafast crf28 (Rust CPU)', ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '28', '-pix_fmt', 'yuv420p'], 'mkv'),
             ('mpeg4 qscale5 (Rust mp4v)', ['-c:v', 'mpeg4', '-q:v', '5', '-pix_fmt', 'yuv420p'], 'mkv')]
rows = []
for name, args, ext in variants:
    out = f"{Q}/{re.sub(r'[^a-z0-9]+', '_', name.lower())}.{ext}"
    e = ff(*src, *args, out)
    if e.returncode: print(name, 'FAILED', e.stderr[-300:]); continue
    rows.append((name, os.path.getsize(out) / N, *metrics(out)))
# Python FlirRecorder: cv2.VideoWriter mp4v from BGR
out = f'{Q}/python_cv2_mp4v.mp4'
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
with open(RAW, 'rb') as f:
    for _ in range(N):
        yuv = np.frombuffer(f.read(W * H * 3 // 2), np.uint8).reshape(H * 3 // 2, W)
        vw.write(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12))
vw.release()
rows.append(('Python cv2 mp4v (FlirRecorder)', os.path.getsize(out) / N, *metrics(out)))
print('| encoder setting | kB / frame | MB / camera / min at 30 fps | SSIM | PSNR (dB) |\n|---|---|---|---|---|')
for name, b, ssim, psnr in rows:
    print(f'| {name} | {b/1e3:.1f} | {b*30*60/1e6:.1f} | {ssim:.4f} | {psnr:.2f} |')
