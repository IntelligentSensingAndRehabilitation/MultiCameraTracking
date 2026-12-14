"""Quality vs size on live raw frames from `rs_engine record --raw-tap N` (offline, no camera).

usage: quality_live.py RAW_TAP_DIR WORK_DIR [N_FRAMES=150]
Reference per camera = the engine's own bilinear demosaic (rs_engine encode-tap --bgr-dump),
converted once to yuv420p. Each setting encodes that reference (Rust lanes: g=30, no B-frames);
Python's arm writes the BGR frames with cv2.VideoWriter(mp4v), as FlirRecorder does.
Prints one JSON line per (camera, setting): bytes/frame, SSIM, PSNR (all frames, vs reference).
"""
import json, os, re, subprocess, sys, concurrent.futures as cf
import numpy as np

TAP, WORK = sys.argv[1], sys.argv[2]
NF = int(sys.argv[3]) if len(sys.argv) > 3 else 150
RS = os.environ.get('RS_ENGINE', '/workspaces/MultiCameraTracking/rust_acquisition/target/release/rs_engine')
meta = json.load(open(f'{TAP}/tap.json'))
FPS = meta['fps']; W, H = 2048, 1536

VAAPI_DEVICE = os.environ.get('VAAPI_DEVICE', '/dev/dri/renderD128')
VAAPI_QPS = [int(q) for q in os.environ.get('VAAPI_QPS', '18,20,22,24,26,28,30,32,34').split(',')]
VAAPI = ['-vf', 'format=nv12,hwupload']  # with PRE: -vaapi_device before the input
SETTINGS = (
    [(f'hevc_nvenc p3 cq{q}', 'hevc_nvenc', q, ['-c:v', 'hevc_nvenc', '-preset', 'p3', '-rc', 'vbr', '-cq', str(q), '-b:v', '0', '-bf', '0', '-g', '30']) for q in range(21, 38, 2)] +
    [(f'h264_nvenc p3 cq{q}', 'h264_nvenc', q, ['-c:v', 'h264_nvenc', '-preset', 'p3', '-rc', 'vbr', '-cq', str(q), '-b:v', '0', '-bf', '0', '-g', '30']) for q in range(19, 36, 2)] +
    [(f'libx264 veryfast crf{q}', 'libx264 veryfast', q, ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(q), '-bf', '0', '-g', '30']) for q in range(14, 31, 2)] +
    [(f'libx264 ultrafast crf{q}', 'libx264 ultrafast', q, ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', str(q), '-bf', '0', '-g', '30']) for q in range(14, 31, 2)] +
    [(f'libx265 ultrafast crf{q}', 'libx265 ultrafast', q, ['-c:v', 'libx265', '-preset', 'ultrafast', '-crf', str(q), '-x265-params', 'log-level=error:bframes=0:keyint=30:open-gop=0']) for q in range(10, 27, 2)] +
    [(f'libx265 veryfast crf{q}', 'libx265 veryfast', q, ['-c:v', 'libx265', '-preset', 'veryfast', '-crf', str(q), '-x265-params', 'log-level=error:bframes=0:keyint=30:open-gop=0']) for q in range(14, 29, 2)]
 +
    [(f'mpeg4 qscale{q}', 'mpeg4 (Rust mp4v)', q, ['-c:v', 'mpeg4', '-q:v', str(q), '-g', '30', '-bf', '0']) for q in range(2, 9)] +
    # As rs_engine --encoder vaapi: rc_mode=CQP, qp, no B-frames, GOP 30, NV12 upload (VAAPI_DEVICE).
    [(f'hevc_vaapi qp{q}', 'hevc_vaapi', q, VAAPI + ['-c:v', 'hevc_vaapi', '-rc_mode', 'CQP', '-qp', str(q), '-bf', '0', '-g', '30']) for q in VAAPI_QPS] +
    [(f'h264_vaapi qp{q}', 'h264_vaapi', q, VAAPI + ['-c:v', 'h264_vaapi', '-rc_mode', 'CQP', '-qp', str(q), '-bf', '0', '-g', '30']) for q in VAAPI_QPS] +
    # low_power=1: the fixed-function VDEnc path (EncSliceLP)
    [(f'hevc_vaapi lp qp{q}', 'hevc_vaapi_lp', q, VAAPI + ['-c:v', 'hevc_vaapi', '-low_power', '1', '-rc_mode', 'CQP', '-qp', str(q), '-bf', '0', '-g', '30']) for q in VAAPI_QPS] +
    [(f'h264_vaapi lp qp{q}', 'h264_vaapi_lp', q, VAAPI + ['-c:v', 'h264_vaapi', '-low_power', '1', '-rc_mode', 'CQP', '-qp', str(q), '-bf', '0', '-g', '30']) for q in VAAPI_QPS]
)
if os.environ.get('FAMILIES'):
    SETTINGS = [x for x in SETTINGS if any(f in x[1] for f in os.environ['FAMILIES'].split(','))]

def run(*a):
    r = subprocess.run(a, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(' '.join(a[:6]) + ': ' + r.stderr[-400:])
    return r

def yuvin(path):
    return ['-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-r', f'{FPS}', '-i', path]

def measure(dec, ref):
    r = subprocess.run(['ffmpeg', '-hide_banner', *yuvin(dec), *yuvin(ref), '-lavfi', '[0:v][1:v]ssim;[0:v][1:v]psnr', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    return float(re.search(r'SSIM .*All:([\d.]+)', r).group(1)), float(re.search(r'PSNR .*average:([\d.]+)', r).group(1))

def decode(path, out):
    run('ffmpeg', '-v', 'error', '-y', '-i', path, '-vsync', 'passthrough', '-pix_fmt', 'yuv420p', '-f', 'rawvideo', out)
    assert os.path.getsize(out) == NF * W * H * 3 // 2, (path, os.path.getsize(out))

def camera(lane):
    s = lane['serial']; d = f'{WORK}/{s}'; os.makedirs(d, exist_ok=True)
    raw = np.load(f"{TAP}/{lane['file']}", mmap_mode='r')[:NF]
    np.save(f'{d}/raw.npy', np.ascontiguousarray(raw))
    run(RS, 'encode-tap', '--raw', f'{d}/raw.npy', '--pixel-format', lane['pixel_format'], '--fps', str(FPS),
        '--codec', 'h264', '--bgr-dump', f'{d}/bgr.npy', '--out', f'{d}/tap.mkv')
    os.remove(f'{d}/raw.npy')
    bgr = np.load(f'{d}/bgr.npy', mmap_mode='r'); assert bgr.shape == (NF, H, W, 3), bgr.shape
    bgr.tofile(f'{d}/bgr.raw') if not os.path.exists(f'{d}/bgr.raw') else None
    ref = f'{d}/ref.yuv'
    run('ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', f'{FPS}', '-i', f'{d}/bgr.raw',
        '-pix_fmt', 'yuv420p', '-f', 'rawvideo', ref)
    out = []
    import cv2
    vw = cv2.VideoWriter(f'{d}/python.mp4', cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    for i in range(NF): vw.write(np.ascontiguousarray(bgr[i]))
    vw.release()
    decode(f'{d}/python.mp4', f'{d}/dec.yuv')
    out.append(dict(serial=s, name='Python cv2 mp4v', family='python', q=None, bpf=os.path.getsize(f'{d}/python.mp4') / NF, ssim_psnr=measure(f'{d}/dec.yuv', ref)))
    for name, fam, q, args in SETTINGS:
        mkv = f'{d}/enc.mkv'
        pre = ['-vaapi_device', VAAPI_DEVICE] if 'vaapi' in fam else []
        run('ffmpeg', '-v', 'error', '-y', *pre, *yuvin(ref), *args, mkv)
        decode(mkv, f'{d}/dec.yuv')
        out.append(dict(serial=s, name=name, family=fam, q=q, bpf=os.path.getsize(mkv) / NF, ssim_psnr=measure(f'{d}/dec.yuv', ref)))
    if os.environ.get('KEEP_REF'): os.replace(ref, f"{os.environ['KEEP_REF']}/{s}.yuv")
    for f in ('bgr.npy', 'bgr.raw', 'dec.yuv', 'enc.mkv', 'tap.mkv', 'ref.yuv'):
        try: os.remove(f'{d}/{f}')
        except OSError: pass
    return out

with cf.ProcessPoolExecutor(int(os.environ.get('JOBS', '6'))) as ex:
    for rows in ex.map(camera, meta['lanes']):
        for r in rows: print(json.dumps(r), flush=True)

