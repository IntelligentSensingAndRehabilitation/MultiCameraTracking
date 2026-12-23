#!/usr/bin/env python3
"""Synthetic host->GPU upload load (no NVENC), via the CUDA driver API (ctypes).

usage: h2d_load.py MODE CHUNK_BYTES SECONDS [STREAMS_PER_GPU]
  MODE: pageable | pinned
  CHUNK_BYTES: 0 = whole 4.7 MB NV12 frame per copy; else copy in chunks of this size,
               spread evenly over the frame period (paced).
Each stream uploads one 2048x1536 NV12 frame (4,718,592 B) every 1/30 s.
"""
import ctypes, sys, threading, time

MODE, CHUNK, SECS = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
PACED = CHUNK > 0
CHUNK = abs(CHUNK)  # negative = chunks back to back, unpaced
PER_GPU = int(sys.argv[4]) if len(sys.argv) > 4 else 4
FRAME = 2048 * 1536 * 3 // 2
cu = ctypes.CDLL("libcuda.so.1")
def ck(r, what):
    if r != 0: raise RuntimeError(f"{what} -> {r}")
ck(cu.cuInit(0), "cuInit")

def stream(gpu):
    dev = ctypes.c_int(); ck(cu.cuDeviceGet(ctypes.byref(dev), gpu), "dev")
    ctx = ctypes.c_void_p(); ck(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "ctx")
    ck(cu.cuCtxSetCurrent(ctx), "set")
    d = ctypes.c_uint64(); ck(cu.cuMemAlloc_v2(ctypes.byref(d), FRAME), "alloc")
    if MODE == "pinned":
        h = ctypes.c_void_p(); ck(cu.cuMemHostAlloc(ctypes.byref(h), FRAME, 0), "hostalloc"); hp = h.value
    else:
        buf = (ctypes.c_char * FRAME)(); hp = ctypes.addressof(buf)
    period = 1 / 30
    chunk = CHUNK or FRAME
    n = (FRAME + chunk - 1) // chunk
    t = time.perf_counter(); end = t + SECS
    while t < end:
        for i in range(n):
            off = i * chunk; size = min(chunk, FRAME - off)
            ck(cu.cuMemcpyHtoD_v2(ctypes.c_uint64(d.value + off), ctypes.c_void_p(hp + off), ctypes.c_size_t(size)), "copy")
            if PACED:
                target = t + period * (i + 1) / n
                while time.perf_counter() < target: time.sleep(0.0002)
        t += period
        dt = t - time.perf_counter()
        if dt > 0: time.sleep(dt)

ths = [threading.Thread(target=stream, args=(g,)) for g in (0, 1) for _ in range(PER_GPU)]
for th in ths: th.start()
for th in ths: th.join()
print(f"{MODE} chunk={CHUNK} done")
