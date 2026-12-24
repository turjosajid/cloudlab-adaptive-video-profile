import os
import time
import socket
from concurrent.futures import ThreadPoolExecutor
from typing import List

import cv2
import numpy as np
import psutil
from fastapi import FastAPI, File, UploadFile

# Prevent OpenCV from spawning extra hidden threads so `taskset` core limits
# produce clean, predictable compute scaling across workers.
cv2.setNumThreads(1)

app = FastAPI()


def get_allowed_cores() -> int:
    """Returns the exact number of CPU cores this process is allowed to use (respects taskset)."""
    return len(os.sched_getaffinity(0))


def process_single_frame(raw_bytes: bytes, compute_iters: int = 25) -> dict:
    """Decodes a JPEG frame and runs a CPU-bound feature extraction stand-in."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"mean_intensity": 0.0, "edge_score": 0.0}

    resized = cv2.resize(img, (640, 360))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Repeat OpenCV C++ ops (which release the Python GIL) to mimic vision-encoder load
    blurred = gray
    for _ in range(compute_iters):
        blurred = cv2.GaussianBlur(blurred, (9, 9), 0)

    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    return {
        "mean_intensity": float(np.mean(gray)),
        "edge_score": float(np.mean(mag)),
    }


@app.get("/probe")
def probe():
    """Health and resource check called by the coordinator."""
    mem = psutil.virtual_memory()
    return {
        "hostname": socket.gethostname(),
        "allowed_cores": get_allowed_cores(),
        "available_mem_gb": round(mem.available / (1024 ** 3), 2),
    }


@app.post("/process_frames")
async def process_frames(frames: List[UploadFile] = File(...)):
    """Receives a batch of JPEG frames and returns features + pure compute time."""
    # Read all incoming bytes first so network upload time is separated from compute time
    payloads = [await f.read() for f in frames]

    t_start = time.perf_counter()
    cores = get_allowed_cores()
    with ThreadPoolExecutor(max_workers=cores) as pool:
        features = list(pool.map(process_single_frame, payloads))
    compute_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "hostname": socket.gethostname(),
        "allowed_cores": cores,
        "frames_processed": len(features),
        "worker_compute_ms": round(compute_ms, 2),
        "features": features,
    }