import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

VIDEO_PATH = "/mydata/videos/sample_10min.mp4"
CSV_PATH = "/mydata/results_baseline.csv"
WORKERS = {
    "worker-1": "http://10.10.1.2:8000",
    "worker-2": "http://10.10.1.3:8000",
}


def extract_uniform_frames(video_path: str, num_frames: int = 32, jpeg_quality: int = 90):
    """Samples `num_frames` evenly spaced frames and encodes them as JPEG bytes."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    encoded_frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            encoded_frames.append((f"frame_{idx}.jpg", buf.tobytes()))
    cap.release()
    return encoded_frames


def send_batch(worker_name: str, base_url: str, batch: list) -> dict:
    """Sends a batch of JPEG frames to one worker and separates transfer vs. compute time."""
    if not batch:
        return {
            "worker": worker_name,
            "frames": 0,
            "payload_kb": 0.0,
            "transfer_ms": 0.0,
            "compute_ms": 0.0,
            "total_ms": 0.0,
        }

    payload_kb = sum(len(b) for _, b in batch) / 1024.0
    files = [("frames", (fname, data, "image/jpeg")) for fname, data in batch]

    t_start = time.perf_counter()
    resp = requests.post(f"{base_url}/process_frames", files=files, timeout=120)
    resp.raise_for_status()
    total_ms = (time.perf_counter() - t_start) * 1000.0

    body = resp.json()
    compute_ms = float(body["worker_compute_ms"])
    transfer_ms = max(0.0, total_ms - compute_ms)

    return {
        "worker": worker_name,
        "frames": len(batch),
        "payload_kb": round(payload_kb, 2),
        "transfer_ms": round(transfer_ms, 2),
        "compute_ms": round(compute_ms, 2),
        "total_ms": round(total_ms, 2),
    }


def log_result(row: dict):
    file_exists = os.path.isfile(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def run_baseline(num_frames: int = 32, strategy_label: str = "uniform_50_50_balanced"):
    # 1. Probe workers first
    print("=== Probing Workers ===")
    for name, url in WORKERS.items():
        info = requests.get(f"{url}/probe", timeout=5).json()
        print(f"  {name}: {info}")

    # 2. Extract frames on coordinator
    t_ext = time.perf_counter()
    frames = extract_uniform_frames(VIDEO_PATH, num_frames=num_frames)
    print(f"\nExtracted {len(frames)} frames in {(time.perf_counter() - t_ext)*1000:.1f} ms")

    # 3. Naive 50/50 split
    mid = len(frames) // 2
    batch_w1 = frames[:mid]
    batch_w2 = frames[mid:]

    # 4. Dispatch to both workers in parallel
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(send_batch, "worker-1", WORKERS["worker-1"], batch_w1)
        f2 = pool.submit(send_batch, "worker-2", WORKERS["worker-2"], batch_w2)
        r1 = f1.result()
        r2 = f2.result()

    end_to_end_ms = round(max(r1["total_ms"], r2["total_ms"]), 2)
    straggler_gap_ms = round(abs(r1["total_ms"] - r2["total_ms"]), 2)

    row = {
        "strategy": strategy_label,
        "w1_frames": r1["frames"],
        "w2_frames": r2["frames"],
        "w1_payload_kb": r1["payload_kb"],
        "w2_payload_kb": r2["payload_kb"],
        "w1_transfer_ms": r1["transfer_ms"],
        "w1_compute_ms": r1["compute_ms"],
        "w1_total_ms": r1["total_ms"],
        "w2_transfer_ms": r2["transfer_ms"],
        "w2_compute_ms": r2["compute_ms"],
        "w2_total_ms": r2["total_ms"],
        "end_to_end_latency_ms": end_to_end_ms,
        "idle_straggler_gap_ms": straggler_gap_ms,
    }
    log_result(row)

    print("\n=== Run Summary ===")
    print(f"  worker-1 -> {r1['frames']} frames | transfer: {r1['transfer_ms']} ms | compute: {r1['compute_ms']} ms | total: {r1['total_ms']} ms")
    print(f"  worker-2 -> {r2['frames']} frames | transfer: {r2['transfer_ms']} ms | compute: {r2['compute_ms']} ms | total: {r2['total_ms']} ms")
    print(f"  End-to-End Latency: {end_to_end_ms} ms | Straggler Idle Gap: {straggler_gap_ms} ms")
    print(f"  Logged to {CSV_PATH}")


if __name__ == "__main__":
    run_baseline(num_frames=32, strategy_label="uniform_50_50_balanced")