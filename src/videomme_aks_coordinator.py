import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from clip_aks_scorer import ClipAksSelector

VIDEO_DIR = Path("/mydata/videomme/videos")
CSV_PATH = "/mydata/results_videomme_aks.csv"
WORKERS = {
    "worker-1": "http://10.10.1.2:8000",
    "worker-2": "http://10.10.1.3:8000",
}
OPTIONS = ["A", "B", "C", "D"]
HIGH_Q, LOW_Q = 90, 45
SLOW_LINK_MBPS = 100.0


def fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def extract_frames_at_timestamps(video_path: str, timestamps_sec: list, jpeg_quality: int = 90):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    for sec in timestamps_sec:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            out.append((f"t_{int(sec)}.jpg", fmt_ts(sec), buf.tobytes()))
    cap.release()
    return out


def send_vlm_batch(worker_name: str, base_url: str, batch: list, question: str, options_text: str, extract_evidence: bool = True):
    if not batch:
        return {
            "worker": worker_name,
            "frames": 0,
            "payload_kb": 0.0,
            "transfer_ms": 0.0,
            "compute_ms": 0.0,
            "total_ms": 0.0,
            "time_span": "none",
            "probs": {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 1.0},
            "evidence": "No frames assigned.",
        }

    payload_kb = sum(len(b) for _, _, b in batch) / 1024.0
    files = [("frames", (fname, data, "image/jpeg")) for fname, _, data in batch]
    data = {
        "timestamps": [ts for _, ts, _ in batch],
        "question": question,
        "options_text": options_text,
        "extract_evidence": "true" if extract_evidence else "false",
    }

    t0 = time.perf_counter()
    resp = requests.post(f"{base_url}/vlm_infer", files=files, data=data, timeout=600)
    resp.raise_for_status()
    total_ms = (time.perf_counter() - t0) * 1000.0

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
        "time_span": body["time_span"],
        "probs": body["probs"],
        "evidence": body["evidence"],
    }


def profile_vlm_worker(worker_name: str, base_url: str, sample_batch: list) -> dict:
    """Calibrates RTT, effective bandwidth, and VLM compute ms/frame using a tiny 2-frame probe."""
    rtts = []
    for _ in range(3):
        t0 = time.perf_counter()
        r = requests.get(f"{base_url}/probe", timeout=10)
        r.raise_for_status()
        rtts.append((time.perf_counter() - t0) * 1000.0)
        info = r.json()

    rtt_ms = float(np.median(rtts))
    probe_res = send_vlm_batch(
        worker_name,
        base_url,
        sample_batch[:2],
        question="What is visible in these frames?",
        options_text="A. Person\nB. Animal\nC. Vehicle\nD. Object",
        extract_evidence=True,
    )
    net_ms = max(1.0, probe_res["transfer_ms"] - rtt_ms)
    bw_kb_per_ms = probe_res["payload_kb"] / net_ms
    bw_mbps = (probe_res["payload_kb"] * 1024.0 * 8.0) / (net_ms * 1000.0)
    ms_per_frame = probe_res["compute_ms"] / max(1, probe_res["frames"])

    return {
        "worker": worker_name,
        "cores": int(info["allowed_cores"]),
        "rtt_ms": round(rtt_ms, 2),
        "bw_kb_per_ms": bw_kb_per_ms,
        "bw_mbps": round(bw_mbps, 2),
        "ms_per_frame": round(ms_per_frame, 2),
    }


def predict_ms(p: dict, k: int, kb_per_frame: float) -> float:
    if k <= 0:
        return 0.0
    return p["rtt_ms"] + (k * kb_per_frame) / p["bw_kb_per_ms"] + k * p["ms_per_frame"]


def choose_gap_aware_split(p1: dict, p2: dict, timestamps: list, kb1: float, kb2: float) -> int:
    """Finds optimal k1 minimizing max(T1, T2), nudging +/-1 frame to avoid splitting tight AKS spikes."""
    n = len(timestamps)
    best_k1 = min(
        range(1, n),
        key=lambda k1: (max(predict_ms(p1, k1, kb1), predict_ms(p2, n - k1, kb2)), abs(predict_ms(p1, k1, kb1) - predict_ms(p2, n - k1, kb2))),
    )
    # Nudge within +/-1 frame toward the largest chronological time gap
    candidates = [k for k in (best_k1 - 1, best_k1, best_k1 + 1) if 1 <= k <= n - 1]
    return max(candidates, key=lambda k: timestamps[k] - timestamps[k - 1])


class LightweightTextMerger:
    """Tiny text-only Hugging Face LLM on coordinator to merge worker evidence notes."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(len(os.sched_getaffinity(0)))
        print(f"Loading Coordinator text merger ({model_id}) on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.opt_ids = [self.tokenizer.encode(c, add_special_tokens=False)[-1] for c in OPTIONS]

    def __call__(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            scores = self.model(**inputs).logits[0, -1, self.opt_ids].float()
        return OPTIONS[int(torch.argmax(scores).item())]


def hybrid_aggregate(r1: dict, r2: dict, question: str, options_text: str, merger: LightweightTextMerger):
    p1, p2 = r1["probs"], r2["probs"]
    b1 = max(OPTIONS, key=lambda c: p1[c])
    b2 = max(OPTIONS, key=lambda c: p2[c])

    if p1[b1] >= 0.70 and p2["E"] >= 0.50:
        return b1, "fast_path_w1"
    if p2[b2] >= 0.70 and p1["E"] >= 0.50:
        return b2, "fast_path_w2"
    if b1 == b2 and p1[b1] >= 0.60 and p2[b2] >= 0.60:
        return b1, "fast_path_agree"

    prompt = (
        f"You are combining visual observations from two chronological parts of a video.\n"
        f"Question: {question}\n"
        f"Options:\n{options_text}\n\n"
        f"Part 1 ({r1['time_span']}): {r1['evidence']}\n"
        f"Part 2 ({r2['time_span']}): {r2['evidence']}\n\n"
        f"Reply with ONLY the single correct option letter (A, B, C, or D)."
    )
    return merger(prompt), "map_reduce_synthesis"


def run_benchmark(max_questions: int = 6, mode: str = "aks_adaptive"):
    # Index all downloaded .mp4 files by videoID
    local_videos = {p.stem: str(p) for p in VIDEO_DIR.rglob("*.mp4")}
    print(f"Found {len(local_videos)} local Video-MME videos.")

    ds = load_dataset("lmms-lab/Video-MME", split="test")
    rows = [r for r in ds if r["videoID"] in local_videos][:max_questions]
    print(f"Running {len(rows)} Video-MME questions in mode='{mode}'...")

    selector = ClipAksSelector()
    merger = LightweightTextMerger()

    # Profile both VLM workers once using 2 frames from the first video
    first_vid = rows[0]["videoID"]
    cal_batch = extract_frames_at_timestamps(local_videos[first_vid], [1.0, 5.0], jpeg_quality=HIGH_Q)
    p1 = profile_vlm_worker("worker-1", WORKERS["worker-1"], cal_batch)
    p2 = profile_vlm_worker("worker-2", WORKERS["worker-2"], cal_batch)
    print(f"Worker-1 profile: {p1}")
    print(f"Worker-2 profile: {p2}")

    correct = 0
    for idx, row in enumerate(rows, 1):
        vid = row["videoID"]
        vpath = local_videos[vid]
        question = row["question"]
        options_text = "\n".join(row["options"])
        gt = row["answer"].strip().upper()

        # 1. Select 16 keyframes via CLIP + AKS
        t_sel = time.perf_counter()
        sel_ts, _ = selector.select_keyframes(vid, vpath, question, num_frames=16)
        sel_ms = round((time.perf_counter() - t_sel) * 1000.0, 2)

        # 2. Choose JPEG quality & split based on mode
        q1 = LOW_Q if (mode == "aks_adaptive" and p1["bw_mbps"] < SLOW_LINK_MBPS) else HIGH_Q
        q2 = LOW_Q if (mode == "aks_adaptive" and p2["bw_mbps"] < SLOW_LINK_MBPS) else HIGH_Q

        frames_q1 = extract_frames_at_timestamps(vpath, sel_ts, jpeg_quality=q1)
        frames_q2 = frames_q1 if q1 == q2 else extract_frames_at_timestamps(vpath, sel_ts, jpeg_quality=q2)

        kb1 = sum(len(b) for _, _, b in frames_q1) / (1024.0 * max(1, len(frames_q1)))
        kb2 = sum(len(b) for _, _, b in frames_q2) / (1024.0 * max(1, len(frames_q2)))

        if mode == "aks_naive_8_8":
            k1 = len(sel_ts) // 2
        elif mode == "aks_single_worker":
            k1 = len(sel_ts)
        else:
            k1 = choose_gap_aware_split(p1, p2, sel_ts, kb1, kb2)

        b1 = frames_q1[:k1]
        b2 = frames_q2[k1:]

        # 3. Dispatch to both frozen VLM workers in parallel
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(send_vlm_batch, "worker-1", WORKERS["worker-1"], b1, question, options_text, True)
            f2 = pool.submit(send_vlm_batch, "worker-2", WORKERS["worker-2"], b2, question, options_text, True)
            r1, r2 = f1.result(), f2.result()

        # 4. Aggregate final Video-MME answer
        t_agg = time.perf_counter()
        if mode == "aks_single_worker":
            pred = max(OPTIONS, key=lambda c: r1["probs"][c])
            agg_path = "single_worker"
        else:
            pred, agg_path = hybrid_aggregate(r1, r2, question, options_text, merger)
        agg_ms = round((time.perf_counter() - t_agg) * 1000.0, 2)

        is_ok = int(pred == gt)
        correct += is_ok
        e2e_ms = round(max(r1["total_ms"], r2["total_ms"]) + agg_ms, 2)
        gap_ms = round(abs(r1["total_ms"] - r2["total_ms"]), 2)

        out_row = {
            "mode": mode,
            "videoID": vid,
            "question_id": row["question_id"],
            "gt": gt,
            "pred": pred,
            "correct": is_ok,
            "agg_path": agg_path,
            "sel_ms": sel_ms,
            "agg_ms": agg_ms,
            "w1_frames": r1["frames"],
            "w2_frames": r2["frames"],
            "w1_transfer_ms": r1["transfer_ms"],
            "w1_compute_ms": r1["compute_ms"],
            "w2_transfer_ms": r2["transfer_ms"],
            "w2_compute_ms": r2["compute_ms"],
            "end_to_end_ms": e2e_ms,
            "straggler_gap_ms": gap_ms,
        }

        exists = os.path.isfile(CSV_PATH)
        with open(CSV_PATH, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(out_row)

        print(f"[{idx}/{len(rows)}] {vid} | GT={gt} Pred={pred} ({agg_path}) | split={r1['frames']}/{r2['frames']} | E2E={e2e_ms} ms | Gap={gap_ms} ms")

    print(f"\nDone! Accuracy ({mode}): {correct}/{len(rows)} ({100.0*correct/max(1,len(rows)):.1f}%) -> saved to {CSV_PATH}")


if __name__ == "__main__":
    # Run a 6-question dry run comparing Naive 8/8 vs. AKS Adaptive!
    run_benchmark(max_questions=6, mode="aks_naive_8_8")
    run_benchmark(max_questions=6, mode="aks_adaptive")