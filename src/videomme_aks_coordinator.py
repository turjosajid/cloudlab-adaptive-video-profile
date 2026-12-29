import argparse
import csv
import glob
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from clip_aks_scorer import ClipAksSelector

WORKER_1_URL = "http://10.10.1.2:8000"
WORKER_2_URL = "http://10.10.1.3:8000"

VIDEO_ROOT = "/mydata/videomme/videos"
DEFAULT_CSV = "/mydata/results_gpu_videomme.csv"

OPTIONS = ["A", "B", "C", "D"]
HYBRID_MARGIN_DIFF = 0.20


def fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def uniform_timestamps(video_path: str, num_frames: int) -> list:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    dur = max(1.0, total_frames / fps)
    return np.linspace(0.5, max(0.5, dur - 0.5), num_frames).tolist()


def extract_jpegs(video_path: str, timestamps: list, quality: int = 90):
    cap = cv2.VideoCapture(video_path)
    jpegs = []
    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            frame = np.zeros((384, 384, 3), dtype=np.uint8)
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        jpegs.append(buf.tobytes() if ok_enc else b"")
    cap.release()
    return jpegs


def send_vlm_batch(
    worker_url: str,
    jpegs: list,
    timestamps: list,
    question: str,
    options_text: str,
    extract_evidence: bool = False,
    skip_mcq: bool = False,
):
    files = [
        ("frames", (f"frame_{i}.jpg", data, "image/jpeg"))
        for i, data in enumerate(jpegs)
    ]
    data = [
        ("question", question),
        ("options_text", options_text),
        ("extract_evidence", "true" if extract_evidence else "false"),
        ("skip_mcq", "true" if skip_mcq else "false"),
    ]
    for ts in timestamps:
        data.append(("timestamps", fmt_ts(ts)))

    t0 = time.perf_counter()
    resp = requests.post(f"{worker_url}/vlm_infer", files=files, data=data, timeout=600)
    resp.raise_for_status()
    total_ms = (time.perf_counter() - t0) * 1000.0
    payload = resp.json()
    compute_ms = float(payload["worker_compute_ms"])
    transfer_ms = max(0.0, total_ms - compute_ms)
    payload["total_ms"] = round(total_ms, 2)
    payload["transfer_ms"] = round(transfer_ms, 2)
    payload["kb_sent"] = round(sum(len(b) for b in jpegs) / 1024.0, 2)
    return payload


def profile_vlm_worker(name: str, worker_url: str):
    rtts = []
    meta = {}
    for _ in range(3):
        t0 = time.perf_counter()
        r = requests.get(f"{worker_url}/probe", timeout=30)
        r.raise_for_status()
        rtts.append((time.perf_counter() - t0) * 1000.0)
        meta = r.json()
    rtt_ms = float(np.median(rtts))

    # 4 calibration frames (720p-like payload) for accurate GPU per-frame & bandwidth measurement
    rng = np.random.default_rng(42)
    dummy_jpegs = []
    for _ in range(4):
        arr = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        dummy_jpegs.append(buf.tobytes())

    total_bytes = sum(len(b) for b in dummy_jpegs)
    res = send_vlm_batch(
        worker_url,
        dummy_jpegs,
        [0.0, 5.0, 10.0, 15.0],
        "Calibration probe.",
        "A. One\nB. Two\nC. Three\nD. Four",
        extract_evidence=False,
        skip_mcq=False,
    )
    transfer_ms = max(1.0, res["transfer_ms"] - rtt_ms)
    bw_kb_per_ms = (total_bytes / 1024.0) / transfer_ms
    bw_mbps = (total_bytes * 8.0) / (transfer_ms / 1000.0) / 1e6
    ms_per_frame = res["worker_compute_ms"] / 4.0

    profile = {
        "worker": name,
        "gpu_name": meta.get("gpu_name", "cpu"),
        "dtype": meta.get("dtype", "float32"),
        "cores": int(meta.get("allowed_cores", 1)),
        "rtt_ms": round(rtt_ms, 2),
        "bw_kb_per_ms": bw_kb_per_ms,
        "bw_mbps": round(bw_mbps, 2),
        "ms_per_frame": round(ms_per_frame, 2),
    }
    print(f"{name} profile: {profile}", flush=True)
    return profile


def predict_ms(p: dict, k: int, kb_per_frame: float, ignore_net: bool = False) -> float:
    if k <= 0:
        return 0.0
    net_ms = 0.0 if ignore_net else (p["rtt_ms"] + (k * kb_per_frame) / max(p["bw_kb_per_ms"], 1e-4))
    comp_ms = k * p["ms_per_frame"]
    return net_ms + comp_ms


def choose_split(
    p1: dict,
    p2: dict,
    timestamps: list,
    kb1: float,
    kb2: float,
    ignore_net: bool = False,
    gap_nudge: bool = True,
    max_penalty: float = 0.10,
) -> int:
    n = len(timestamps)

    def est_e2e(k1):
        return max(
            predict_ms(p1, k1, kb1, ignore_net=ignore_net),
            predict_ms(p2, n - k1, kb2, ignore_net=ignore_net),
        )

    best_k1 = min(
        range(1, n),
        key=lambda k1: (
            est_e2e(k1),
            abs(
                predict_ms(p1, k1, kb1, ignore_net=ignore_net)
                - predict_ms(p2, n - k1, kb2, ignore_net=ignore_net)
            ),
        ),
    )
    if (not gap_nudge) or (timestamps[best_k1] - timestamps[best_k1 - 1] >= 3.0):
        return best_k1

    best_e2e = est_e2e(best_k1)
    candidates = [
        k for k in (best_k1 - 1, best_k1, best_k1 + 1)
        if 1 <= k <= n - 1 and est_e2e(k) <= best_e2e * (1.0 + max_penalty)
    ]
    return max(candidates, key=lambda k: timestamps[k] - timestamps[k - 1])


def margin_and_best(probs: dict):
    ranked = sorted(OPTIONS, key=lambda c: probs.get(c, 0.0), reverse=True)
    best, second = ranked[0], ranked[1]
    return best, probs.get(best, 0.0) - probs.get(second, 0.0)


def aggregate_prob_only(r1: dict, r2: dict):
    b1, m1 = margin_and_best(r1["probs"])
    b2, m2 = margin_and_best(r2["probs"])
    if b1 == b2:
        return b1, "prob_agree"
    return (b1, "prob_w1_margin") if m1 >= m2 else (b2, "prob_w2_margin")


class FastLogitTextMerger:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        print(f"Loading Coordinator text merger ({model_id}) on cpu...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
        self.model.eval()
        self.letter_ids = [
            self.tokenizer.encode(c, add_special_tokens=False)[-1] for c in OPTIONS
        ]

    def merge(self, question: str, options_text: str, span1: str, ev1: str, span2: str, ev2: str) -> str:
        prompt = (
            f"Combine visual notes from two video segments to answer the multiple-choice question.\n"
            f"Segment 1 ({span1}): {ev1}\n"
            f"Segment 2 ({span2}): {ev2}\n\n"
            f"Question: {question}\n"
            f"Options:\n{options_text}\n\n"
            f"Answer with a single letter (A, B, C, or D): "
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1, self.letter_ids].float()
        return OPTIONS[int(torch.argmax(logits).item())]


def load_local_questions(max_questions: int):
    video_map = {}
    for mp4 in sorted(glob.glob(f"{VIDEO_ROOT}/**/*.mp4", recursive=True)):
        vid = os.path.basename(mp4).replace(".mp4", "")
        video_map[vid] = mp4
    print(f"Found {len(video_map)} local Video-MME videos.", flush=True)

    ds = load_dataset("lmms-lab/Video-MME", split="test")
    items = []
    for row in ds:
        vid = row["videoID"]
        if vid in video_map:
            items.append({
                "videoID": vid,
                "video_path": video_map[vid],
                "duration": row.get("duration", "unknown"),
                "question_id": row["question_id"],
                "question": row["question"],
                "options_text": "\n".join(row["options"]),
                "gt": row["answer"].strip().upper(),
            })
            if max_questions > 0 and len(items) >= max_questions:
                break
    return items


def seed_kb_estimates(sample_video_path: str) -> dict:
    sample_ts = uniform_timestamps(sample_video_path, 4)
    est = {}
    for q in (90, 45):
        jpegs = extract_jpegs(sample_video_path, sample_ts, quality=q)
        est[q] = max(5.0, sum(len(b) for b in jpegs) / 1024.0 / len(jpegs))
    print(f"Seeded real Video-MME frame sizes -> Q=90: {est[90]:.1f} KB/f, Q=45: {est[45]:.1f} KB/f", flush=True)
    return est


def run_benchmark(
    modes: list,
    max_questions: int = 90,
    num_frames: int = 16,
    csv_path: str = DEFAULT_CSV,
    bw_tag: str = "20mbps",
    slow_link_mbps: float = 40.0,
):
    items = load_local_questions(max_questions)
    if not items:
        raise RuntimeError(f"No local Video-MME videos found under {VIDEO_ROOT}.")

    selector = ClipAksSelector()
    merger = FastLogitTextMerger() if "aks_adaptive_hybrid" in modes else None

    p1 = profile_vlm_worker("Worker-1", WORKER_1_URL)
    p2 = profile_vlm_worker("Worker-2", WORKER_2_URL)

    q1_adaptive = 45 if p1["bw_mbps"] < slow_link_mbps else 90
    q2_adaptive = 45 if p2["bw_mbps"] < slow_link_mbps else 90
    print(f"Adaptive JPEG qualities (threshold {slow_link_mbps} Mbps) -> W1: Q={q1_adaptive}, W2: Q={q2_adaptive}", flush=True)

    kb_ema = seed_kb_estimates(items[0]["video_path"])

    fieldnames = [
        "bw_tag", "mode", "duration", "videoID", "question_id", "gt", "pred", "correct", "agg_path",
        "sel_ms", "agg_ms", "w1_frames", "w2_frames", "w1_kb", "w2_kb",
        "w1_transfer_ms", "w1_compute_ms", "w2_transfer_ms", "w2_compute_ms",
        "end_to_end_ms", "straggler_gap_ms",
    ]
    write_header = not os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for mode in modes:
            print(f"\n=== [{bw_tag}] Running {len(items)} questions in mode='{mode}' ===", flush=True)
            for idx, item in enumerate(items, 1):
                t_sel = time.perf_counter()
                if mode == "uniform_single_worker":
                    ts = uniform_timestamps(item["video_path"], num_frames)
                else:
                    ts, _ = selector.select_keyframes(
                        item["videoID"], item["video_path"], item["question"], num_frames=num_frames
                    )
                sel_ms = (time.perf_counter() - t_sel) * 1000.0

                if mode in ("uniform_single_worker", "aks_single_worker"):
                    jpegs = extract_jpegs(item["video_path"], ts, quality=90)
                    r1 = send_vlm_batch(
                        WORKER_1_URL, jpegs, ts, item["question"], item["options_text"],
                        extract_evidence=False, skip_mcq=False,
                    )
                    t_agg = time.perf_counter()
                    pred, _ = margin_and_best(r1["probs"])
                    agg_ms = (time.perf_counter() - t_agg) * 1000.0
                    agg_path = "single_worker"
                    k1, k2 = len(ts), 0
                    w1_kb, w2_kb = r1["kb_sent"], 0.0
                    w1_t, w1_c = r1["transfer_ms"], r1["worker_compute_ms"]
                    w2_t, w2_c = 0.0, 0.0
                    e2e_ms = r1["total_ms"] + agg_ms
                    gap_ms = r1["total_ms"]
                else:
                    if mode == "aks_naive_8_8":
                        k1, q1, q2 = num_frames // 2, 90, 90
                    elif mode == "aks_compute_only":
                        q1, q2 = 90, 90
                        k1 = choose_split(p1, p2, ts, kb_ema[90], kb_ema[90], ignore_net=True, gap_nudge=False)
                    elif mode == "aks_adaptive_no_comp":
                        q1, q2 = 90, 90
                        k1 = choose_split(p1, p2, ts, kb_ema[90], kb_ema[90], ignore_net=False, gap_nudge=True)
                    elif mode == "aks_adaptive_no_gap":
                        q1, q2 = q1_adaptive, q2_adaptive
                        k1 = choose_split(p1, p2, ts, kb_ema[q1], kb_ema[q2], ignore_net=False, gap_nudge=False)
                    else:  # aks_adaptive_prob or aks_adaptive_hybrid
                        q1, q2 = q1_adaptive, q2_adaptive
                        k1 = choose_split(p1, p2, ts, kb_ema[q1], kb_ema[q2], ignore_net=False, gap_nudge=True)

                    k2 = num_frames - k1
                    ts1, ts2 = ts[:k1], ts[k1:]
                    jpegs1 = extract_jpegs(item["video_path"], ts1, quality=q1)
                    jpegs2 = extract_jpegs(item["video_path"], ts2, quality=q2)

                    # Update EMA of actual Video-MME frame payload sizes
                    kb_ema[q1] = 0.8 * kb_ema[q1] + 0.2 * (sum(len(b) for b in jpegs1) / 1024.0 / k1)
                    kb_ema[q2] = 0.8 * kb_ema[q2] + 0.2 * (sum(len(b) for b in jpegs2) / 1024.0 / k2)

                    with ThreadPoolExecutor(max_workers=2) as pool:
                        fut1 = pool.submit(
                            send_vlm_batch, WORKER_1_URL, jpegs1, ts1,
                            item["question"], item["options_text"], False, False,
                        )
                        fut2 = pool.submit(
                            send_vlm_batch, WORKER_2_URL, jpegs2, ts2,
                            item["question"], item["options_text"], False, False,
                        )
                        r1, r2 = fut1.result(), fut2.result()

                    w1_kb, w2_kb = r1["kb_sent"], r2["kb_sent"]
                    w1_t, w1_c, w1_tot = r1["transfer_ms"], r1["worker_compute_ms"], r1["total_ms"]
                    w2_t, w2_c, w2_tot = r2["transfer_ms"], r2["worker_compute_ms"], r2["total_ms"]

                    t_agg = time.perf_counter()
                    if mode != "aks_adaptive_hybrid":
                        pred, agg_path = aggregate_prob_only(r1, r2)
                        agg_ms = (time.perf_counter() - t_agg) * 1000.0
                        e2e_ms = max(w1_tot, w2_tot) + agg_ms
                        gap_ms = abs(w1_tot - w2_tot)
                    else:
                        b1, m1 = margin_and_best(r1["probs"])
                        b2, m2 = margin_and_best(r2["probs"])
                        if b1 == b2:
                            pred, agg_path = b1, "hybrid_fast_agree"
                            agg_ms = (time.perf_counter() - t_agg) * 1000.0
                            e2e_ms = max(w1_tot, w2_tot) + agg_ms
                            gap_ms = abs(w1_tot - w2_tot)
                        elif abs(m1 - m2) >= HYBRID_MARGIN_DIFF:
                            pred = b1 if m1 > m2 else b2
                            agg_path = "hybrid_fast_margin"
                            agg_ms = (time.perf_counter() - t_agg) * 1000.0
                            e2e_ms = max(w1_tot, w2_tot) + agg_ms
                            gap_ms = abs(w1_tot - w2_tot)
                        else:
                            with ThreadPoolExecutor(max_workers=2) as pool:
                                ef1 = pool.submit(
                                    send_vlm_batch, WORKER_1_URL, jpegs1, ts1,
                                    item["question"], item["options_text"], True, True,
                                )
                                ef2 = pool.submit(
                                    send_vlm_batch, WORKER_2_URL, jpegs2, ts2,
                                    item["question"], item["options_text"], True, True,
                                )
                                er1, er2 = ef1.result(), ef2.result()

                            w1_kb += er1["kb_sent"]
                            w2_kb += er2["kb_sent"]
                            w1_t += er1["transfer_ms"]
                            w1_c += er1["worker_compute_ms"]
                            w2_t += er2["transfer_ms"]
                            w2_c += er2["worker_compute_ms"]

                            t_merge = time.perf_counter()
                            pred = merger.merge(
                                item["question"], item["options_text"],
                                er1["time_span"], er1["evidence"],
                                er2["time_span"], er2["evidence"],
                            )
                            agg_ms = (time.perf_counter() - t_merge) * 1000.0
                            agg_path = "hybrid_lazy_synthesis"
                            e2e_ms = max(w1_tot, w2_tot) + max(er1["total_ms"], er2["total_ms"]) + agg_ms
                            gap_ms = abs((w1_tot + er1["total_ms"]) - (w2_tot + er2["total_ms"]))

                correct = int(pred == item["gt"])
                writer.writerow({
                    "bw_tag": bw_tag,
                    "mode": mode,
                    "duration": item["duration"],
                    "videoID": item["videoID"],
                    "question_id": item["question_id"],
                    "gt": item["gt"],
                    "pred": pred,
                    "correct": correct,
                    "agg_path": agg_path,
                    "sel_ms": round(sel_ms, 2),
                    "agg_ms": round(agg_ms, 2),
                    "w1_frames": k1,
                    "w2_frames": k2,
                    "w1_kb": round(w1_kb, 2),
                    "w2_kb": round(w2_kb, 2),
                    "w1_transfer_ms": round(w1_t, 2),
                    "w1_compute_ms": round(w1_c, 2),
                    "w2_transfer_ms": round(w2_t, 2),
                    "w2_compute_ms": round(w2_c, 2),
                    "end_to_end_ms": round(e2e_ms, 2),
                    "straggler_gap_ms": round(gap_ms, 2),
                })
                f.flush()
                print(
                    f"[{idx}/{len(items)}] {item['videoID']} ({item['duration']},{item['question_id']}) | "
                    f"GT={item['gt']} Pred={pred} ({agg_path}) | split={k1}/{k2} | "
                    f"E2E={e2e_ms:.1f} ms | Gap={gap_ms:.1f} ms",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "uniform_single_worker",
            "aks_single_worker",
            "aks_naive_8_8",
            "aks_compute_only",
            "aks_adaptive_no_comp",
            "aks_adaptive_no_gap",
            "aks_adaptive_prob",
            "aks_adaptive_hybrid",
        ],
    )
    parser.add_argument("--max_questions", type=int, default=90)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--output_csv", type=str, default=DEFAULT_CSV)
    parser.add_argument("--bw_tag", type=str, default="20mbps")
    parser.add_argument("--slow_link_mbps", type=float, default=40.0)
    args = parser.parse_args()
    run_benchmark(
        args.modes,
        args.max_questions,
        args.num_frames,
        args.output_csv,
        args.bw_tag,
        args.slow_link_mbps,
    )