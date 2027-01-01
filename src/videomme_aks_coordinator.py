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

WORKER_1_URL = "http://10.10.1.2:8000"  # NVIDIA A30
WORKER_2_URL = "http://10.10.1.3:8000"  # Tesla P100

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


def decode_frames_bgr(video_path: str, timestamps: list) -> list:
    cap = cv2.VideoCapture(video_path)
    frames = []
    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            frame = np.zeros((384, 384, 3), dtype=np.uint8)
        frames.append(frame)
    cap.release()
    return frames


def encode_jpegs(frames_bgr: list, quality: int = 90) -> list:
    jpegs = []
    for frame in frames_bgr:
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        jpegs.append(buf.tobytes() if ok_enc else b"")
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
    """2-point affine profiler: probes k=2 and k=8 frames to fit T_comp(k) = alpha + beta * k."""
    rtts = []
    meta = {}
    for _ in range(3):
        t0 = time.perf_counter()
        r = requests.get(f"{worker_url}/probe", timeout=30)
        r.raise_for_status()
        rtts.append((time.perf_counter() - t0) * 1000.0)
        meta = r.json()
    rtt_ms = float(np.median(rtts))

    rng = np.random.default_rng(42)

    def make_dummy(k):
        jpegs = []
        for _ in range(k):
            arr = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
            _, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            jpegs.append(buf.tobytes())
        return jpegs

    jpegs2 = make_dummy(2)
    res2 = send_vlm_batch(
        worker_url, jpegs2, [0.0, 5.0],
        "Calibration probe.", "A. One\nB. Two\nC. Three\nD. Four",
        extract_evidence=False, skip_mcq=False,
    )
    jpegs8 = make_dummy(8)
    res8 = send_vlm_batch(
        worker_url, jpegs8, [float(i * 5) for i in range(8)],
        "Calibration probe.", "A. One\nB. Two\nC. Three\nD. Four",
        extract_evidence=False, skip_mcq=False,
    )

    c2 = float(res2["worker_compute_ms"])
    c8 = float(res8["worker_compute_ms"])
    beta_ms = max(1.0, (c8 - c2) / 6.0)
    alpha_ms = max(0.0, c2 - 2.0 * beta_ms)
    linear_ms_per_frame = (c2 + c8) / 10.0

    bytes8 = sum(len(b) for b in jpegs8)
    transfer8_ms = max(1.0, float(res8["transfer_ms"]) - rtt_ms)
    bw_kb_per_ms = (bytes8 / 1024.0) / transfer8_ms
    bw_mbps = (bytes8 * 8.0) / (transfer8_ms / 1000.0) / 1e6

    profile = {
        "worker": name,
        "gpu_name": meta.get("gpu_name", "cpu"),
        "dtype": meta.get("dtype", "float32"),
        "cores": int(meta.get("allowed_cores", 1)),
        "rtt_ms": round(rtt_ms, 2),
        "bw_kb_per_ms": bw_kb_per_ms,
        "bw_mbps": round(bw_mbps, 2),
        "alpha_ms": round(alpha_ms, 2),
        "beta_ms": round(beta_ms, 2),
        "linear_ms_per_frame": round(linear_ms_per_frame, 2),
    }
    print(f"{name} affine profile: {profile}", flush=True)
    return profile


def predict_ms_exact(p: dict, k: int, total_kb: float, ignore_net: bool = False, linear: bool = False) -> float:
    if k <= 0:
        return 0.0
    net_ms = 0.0 if ignore_net else (p["rtt_ms"] + total_kb / max(p["bw_kb_per_ms"], 1e-4))
    comp_ms = (k * p["linear_ms_per_frame"]) if linear else (p["alpha_ms"] + k * p["beta_ms"])
    return net_ms + comp_ms


def choose_split_exact(
    p1: dict,
    p2: dict,
    timestamps: list,
    kb_list1: list,
    kb_list2: list,
    ignore_net: bool = False,
    gap_nudge: bool = True,
    linear: bool = False,
    allow_single: bool = True,
    max_penalty: float = 0.10,
) -> int:
    n = len(timestamps)
    k_range = range(0, n + 1) if (allow_single or n <= 1) else range(1, n)

    pref1 = [0.0]
    for kb in kb_list1:
        pref1.append(pref1[-1] + kb)
    pref2 = [0.0]
    for kb in kb_list2:
        pref2.append(pref2[-1] + kb)

    def est_times(k1):
        t1 = predict_ms_exact(p1, k1, pref1[k1], ignore_net=ignore_net, linear=linear)
        t2 = predict_ms_exact(p2, n - k1, pref2[n] - pref2[k1], ignore_net=ignore_net, linear=linear)
        return t1, t2

    def est_e2e(k1):
        return max(est_times(k1))

    best_k1 = min(
        k_range,
        key=lambda k1: (est_e2e(k1), abs(est_times(k1)[0] - est_times(k1)[1])),
    )

    if best_k1 in (0, n) or (not gap_nudge) or (timestamps[best_k1] - timestamps[best_k1 - 1] >= 3.0):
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


def run_benchmark(
    modes: list,
    max_questions: int = 90,
    num_frames: int = 16,
    csv_path: str = DEFAULT_CSV,
    bw_tag: str = "edge_cloud_5mbps",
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

    fieldnames = [
        "bw_tag", "mode", "duration", "videoID", "question_id", "gt", "pred", "correct", "agg_path",
        "sel_ms", "agg_ms", "w1_frames", "w2_frames", "w1_kb", "w2_kb",
        "w1_transfer_ms", "w1_compute_ms", "w2_transfer_ms", "w2_compute_ms",
        "end_to_end_ms", "straggler_gap_ms",
    ]
    done = set()
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    if not write_header:
        with open(csv_path, "r", newline="") as rf:
            for row in csv.DictReader(rf):
                done.add((row["bw_tag"], row["mode"], row["question_id"]))
        print(f"Resuming: skipping {len(done)} already-completed rows in {csv_path}.", flush=True)

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for mode in modes:
            print(f"\n=== [{bw_tag}] Running {len(items)} questions in mode='{mode}' ===", flush=True)
            for idx, item in enumerate(items, 1):
                if (bw_tag, mode, item["question_id"]) in done:
                    continue
                t_sel = time.perf_counter()
                if mode == "uniform_single_worker":
                    ts = uniform_timestamps(item["video_path"], num_frames)
                else:
                    ts, _ = selector.select_keyframes(
                        item["videoID"], item["video_path"], item["question"], num_frames=num_frames
                    )
                sel_ms = (time.perf_counter() - t_sel) * 1000.0

                # Decode once, then encode at the exact JPEG qualities required by this mode
                frames_bgr = decode_frames_bgr(item["video_path"], ts)
                if mode in (
                    "uniform_single_worker", "aks_single_worker", "aks_edge_only",
                    "aks_naive_8_8", "aks_compute_only", "aks_adaptive_no_comp",
                ):
                    q1, q2 = 90, 90
                else:
                    q1, q2 = q1_adaptive, q2_adaptive

                all_jpegs1 = encode_jpegs(frames_bgr, quality=q1)
                all_jpegs2 = all_jpegs1 if q2 == q1 else encode_jpegs(frames_bgr, quality=q2)
                kb_list1 = [len(b) / 1024.0 for b in all_jpegs1]
                kb_list2 = [len(b) / 1024.0 for b in all_jpegs2]

                n_actual = len(ts)
                if mode in ("uniform_single_worker", "aks_single_worker"):
                    k1 = n_actual
                elif mode == "aks_edge_only":
                    k1 = 0
                elif mode == "aks_naive_8_8":
                    k1 = n_actual // 2
                elif mode == "aks_linear_1pt":
                    k1 = choose_split_exact(p1, p2, ts, kb_list1, kb_list2, ignore_net=False, gap_nudge=True, linear=True, allow_single=False)
                elif mode == "aks_compute_only":
                    k1 = choose_split_exact(p1, p2, ts, kb_list1, kb_list2, ignore_net=True, gap_nudge=False, linear=False, allow_single=True)
                elif mode == "aks_adaptive_no_comp":
                    k1 = choose_split_exact(p1, p2, ts, kb_list1, kb_list2, ignore_net=False, gap_nudge=True, linear=False, allow_single=True)
                elif mode == "aks_adaptive_no_gap":
                    k1 = choose_split_exact(p1, p2, ts, kb_list1, kb_list2, ignore_net=False, gap_nudge=False, linear=False, allow_single=True)
                else:  # aks_adaptive_prob or aks_adaptive_hybrid
                    k1 = choose_split_exact(p1, p2, ts, kb_list1, kb_list2, ignore_net=False, gap_nudge=True, linear=False, allow_single=True)

                k1 = max(0, min(n_actual, k1))
                k2 = n_actual - k1

                if k1 == n_actual or k2 == n_actual:
                    is_w1 = (k1 == n_actual)
                    url = WORKER_1_URL if is_w1 else WORKER_2_URL
                    jpegs = all_jpegs1 if is_w1 else all_jpegs2
                    r = send_vlm_batch(
                        url, jpegs, ts, item["question"], item["options_text"],
                        extract_evidence=False, skip_mcq=False,
                    )
                    t_agg = time.perf_counter()
                    pred, _ = margin_and_best(r["probs"])
                    agg_ms = (time.perf_counter() - t_agg) * 1000.0
                    agg_path = "single_w1" if is_w1 else "single_w2"
                    if mode not in ("uniform_single_worker", "aks_single_worker", "aks_edge_only"):
                        agg_path += "_admit_abstain"
                    w1_kb, w2_kb = (r["kb_sent"], 0.0) if is_w1 else (0.0, r["kb_sent"])
                    w1_t, w1_c = (r["transfer_ms"], r["worker_compute_ms"]) if is_w1 else (0.0, 0.0)
                    w2_t, w2_c = (0.0, 0.0) if is_w1 else (r["transfer_ms"], r["worker_compute_ms"])
                    e2e_ms = r["total_ms"] + agg_ms
                    gap_ms = r["total_ms"]
                else:
                    ts1, ts2 = ts[:k1], ts[k1:]
                    jpegs1, jpegs2 = all_jpegs1[:k1], all_jpegs2[k1:]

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
            "aks_edge_only",
            "aks_naive_8_8",
            "aks_linear_1pt",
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
    parser.add_argument("--bw_tag", type=str, default="edge_cloud_5mbps")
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
