import io
import os
import socket
import time
from typing import List

import psutil
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ALLOWED_CORES = len(os.sched_getaffinity(0))
torch.set_num_threads(ALLOWED_CORES)

MODEL_ID = os.environ.get("VLM_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

dtype_env = os.environ.get("VLM_DTYPE", "auto").lower()
if DEVICE == "cuda":
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    GPU_NAME = torch.cuda.get_device_name(0)
    if dtype_env == "fp32":
        DTYPE = torch.float32
    elif dtype_env == "fp16":
        DTYPE = torch.float16
    elif dtype_env == "bf16":
        DTYPE = torch.bfloat16
    else:
        # Ampere+ (A30 sm_80) -> bfloat16; Pascal (P100 sm_60) -> float16
        DTYPE = torch.bfloat16 if cc_major >= 8 else torch.float16
else:
    GPU_NAME = "cpu"
    DTYPE = torch.float32

print(f"Loading {MODEL_ID} on {DEVICE} ({GPU_NAME}, {DTYPE})...", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_ID)
if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
    processor.image_processor.do_image_splitting = False

model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=DTYPE).to(DEVICE)
model.eval()

LETTERS = ["A", "B", "C", "D", "E"]
LETTER_TOKEN_IDS = [
    processor.tokenizer.encode(letter, add_special_tokens=False)[-1]
    for letter in LETTERS
]
print(f"Option token IDs {dict(zip(LETTERS, LETTER_TOKEN_IDS))}", flush=True)

app = FastAPI()


def sync_device():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def prepare_inputs(pil_images: List[Image.Image], timestamps: List[str], prompt_text: str):
    content = [{"type": "text", "text": "You are inspecting selected frames from one segment of a longer video.\n"}]
    for img, ts in zip(pil_images, timestamps):
        content.append({"type": "text", "text": f"Frame at {ts}:"})
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": "\n" + prompt_text})

    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)

    moved = {}
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            moved[k] = v.to(device=DEVICE, dtype=DTYPE)
        else:
            moved[k] = v.to(device=DEVICE)
    return moved


# Warm up CUDA kernels on startup and catch FP16 NaN overflows immediately
if DEVICE == "cuda":
    print("Running 1-frame GPU warmup...", flush=True)
    dummy = Image.new("RGB", (384, 384), color=(128, 128, 128))
    warm_in = prepare_inputs([dummy], ["00:00"], "Reply with A.")
    with torch.inference_mode():
        warm_out = model(**warm_in)
        warm_logits = warm_out.logits[0, -1, LETTER_TOKEN_IDS].float()
    sync_device()
    if torch.isnan(warm_logits).any() or torch.isinf(warm_logits).any():
        raise RuntimeError(
            f"NaN/Inf logits during warmup on {GPU_NAME} ({DTYPE}). "
            f"Restart with VLM_DTYPE=fp32 (e.g., Qwen/Qwen3-VL-2B-Instruct) or SmolVLM2-2.2B."
        )
    del warm_in, warm_out, warm_logits
    torch.cuda.reset_peak_memory_stats()
    print("GPU warmup complete.", flush=True)


@app.get("/probe")
def probe():
    mem = psutil.virtual_memory()
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if DEVICE == "cuda" else 0.0
    )
    return {
        "hostname": socket.gethostname(),
        "model_id": MODEL_ID,
        "device": DEVICE,
        "gpu_name": GPU_NAME,
        "dtype": str(DTYPE),
        "allowed_cores": ALLOWED_CORES,
        "available_mem_gb": round(mem.available / (1024 ** 3), 2),
        "peak_vram_gb": peak_vram_gb,
    }


@app.post("/vlm_infer")
async def vlm_infer(
    frames: List[UploadFile] = File(...),
    timestamps: List[str] = Form(...),
    question: str = Form(...),
    options_text: str = Form(...),
    extract_evidence: bool = Form(False),
    skip_mcq: bool = Form(False),
):
    """Runs frozen VLM on a slice of frames. Supports single-pass MCQ, lazy evidence, or both."""
    # 1. Finish receiving all network bytes BEFORE starting the compute timer
    raw_frames = [await f.read() for f in frames]

    # 2. Synchronize and start compute timer before JPEG decoding and inference
    sync_device()
    t_start = time.perf_counter()

    pil_images = []
    for raw in raw_frames:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img.thumbnail((384, 384))
        pil_images.append(img)

    time_span = f"{timestamps[0]} - {timestamps[-1]}" if timestamps else "unknown"

    probs = {}
    if not skip_mcq:
        mcq_prompt = (
            f"Question: {question}\n"
            f"Options:\n{options_text}\n"
            f"E. Not enough visual evidence in these frames to answer.\n\n"
            f"Answer with ONLY a single letter (A, B, C, D, or E)."
        )
        mcq_inputs = prepare_inputs(pil_images, timestamps, mcq_prompt)
        with torch.inference_mode():
            outputs = model(**mcq_inputs)
            last_token_logits = outputs.logits[0, -1, LETTER_TOKEN_IDS].float()
            if torch.isnan(last_token_logits).any() or torch.isinf(last_token_logits).any():
                raise HTTPException(
                    status_code=500,
                    detail=f"NaN/Inf logits on {GPU_NAME} ({DTYPE})—use VLM_DTYPE=fp32 or a 2B model on P100.",
                )
            probs_tensor = torch.softmax(last_token_logits, dim=-1)
        sync_device()
        probs = {letter: round(float(p), 4) for letter, p in zip(LETTERS, probs_tensor)}
        del mcq_inputs, outputs, last_token_logits, probs_tensor
        t_p1 = (time.perf_counter() - t_start) * 1000.0
        print(f"[{socket.gethostname()}|{GPU_NAME}] Pass 1 ({len(pil_images)}f): {t_p1:.0f} ms", flush=True)

    evidence_text = ""
    if extract_evidence:
        t_ev_start = time.perf_counter()
        ev_prompt = (
            f"Question: {question}\n"
            f"In 1 short sentence, state ONLY the visual facts or counts you directly see "
            f"(include timestamps). If nothing relevant appears, reply: 'No relevant evidence visible.'"
        )
        ev_inputs = prepare_inputs(pil_images, timestamps, ev_prompt)
        with torch.inference_mode():
            gen_ids = model.generate(**ev_inputs, do_sample=False, max_new_tokens=20)
        sync_device()
        new_tokens = gen_ids[:, ev_inputs["input_ids"].shape[1]:]
        evidence_text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        del ev_inputs, gen_ids, new_tokens
        t_p2 = (time.perf_counter() - t_ev_start) * 1000.0
        print(f"[{socket.gethostname()}|{GPU_NAME}] Pass 2 ({len(pil_images)}f): {t_p2:.0f} ms", flush=True)

    sync_device()
    compute_ms = (time.perf_counter() - t_start) * 1000.0
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if DEVICE == "cuda" else 0.0
    )

    return {
        "hostname": socket.gethostname(),
        "gpu_name": GPU_NAME,
        "allowed_cores": ALLOWED_CORES,
        "frames_processed": len(pil_images),
        "time_span": time_span,
        "worker_compute_ms": round(compute_ms, 2),
        "peak_vram_gb": peak_vram_gb,
        "probs": probs,
        "evidence": evidence_text,
    }