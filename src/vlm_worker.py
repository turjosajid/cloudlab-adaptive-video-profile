import io
import os
import socket
import time
from typing import List

import psutil
import torch
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# 1. Respect `taskset` CPU core limits cleanly inside PyTorch
ALLOWED_CORES = len(os.sched_getaffinity(0))
torch.set_num_threads(ALLOWED_CORES)

# 2. Choose model via environment variable (easy to swap without editing code!)
MODEL_ID = os.environ.get("VLM_MODEL_ID", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

print(f"Loading {MODEL_ID} on {DEVICE} ({DTYPE}) using {ALLOWED_CORES} CPU threads...")
processor = AutoProcessor.from_pretrained(MODEL_ID)
if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
    processor.image_processor.do_image_splitting = False
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=DTYPE).to(DEVICE)
model.eval()

# Pre-compute the exact vocabulary token IDs for options A, B, C, D, E
LETTERS = ["A", "B", "C", "D", "E"]
LETTER_TOKEN_IDS = [
    processor.tokenizer.encode(letter, add_special_tokens=False)[-1]
    for letter in LETTERS
]

app = FastAPI()


def prepare_inputs(pil_images: List[Image.Image], timestamps: List[str], prompt_text: str):
    """Packs multiple video frames, their timestamps, and a prompt into model tensors."""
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

    # Move tensors to CPU/GPU; cast only floating-point tensors (like pixel_values) to DTYPE
    moved = {}
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            moved[k] = v.to(device=DEVICE, dtype=DTYPE)
        else:
            moved[k] = v.to(device=DEVICE)
    return moved


@app.get("/probe")
def probe():
    mem = psutil.virtual_memory()
    return {
        "hostname": socket.gethostname(),
        "model_id": MODEL_ID,
        "device": DEVICE,
        "allowed_cores": ALLOWED_CORES,
        "available_mem_gb": round(mem.available / (1024 ** 3), 2),
    }


@app.post("/vlm_infer")
async def vlm_infer(
    frames: List[UploadFile] = File(...),
    timestamps: List[str] = Form(...),
    question: str = Form(...),
    options_text: str = Form(...),
    extract_evidence: bool = Form(True),
):
    """Runs the frozen VLM on a slice of frames and returns A-E probabilities + timestamped evidence."""
    # Read all incoming image bytes first so network upload time stays separate from compute time
    pil_images = []
    for f in frames:
        raw = await f.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        # Keep frame resolution modest on CPU so visual token count stays manageable
        img.thumbnail((384, 384))
        pil_images.append(img)

    time_span = f"{timestamps[0]} - {timestamps[-1]}" if timestamps else "unknown"

    t_start = time.perf_counter()

    # --- Pass 1: Single forward pass to extract A/B/C/D/E probabilities ---
    mcq_prompt = (
        f"Question: {question}\n"
        f"Options:\n{options_text}\n"
        f"E. Not enough visual evidence in these frames to answer.\n\n"
        f"Answer with ONLY a single letter (A, B, C, D, or E)."
    )
    mcq_inputs = prepare_inputs(pil_images, timestamps, mcq_prompt)
    with torch.no_grad():
        outputs = model(**mcq_inputs)
        last_token_logits = outputs.logits[0, -1, LETTER_TOKEN_IDS].float()
        probs_tensor = torch.softmax(last_token_logits, dim=-1)

    probs = {letter: round(float(p), 4) for letter, p in zip(LETTERS, probs_tensor)}

    # --- Pass 2 (Optional): Short timestamped visual evidence for Map-Reduce / Hybrid ---
    t_p1 = (time.perf_counter() - t_start) * 1000.0
    print(f"[{socket.gethostname()}] Pass 1 ({len(pil_images)} frames): {t_p1:.0f} ms", flush=True)

    evidence_text = ""
    if extract_evidence:
        ev_prompt = (
            f"Question: {question}\n"
            f"In 1 short sentence, state ONLY the visual facts or counts you directly see "
            f"(include timestamps). If nothing relevant appears, reply: 'No relevant evidence visible.'"
        )
        ev_inputs = prepare_inputs(pil_images, timestamps, ev_prompt)
        with torch.no_grad():
            gen_ids = model.generate(**ev_inputs, do_sample=False, max_new_tokens=20)
        new_tokens = gen_ids[:, ev_inputs["input_ids"].shape[1]:]
        evidence_text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        t_p2 = (time.perf_counter() - t_start) * 1000.0 - t_p1
        print(f"[{socket.gethostname()}] Pass 2 (generate): {t_p2:.0f} ms", flush=True)

    compute_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "hostname": socket.gethostname(),
        "allowed_cores": ALLOWED_CORES,
        "frames_processed": len(pil_images),
        "time_span": time_span,
        "worker_compute_ms": round(compute_ms, 2),
        "probs": probs,
        "evidence": evidence_text,
    }