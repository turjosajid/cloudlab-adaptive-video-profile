import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from aks_selector import aks_select_frames

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
CACHE_DIR = Path("/mydata/clip_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class ClipAksSelector:
    """Extracts/caches 1-FPS CLIP image features once per video and runs AKS per question."""

    def __init__(self, model_id: str = CLIP_MODEL_ID):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(len(os.sched_getaffinity(0)))
        print(f"Loading CLIP scorer ({model_id}) on {self.device}...")
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def get_video_features(self, video_id: str, video_path: str, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """Returns cached (timestamps_sec, normalized_clip_features) at 1 FPS."""
        cache_file = CACHE_DIR / f"{video_id}.npz"
        if cache_file.exists():
            data = np.load(cache_file)
            return data["timestamps"], data["features"]

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = max(1, int(total_frames / fps))

        pil_frames = []
        timestamps = []
        for sec in range(duration_sec):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frames.append(Image.fromarray(rgb))
            timestamps.append(float(sec))
        cap.release()

        all_feats = []
        with torch.no_grad():
            for i in range(0, len(pil_frames), batch_size):
                batch = pil_frames[i : i + batch_size]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                feats = self.model.get_image_features(**inputs)
                feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats
                feats = feats / feats.norm(dim=-1, keepdim=True)
                all_feats.append(feats.cpu().numpy())

        features_np = np.concatenate(all_feats, axis=0)
        timestamps_np = np.array(timestamps, dtype=np.float32)
        np.savez_compressed(cache_file, timestamps=timestamps_np, features=features_np)
        return timestamps_np, features_np

    def select_keyframes(
        self,
        video_id: str,
        video_path: str,
        question: str,
        num_frames: int = 16,
        max_depth: int = 3,
        s_thr: float = 0.20,
    ):
        """Scores 1-FPS frames against `question` and returns AKS-selected timestamps + scores."""
        timestamps, img_feats = self.get_video_features(video_id, video_path)

        with torch.no_grad():
            text_inputs = self.processor(
                text=[question], return_tensors="pt", truncation=True, max_length=77
            ).to(self.device)
            text_feat = self.model.get_text_features(**text_inputs)
            text_feat = text_feat.pooler_output if hasattr(text_feat, "pooler_output") else text_feat
            text_feat = (text_feat / text_feat.norm(dim=-1, keepdim=True)).cpu().numpy()[0]

        # Cosine similarity between the question and every 1-FPS frame
        scores = img_feats @ text_feat
        selected_idx = aks_select_frames(scores, num_frames=num_frames, max_depth=max_depth, s_thr=s_thr)

        selected_timestamps = [float(timestamps[i]) for i in selected_idx]
        selected_scores = [float(scores[i]) for i in selected_idx]
        return selected_timestamps, selected_scores