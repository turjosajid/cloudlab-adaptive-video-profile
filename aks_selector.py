import numpy as np


def aks_select_frames(
    scores: np.ndarray,
    num_frames: int = 16,
    max_depth: int = 3,
    s_thr: float = 0.20,
) -> list[int]:
    """
    Adaptive Keyframe Sampling (AKS, CVPR 2025) recursive judge-and-split selector.

    Args:
        scores: 1D array of query-frame relevance scores (e.g., CLIP cosine similarities).
        num_frames: Total keyframe budget M to select (e.g., 16).
        max_depth: Maximum binary split recursion depth L (controls max temporal bins = 2^L).
        s_thr: Judge threshold on (mean_top - mean_all) after [0, 1] normalization.
               Lower s_thr -> behaves more like Top-K; higher s_thr -> behaves more like Uniform bins.

    Returns:
        Chronologically sorted list of selected frame indices.
    """
    n = len(scores)
    if n == 0 or num_frames <= 0:
        return []
    if n <= num_frames:
        return list(range(n))

    # Min-max normalize scores to [0, 1] so s_thr stays consistent across queries
    s_min, s_max = float(np.min(scores)), float(np.max(scores))
    if s_max - s_min < 1e-8:
        return np.linspace(0, n - 1, num_frames, dtype=int).tolist()
    norm_scores = (scores - s_min) / (s_max - s_min)

    def _recurse(start: int, end: int, budget: int, depth: int) -> list[int]:
        seg = norm_scores[start:end]
        seg_len = len(seg)
        if budget <= 0 or seg_len == 0:
            return []
        if seg_len <= budget:
            return list(range(start, end))

        # Base case: reached max recursion depth or only 1 frame left to pick
        if depth >= max_depth or budget == 1:
            top_local = np.argsort(seg)[-budget:]
            return [start + int(i) for i in top_local]

        # Judge step: check whether top-`budget` frames strongly stand out in this segment
        top_local = np.argsort(seg)[-budget:]
        mean_top = float(np.mean(seg[top_local]))
        mean_all = float(np.mean(seg))

        if (mean_top - mean_all) >= s_thr:
            return [start + int(i) for i in top_local]

        # Split step: divide segment in half and split budget proportionally
        mid = start + seg_len // 2
        left_budget = budget // 2
        right_budget = budget - left_budget

        left_idx = _recurse(start, mid, left_budget, depth + 1)
        right_idx = _recurse(mid, end, right_budget, depth + 1)
        return left_idx + right_idx

    selected = _recurse(0, n, num_frames, depth=0)
    return sorted(selected)