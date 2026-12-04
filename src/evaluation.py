"""Evaluation metrics for emotion detection, cause detection and pair extraction.

Metrics (as required by the project brief):

* Emotion F1 - weighted F1 over the *non-neutral* classes (standard in RECCON /
  ECPE work, since "neutral" dominates and has no cause), plus macro F1.
* Cause F1 - binary F1 of the positive (cause) class over candidate pairs.
* Pair F1 - end-to-end F1 over (dialog, target turn, emotion, cause turn)
  tuples: a predicted pair counts only if the emotion AND the cause are right.
* Position-weighted metrics - cause F1 broken down by distance between the
  target and the cause (0 = self, 1, 2, 3+), and a distance-weighted F1 that
  gives more weight to long-distance causes (harder cases).
* Paired bootstrap test for significance between two systems.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Set, Tuple

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.preprocessing import EMOTIONS

NEUTRAL_ID = EMOTIONS.index("neutral")


def emotion_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Weighted F1 without neutral, macro F1 (all classes) and accuracy."""
    labels_no_neutral = [i for i in range(len(EMOTIONS)) if i != NEUTRAL_ID]
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "emotion_wF1_no_neutral": float(f1_score(y_true, y_pred, labels=labels_no_neutral,
                                                 average="weighted", zero_division=0)),
        "emotion_macroF1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "emotion_acc": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
    }


def cause_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Precision / recall / F1 of the positive (cause) class."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary",
                                                 zero_division=0)
    return {"cause_P": float(p), "cause_R": float(r), "cause_F1": float(f)}


def pair_metrics(pred: Set[Tuple], gold: Set[Tuple]) -> Dict[str, float]:
    """Set-based P/R/F1 for emotion-cause pairs."""
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"pair_P": p, "pair_R": r, "pair_F1": f}


def distance_bucket(d: int) -> str:
    """Bucket a target-cause distance: '0', '1', '2', '3+'."""
    return str(d) if d < 3 else "3+"


def cause_f1_by_distance(y_true: Sequence[int], y_pred: Sequence[int],
                         distances: Sequence[int]) -> Dict[str, float]:
    """Cause F1 per distance bucket plus a distance-weighted average.

    The weighted score uses weight ``1 + bucket_index`` so far-away causes
    (which models usually miss) count more.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    buckets = np.asarray([distance_bucket(d) for d in distances])
    out: Dict[str, float] = {}
    weighted, total_w = 0.0, 0.0
    for w, b in enumerate(["0", "1", "2", "3+"], start=1):
        m = buckets == b
        if m.sum() == 0:
            continue
        f = f1_score(y_true[m], y_pred[m], zero_division=0)
        out[f"cause_F1_d{b}"] = float(f)
        weighted += w * f
        total_w += w
    out["cause_F1_pos_weighted"] = weighted / total_w if total_w else 0.0
    return out


def paired_bootstrap(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int],
                     metric: Callable[[np.ndarray, np.ndarray], float] | None = None,
                     n_samples: int = 1000, seed: int = 42) -> Dict[str, float]:
    """Paired bootstrap: is system A better than system B?

    Resamples examples with replacement and counts how often A does NOT beat
    B. That fraction is an (approximate) one-sided p-value. Also returns a
    95% confidence interval for the difference A - B.
    """
    if metric is None:
        def metric(t: np.ndarray, p: np.ndarray) -> float:
            return float(f1_score(t, p, zero_division=0))
    rng = np.random.default_rng(seed)
    t, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(t)
    diffs = np.empty(n_samples)
    for i in range(n_samples):
        idx = rng.integers(0, n, n)
        diffs[i] = metric(t[idx], a[idx]) - metric(t[idx], b[idx])
    return {
        "delta": float(metric(t, a) - metric(t, b)),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
        "p_value": float((diffs <= 0).mean()),
    }


def tag_pair_error(pair: dict, pred: int) -> List[str]:
    """Automatic tags to help categorise a wrong pair prediction.

    These are *starting points* for the manual error analysis (the report
    needs 100+ categorised errors): the final category should be checked by
    reading the example.
    """
    tags = ["false_positive" if pred == 1 else "false_negative",
            f"dist_{distance_bucket(pair['distance'])}",
            "self_cause" if pair["distance"] == 0 else
            ("same_speaker" if pair["same_speaker"] else "other_speaker"),
            f"emo_{pair['emotion']}"]
    if len(pair["cand_text"].split()) <= 3:
        tags.append("short_candidate")
    return tags


def summarize(results: Dict[str, float]) -> str:
    """Pretty one-metric-per-line string."""
    return "\n".join(f"  {k:<26}{v:.4f}" for k, v in results.items())
