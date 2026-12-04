"""Inference on new dialogues + end-to-end evaluation of emotion-cause pairs.

Three predictors share one interface, ``predict_dialogues(dialogues)``, which
returns ``{(dialog_id, turn): {"emotion", "emotion_probs", "causes"}}``:

* :class:`PipelinePredictor` - emotion model, then cause model.
* :class:`JointPredictor`    - one joint model (emotion from the self pair).
* :class:`BaselinePredictor` - TF-IDF + LR (no GPU, used as demo fallback).

CLI (end-to-end pair F1 on the test set, with a dialogue-level bootstrap)::

    python -m src.inference --pipeline outputs/default_emotion outputs/default_cause \
                            --joint outputs/default_joint
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src import evaluation as ev
from src.preprocessing import (EMOTIONS, Dialogue, PairExample, Utterance,
                               build_emotion_examples, build_pair_examples,
                               format_pair_input, gold_pairs, load_dialogues)

Prediction = Dict[Tuple[str, int], dict]


def dialogue_from_lines(lines: Sequence[str], dialog_id: str = "input") -> Dialogue:
    """Parse ``"A: text"`` lines (speaker prefix optional) into a Dialogue.

    Raises:
        ValueError: if there is no non-empty line.
    """
    utts: List[Utterance] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        speaker, text = ("?", line)
        if ":" in line[:20]:
            speaker, text = (s.strip() for s in line.split(":", 1))
        if not text:
            continue
        # The emotion here is a placeholder; it is never used as input.
        utts.append(Utterance(turn=len(utts) + 1, speaker=speaker or "?", text=text,
                              emotion="neutral"))
    if not utts:
        raise ValueError("The dialogue is empty: write one utterance per line.")
    return Dialogue(dialog_id=dialog_id, utterances=utts)


def _assemble(dialogues: Sequence[Dialogue], emo_probs: Dict[Tuple[str, int], np.ndarray],
              pairs: Sequence[PairExample], cause_probs: Sequence[float],
              threshold: float) -> Prediction:
    """Combine emotion and cause probabilities into the common output format."""
    out: Prediction = {}
    for d in dialogues:
        for u in d.utterances:
            p = emo_probs[(d.dialog_id, u.turn)]
            out[(d.dialog_id, u.turn)] = {"emotion": EMOTIONS[int(p.argmax())],
                                          "emotion_probs": p.tolist(), "causes": []}
    for p, prob in zip(pairs, cause_probs):
        entry = out[(p.dialog_id, p.target_turn)]
        entry.setdefault("cause_scores", []).append((p.cand_turn, float(prob)))
        if prob >= threshold:
            entry["causes"].append(p.cand_turn)
    return out


class _NeuralBase:
    """Helpers shared by the two transformer predictors."""

    threshold: float = 0.5

    @staticmethod
    def _run(model, tokenizer, cfg: dict, texts: List[Tuple[str, Optional[str]]]
             ) -> Dict[str, np.ndarray]:
        from src.training import Collator, predict  # local import: torch is heavy
        ex = [{"text_a": a, "text_b": b} for a, b in texts]
        return predict(model, ex, Collator(tokenizer, cfg["max_length"]),
                       cfg.get("eval_batch_size", 64))


class PipelinePredictor(_NeuralBase):
    """Emotion classifier followed by the cause classifier."""

    def __init__(self, emotion_dir: str | Path, cause_dir: str | Path) -> None:
        from src.training import load_checkpoint
        self.emo_model, self.emo_tok, self.emo_cfg = load_checkpoint(emotion_dir)
        self.cause_model, self.cause_tok, self.cause_cfg = load_checkpoint(cause_dir)
        self.threshold = self.cause_cfg["threshold"]
        self.models = [self.emo_model, self.cause_model]

    def predict_dialogues(self, dialogues: Sequence[Dialogue]) -> Prediction:
        c = self.emo_cfg
        window = c["emotion_context_window"] if c["use_context"] else 0
        emo_ex = build_emotion_examples(dialogues, window)
        probs = self._run(self.emo_model, self.emo_tok, c,
                          [(e["text"], e["context"] or None) for e in emo_ex])["emotion"]
        emo_probs = {(e["dialog_id"], e["turn"]): p for e, p in zip(emo_ex, probs)}
        pred_emo = {k: EMOTIONS[int(p.argmax())] for k, p in emo_probs.items()}

        c = self.cause_cfg
        pairs = build_pair_examples(dialogues, c["pair_context_window"],
                                    emotions_override=pred_emo)
        cause = self._run(self.cause_model, self.cause_tok, c,
                          [format_pair_input(p, c["use_emotion"], c["use_context"])
                           for p in pairs]).get("cause", np.zeros((0, 2)))
        return _assemble(dialogues, emo_probs, pairs, cause[:, 1], self.threshold)


class JointPredictor(_NeuralBase):
    """Single multi-task model: emotion from the self pair, then causes."""

    def __init__(self, joint_dir: str | Path) -> None:
        from src.training import load_checkpoint
        self.model, self.tok, self.cfg = load_checkpoint(joint_dir)
        self.threshold = self.cfg["threshold"]
        self.models = [self.model]

    def predict_dialogues(self, dialogues: Sequence[Dialogue]) -> Prediction:
        c = self.cfg
        # 1) self pairs for every utterance -> emotion. Marking every target
        #    "neutral" makes build_pair_examples emit only the self pair.
        all_neutral = {(d.dialog_id, u.turn): "neutral" for d in dialogues for u in d.utterances}
        selfs = build_pair_examples(dialogues, c["pair_context_window"],
                                    emotions_override=all_neutral, all_targets=True)
        probs = self._run(self.model, self.tok, c,
                          [format_pair_input(p, False, c["use_context"]) for p in selfs])
        emo_probs = {(p.dialog_id, p.target_turn): e for p, e in zip(selfs, probs["emotion"])}
        pred_emo = {k: EMOTIONS[int(p.argmax())] for k, p in emo_probs.items()}
        # 2) all candidate pairs of the predicted non-neutral utterances -> causes.
        pairs = build_pair_examples(dialogues, c["pair_context_window"],
                                    emotions_override=pred_emo)
        cause = self._run(self.model, self.tok, c,
                          [format_pair_input(p, False, c["use_context"]) for p in pairs]
                          ).get("cause", np.zeros((0, 2)))
        return _assemble(dialogues, emo_probs, pairs, cause[:, 1], self.threshold)


class BaselinePredictor:
    """TF-IDF + logistic regression, trained on the fly (~15 s on CPU)."""

    def __init__(self, raw_dir: str | Path = "data/raw", window: int = 5) -> None:
        from models.baseline import TfidfCauseClassifier, TfidfEmotionClassifier
        train = load_dialogues(Path(raw_dir) / "dailydialog_train.json")
        utts = build_emotion_examples(train, 0)
        self.emo = TfidfEmotionClassifier().fit([u["text"] for u in utts],
                                                [u["label"] for u in utts])
        self.cause = TfidfCauseClassifier().fit(build_pair_examples(train, window))
        self.window, self.threshold, self.models = window, 0.5, []

    def predict_dialogues(self, dialogues: Sequence[Dialogue]) -> Prediction:
        utts = build_emotion_examples(dialogues, 0)
        probs = self.emo.predict_proba([u["text"] for u in utts])
        emo_probs = {(u["dialog_id"], u["turn"]): p for u, p in zip(utts, probs)}
        pred_emo = {k: EMOTIONS[int(p.argmax())] for k, p in emo_probs.items()}
        pairs = build_pair_examples(dialogues, self.window, emotions_override=pred_emo)
        cause = self.cause.predict_proba(pairs) if pairs else []
        return _assemble(dialogues, emo_probs, pairs, cause, self.threshold)


# --------------------------------------------------------------------------- #
# End-to-end evaluation
# --------------------------------------------------------------------------- #
def predicted_pairs(pred: Prediction) -> set:
    """Turn predictions into ``(dialog_id, turn, emotion, cause_turn)`` tuples."""
    return {(d, t, v["emotion"], c) for (d, t), v in pred.items()
            if v["emotion"] != "neutral" for c in v["causes"]}


def bootstrap_pair_f1(pred_a: set, pred_b: set, gold: set, dialog_ids: Sequence[str],
                      n_samples: int = 1000, seed: int = 42) -> Dict[str, float]:
    """Dialogue-level paired bootstrap for the difference in pair F1 (A - B)."""
    rng = np.random.default_rng(seed)
    by_d = {d: ([x for x in pred_a if x[0] == d], [x for x in pred_b if x[0] == d],
                [x for x in gold if x[0] == d]) for d in dialog_ids}
    diffs = []
    for _ in range(n_samples):
        sample = rng.choice(dialog_ids, len(dialog_ids), replace=True)
        # Tag tuples with the draw index so repeated dialogues count twice.
        a = {(i, *x) for i, d in enumerate(sample) for x in by_d[d][0]}
        b = {(i, *x) for i, d in enumerate(sample) for x in by_d[d][1]}
        g = {(i, *x) for i, d in enumerate(sample) for x in by_d[d][2]}
        diffs.append(ev.pair_metrics(a, g)["pair_F1"] - ev.pair_metrics(b, g)["pair_F1"])
    diffs_arr = np.asarray(diffs)
    return {"delta": ev.pair_metrics(pred_a, gold)["pair_F1"] - ev.pair_metrics(pred_b, gold)["pair_F1"],
            "ci95_low": float(np.percentile(diffs_arr, 2.5)),
            "ci95_high": float(np.percentile(diffs_arr, 97.5)),
            "p_value": float((diffs_arr <= 0).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end emotion-cause pair evaluation")
    parser.add_argument("--raw_dir", default="data/raw")
    parser.add_argument("--pipeline", nargs=2, metavar=("EMOTION_DIR", "CAUSE_DIR"))
    parser.add_argument("--joint", metavar="JOINT_DIR")
    parser.add_argument("--out", default="outputs/end_to_end.json")
    args = parser.parse_args()

    test = load_dialogues(Path(args.raw_dir) / "dailydialog_test.json")
    gold = gold_pairs(test)
    systems = {"tfidf_baseline": BaselinePredictor(args.raw_dir)}
    if args.pipeline:
        systems["pipeline"] = PipelinePredictor(*args.pipeline)
    if args.joint:
        systems["joint"] = JointPredictor(args.joint)

    sets, results = {}, {}
    for name, predictor in systems.items():
        sets[name] = predicted_pairs(predictor.predict_dialogues(test))
        results[name] = ev.pair_metrics(sets[name], gold)
        print(f"== {name}\n{ev.summarize(results[name])}")
    ids = [d.dialog_id for d in test]
    if "pipeline" in sets and "joint" in sets:
        results["joint_vs_pipeline"] = bootstrap_pair_f1(sets["joint"], sets["pipeline"], gold, ids)
        print(f"== joint vs pipeline\n{ev.summarize(results['joint_vs_pipeline'])}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
