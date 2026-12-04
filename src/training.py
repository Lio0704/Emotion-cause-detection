"""Training entry point for every model in the project.

Usage (from the project root)::

    python -m src.training --task baselines                 # CPU, ~1 min
    python -m src.training --task emotion                   # pipeline step 1
    python -m src.training --task cause                     # pipeline step 2
    python -m src.training --task joint                     # joint model
    python -m src.training --task cause --set use_context=false --set run_name=abl_no_context

Each run writes ``outputs/<run_name>_<task>/`` containing the best checkpoint
(chosen on the validation set), test predictions and ``metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from models.advanced import MODEL_CLASSES, compute_loss
from models.utils import get_device, load_config, set_seed
from src import evaluation as ev
from src.preprocessing import (EMOTION2ID, EMOTIONS, build_emotion_examples,
                               build_pair_examples, format_pair_input, gold_pairs,
                               load_dialogues)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def make_examples(cfg: Dict[str, Any], split: str, task: str) -> List[Dict[str, Any]]:
    """Build model-ready examples (``text_a``, ``text_b``, labels, metadata)."""
    dialogues = load_dialogues(Path(cfg["raw_dir"]) / f"dailydialog_{split}.json")
    if task == "emotion":
        ctx_window = cfg["emotion_context_window"] if cfg["use_context"] else 0
        return [{"text_a": e["text"], "text_b": e["context"] or None,
                 "emotion_label": e["label"], "meta": e}
                for e in build_emotion_examples(dialogues, ctx_window)]
    pairs = build_pair_examples(dialogues, cfg["pair_context_window"],
                                all_targets=(task == "joint"))
    out = []
    for p in pairs:
        # The joint model must not see the emotion: it predicts it.
        use_emo = cfg["use_emotion"] and task == "cause"
        a, b = format_pair_input(p, use_emotion=use_emo, use_context=cfg["use_context"])
        out.append({"text_a": a, "text_b": b, "cause_label": p.label,
                    "emotion_label": EMOTION2ID[p.emotion], "meta": asdict(p)})
    return out


class Collator:
    """Tokenise a list of examples into a padded batch."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_length: int) -> None:
        self.tok = tokenizer
        self.max_length = max_length

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        a = [b["text_a"] for b in batch]
        bs = [b["text_b"] for b in batch]
        has_b = any(x is not None for x in bs)
        # "longest_first" trims whichever segment is longer, token by token.
        # ("only_second" crashes when segment A alone exceeds max_length, e.g.
        # a very long utterance whose context is empty.)
        enc = self.tok(a, [x or "" for x in bs] if has_b else None,
                       truncation="longest_first",
                       max_length=self.max_length, padding=True, return_tensors="pt")
        out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        for key in ("cause_label", "emotion_label"):
            if key in batch[0]:
                out[key] = torch.tensor([b[key] for b in batch], dtype=torch.long)
        return out


# --------------------------------------------------------------------------- #
# Train / predict
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(model: torch.nn.Module, examples: Sequence[Dict[str, Any]],
            collator: Collator, batch_size: int = 64) -> Dict[str, np.ndarray]:
    """Return softmax probabilities for every head of the model."""
    device = next(model.parameters()).device
    model.eval()
    probs: Dict[str, List[np.ndarray]] = {}
    loader = DataLoader(list(examples), batch_size=batch_size, collate_fn=collator)
    for batch in loader:
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        for k, logits in out.items():
            probs.setdefault(k.replace("_logits", ""), []).append(
                torch.softmax(logits.float(), -1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in probs.items()}


def score(task: str, examples: Sequence[Dict[str, Any]], probs: Dict[str, np.ndarray],
          threshold: float = 0.5) -> Dict[str, float]:
    """Compute the metrics relevant for ``task`` on a set of examples."""
    res: Dict[str, float] = {}
    if "emotion" in probs:
        if task == "joint":  # emotion is read from the self pair only
            idx = [i for i, e in enumerate(examples) if e["meta"]["distance"] == 0]
        else:
            idx = list(range(len(examples)))
        res.update(ev.emotion_metrics([examples[i]["emotion_label"] for i in idx],
                                      probs["emotion"][idx].argmax(1)))
    if "cause" in probs:
        # Cause metrics are computed on gold non-neutral targets only, so that
        # pipeline and joint models are compared on exactly the same pairs.
        idx = [i for i, e in enumerate(examples) if e["meta"]["emotion"] != "neutral"]
        y = [examples[i]["cause_label"] for i in idx]
        pred = (probs["cause"][idx, 1] >= threshold).astype(int)
        res.update(ev.cause_metrics(y, pred))
        res.update(ev.cause_f1_by_distance(y, pred, [examples[i]["meta"]["distance"]
                                                     for i in idx]))
    return res


def selection_score(task: str, metrics: Dict[str, float]) -> float:
    """Validation number used to keep the best epoch."""
    return {"emotion": metrics.get("emotion_wF1_no_neutral", 0.0),
            "cause": metrics.get("cause_F1", 0.0)}.get(
        task, metrics.get("cause_F1", 0.0) + metrics.get("emotion_wF1_no_neutral", 0.0))


def train(cfg: Dict[str, Any], task: str) -> Dict[str, float]:
    """Train ``task`` model, keep best epoch on validation, evaluate on test."""
    set_seed(cfg["seed"])
    device = get_device()
    run_dir = Path(cfg["out_dir"]) / f"{cfg['run_name']}_{task}"
    run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    collator = Collator(tokenizer, cfg["max_length"])
    train_ex = make_examples(cfg, "train", task)
    if cfg.get("max_train_examples"):
        rng = np.random.default_rng(cfg["seed"])
        keep = rng.choice(len(train_ex), cfg["max_train_examples"], replace=False)
        train_ex = [train_ex[i] for i in keep]
    valid_ex, test_ex = make_examples(cfg, "valid", task), make_examples(cfg, "test", task)
    print(f"[{task}] train={len(train_ex)} valid={len(valid_ex)} test={len(test_ex)} "
          f"device={device}")

    model = MODEL_CLASSES[task](cfg["model_name"], cfg["dropout"]).to(device)
    loader = DataLoader(train_ex, batch_size=cfg["batch_size"], shuffle=True,
                        collate_fn=collator)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    total = len(loader) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    use_amp = cfg["fp16"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cw = torch.tensor([1.0, cfg["cause_pos_weight"]], device=device)

    best, history = -1.0, []
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(tqdm(loader, desc=f"epoch {epoch}"), start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(batch["input_ids"], batch["attention_mask"])
                loss = compute_loss(out, batch, cfg["emotion_loss_weight"], cw)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        val = score(task, valid_ex, predict(model, valid_ex, collator, cfg["eval_batch_size"]),
                    cfg["threshold"])
        sel = selection_score(task, val)
        history.append({"epoch": epoch, "train_loss": running / len(loader), **val})
        print(f"epoch {epoch}: loss={running / len(loader):.4f} val_select={sel:.4f}")
        if sel > best:
            best = sel
            save_checkpoint(model, tokenizer, cfg, task, run_dir)

    # Reload the best epoch and evaluate on the test set.
    model = load_checkpoint(run_dir, device)[0]
    test_probs = predict(model, test_ex, collator, cfg["eval_batch_size"])
    metrics = score(task, test_ex, test_probs, cfg["threshold"])
    metrics["train_minutes"] = (time.time() - start) / 60
    save_predictions(run_dir / "test_predictions.jsonl", test_ex, test_probs)
    # Validation predictions are kept for threshold tuning (never tune on test!).
    save_predictions(run_dir / "valid_predictions.jsonl", valid_ex,
                     predict(model, valid_ex, collator, cfg["eval_batch_size"]))
    (run_dir / "metrics.json").write_text(json.dumps(
        {"test": metrics, "history": history, "config": cfg}, indent=2))
    print(f"[{task}] TEST\n{ev.summarize(metrics)}")
    return metrics


# --------------------------------------------------------------------------- #
# Checkpoints / outputs
# --------------------------------------------------------------------------- #
def save_checkpoint(model: torch.nn.Module, tokenizer: PreTrainedTokenizerBase,
                    cfg: Dict[str, Any], task: str, run_dir: Path) -> None:
    """Save weights, encoder config and tokenizer so the model loads offline."""
    model.encoder.config.save_pretrained(run_dir / "encoder")
    tokenizer.save_pretrained(run_dir / "encoder")
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "run_config.json").write_text(json.dumps({**cfg, "task": task}, indent=2))


def load_checkpoint(run_dir: str | Path, device: torch.device | None = None):
    """Load a saved model. Returns ``(model, tokenizer, cfg)``."""
    from transformers import AutoConfig, AutoModel
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "run_config.json").read_text())
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(run_dir / "encoder"))
    model = MODEL_CLASSES[cfg["task"]](encoder, cfg["dropout"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    model.to(device or get_device()).eval()
    tokenizer = AutoTokenizer.from_pretrained(run_dir / "encoder")
    return model, tokenizer, cfg


def save_predictions(path: Path, examples: Sequence[Dict[str, Any]],
                     probs: Dict[str, np.ndarray]) -> None:
    """One json line per example: metadata, gold labels and probabilities."""
    with open(path, "w", encoding="utf-8") as f:
        for i, e in enumerate(examples):
            row = {**e["meta"], "emotion_label": e.get("emotion_label"),
                   "cause_label": e.get("cause_label")}
            if "emotion" in probs:
                row["emotion_pred"] = EMOTIONS[int(probs["emotion"][i].argmax())]
                row["emotion_probs"] = probs["emotion"][i].round(4).tolist()
            if "cause" in probs:
                row["cause_prob"] = float(probs["cause"][i, 1])
            f.write(json.dumps(row) + "\n")


# --------------------------------------------------------------------------- #
# Baselines (no GPU needed)
# --------------------------------------------------------------------------- #
def run_baselines(cfg: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Train and evaluate the position and TF-IDF baselines, incl. end-to-end pair F1."""
    from models.baseline import PositionBaseline, TfidfCauseClassifier, TfidfEmotionClassifier

    set_seed(cfg["seed"])
    raw = Path(cfg["raw_dir"])
    dl = {s: load_dialogues(raw / f"dailydialog_{s}.json") for s in ("train", "valid", "test")}
    w = cfg["pair_context_window"]
    pairs = {s: build_pair_examples(d, w) for s, d in dl.items()}
    utts = {s: build_emotion_examples(d, 0) for s, d in dl.items()}
    gold = gold_pairs(dl["test"])
    results: Dict[str, Dict[str, float]] = {}

    # Emotion: TF-IDF + LR
    emo = TfidfEmotionClassifier(seed=cfg["seed"]).fit(
        [u["text"] for u in utts["train"]], [u["label"] for u in utts["train"]])
    emo_pred = emo.predict([u["text"] for u in utts["test"]])
    pred_emotions = {(u["dialog_id"], u["turn"]): EMOTIONS[p]
                     for u, p in zip(utts["test"], emo_pred)}
    emo_metrics = ev.emotion_metrics([u["label"] for u in utts["test"]], emo_pred)

    # Pairs built from PREDICTED emotions, for end-to-end pair extraction
    pred_pairs_input = build_pair_examples(dl["test"], w, emotions_override=pred_emotions)

    def pair_set(ps, preds) -> set:
        return {(p.dialog_id, p.target_turn, p.emotion, p.cand_turn)
                for p, y in zip(ps, preds) if y == 1}

    y_test = [p.label for p in pairs["test"]]
    dist = [p.distance for p in pairs["test"]]

    pos = PositionBaseline().fit(pairs["valid"])
    pred = pos.predict(pairs["test"])
    results["position_baseline"] = {
        "k": pos.k, **emo_metrics, **ev.cause_metrics(y_test, pred),
        **ev.cause_f1_by_distance(y_test, pred, dist),
        **ev.pair_metrics(pair_set(pred_pairs_input, pos.predict(pred_pairs_input)), gold)}

    tf = TfidfCauseClassifier(seed=cfg["seed"]).fit(pairs["train"])
    pred_tf = tf.predict(pairs["test"])
    results["tfidf_lr"] = {
        **emo_metrics, **ev.cause_metrics(y_test, pred_tf),
        **ev.cause_f1_by_distance(y_test, pred_tf, dist),
        **ev.pair_metrics(pair_set(pred_pairs_input, tf.predict(pred_pairs_input)), gold)}

    results["significance_tfidf_vs_position"] = ev.paired_bootstrap(y_test, pred_tf, pred)

    out = Path(cfg["out_dir"]) / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    with open(out / "test_predictions_tfidf.jsonl", "w", encoding="utf-8") as f:
        for p, y in zip(pairs["test"], tf.predict_proba(pairs["test"])):
            f.write(json.dumps({**asdict(p), "cause_prob": float(y)}) + "\n")
    for name, r in results.items():
        print(f"== {name}\n{ev.summarize(r)}")
    return results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_value(v: str) -> Any:
    """Turn a ``--set key=value`` string into bool / int / float / str / None."""
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True,
                        choices=["baselines", "emotion", "cause", "joint"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value (repeatable)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            parser.error(f"unknown config key: {k}")
        cfg[k] = _parse_value(v)
    if args.task == "baselines":
        run_baselines(cfg)
    else:
        train(cfg, args.task)


if __name__ == "__main__":
    main()
