"""Preprocessing for RECCON (DailyDialog part) emotion-cause data.

The raw RECCON files are JSON dicts: ``{dialog_id: [[utterance, ...]]}``. Each
utterance has a ``turn`` (1-based), ``speaker``, ``utterance``, ``emotion`` and,
for non-neutral utterances, ``expanded emotion cause evidence`` (list of turn
numbers that cause the emotion, or ``"b"`` when the cause is not in the
conversation).

We turn this into two kinds of examples:

* **Emotion examples** - one per utterance, label = emotion (7 classes).
* **Pair examples** - for each non-neutral *target* utterance at turn ``t``,
  every *candidate* turn ``c`` with ``1 <= c <= t`` is a pair; label = 1 if
  ``c`` is in the target's cause evidence. This is RECCON "subtask 2"
  (causal emotion entailment), built directly from the original annotation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Canonical label set. Order matters: index = class id.
EMOTIONS: List[str] = [
    "neutral", "happiness", "surprise", "anger", "sadness", "disgust", "fear",
]
EMOTION2ID: Dict[str, int] = {e: i for i, e in enumerate(EMOTIONS)}

# The raw data contains a few typos / synonyms; map them onto the 7 labels.
_EMOTION_ALIASES: Dict[str, str] = {
    "happy": "happiness", "happines": "happiness", "excited": "happiness",
    "sad": "sadness", "surprised": "surprise", "angry": "anger",
}


def normalize_emotion(label: str) -> str:
    """Map a raw emotion string onto one of :data:`EMOTIONS`.

    Raises:
        ValueError: if the label is unknown even after alias mapping.
    """
    label = label.strip().lower()
    label = _EMOTION_ALIASES.get(label, label)
    if label not in EMOTION2ID:
        raise ValueError(f"Unknown emotion label: {label!r}")
    return label


@dataclass
class Utterance:
    """One turn of a dialogue."""

    turn: int
    speaker: str
    text: str
    emotion: str
    causes: List[int] = field(default_factory=list)  # turn numbers, 1-based


@dataclass
class Dialogue:
    """A conversation with an id and its ordered utterances."""

    dialog_id: str
    utterances: List[Utterance]


def load_dialogues(path: str | Path) -> List[Dialogue]:
    """Load a raw RECCON JSON file into :class:`Dialogue` objects.

    Causes marked ``"b"`` (background, outside the conversation) and causes
    that point *after* the target turn are dropped: our candidate set only
    contains turns ``1..t``. This affects <0.1% of annotated causes apart from
    "b" (~5%); both are reported in the README.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    dialogues: List[Dialogue] = []
    for dialog_id, wrapped in raw.items():
        utts: List[Utterance] = []
        for u in wrapped[0]:
            turn = int(u["turn"])
            evidence = u.get("expanded emotion cause evidence", []) or []
            causes = sorted({e for e in evidence if isinstance(e, int) and 1 <= e <= turn})
            utts.append(Utterance(turn=turn, speaker=str(u["speaker"]),
                                  text=u["utterance"].strip(),
                                  emotion=normalize_emotion(u["emotion"]),
                                  causes=causes))
        dialogues.append(Dialogue(dialog_id=dialog_id, utterances=utts))
    return dialogues


def build_context(utts: List[Utterance], target_idx: int, window: int) -> str:
    """Concatenate the ``window`` turns before (and including) the target.

    ``window=0`` returns an empty string (the "no context" ablation).
    """
    if window <= 0:
        return ""
    start = max(0, target_idx - window + 1)
    return " ".join(f"{u.speaker}: {u.text}" for u in utts[start:target_idx + 1])


def build_emotion_examples(dialogues: Iterable[Dialogue], window: int = 3) -> List[dict]:
    """One example per utterance for emotion classification.

    ``text`` is the utterance itself, ``context`` the preceding turns (the
    utterance is NOT repeated in the context).
    """
    examples: List[dict] = []
    for d in dialogues:
        for i, u in enumerate(d.utterances):
            ctx = build_context(d.utterances, i - 1, window) if i > 0 else ""
            examples.append({
                "dialog_id": d.dialog_id, "turn": u.turn, "text": u.text,
                "context": ctx, "label": EMOTION2ID[u.emotion],
            })
    return examples


@dataclass
class PairExample:
    """A (target utterance, candidate cause utterance) pair."""

    dialog_id: str
    target_turn: int
    cand_turn: int
    target_text: str
    cand_text: str
    context: str
    emotion: str          # gold emotion of the target
    distance: int         # target_turn - cand_turn (0 = self-cause)
    same_speaker: bool
    label: int            # 1 if candidate is a cause


def build_pair_examples(dialogues: Iterable[Dialogue], window: int = 5,
                        emotions_override: Optional[Dict[Tuple[str, int], str]] = None,
                        all_targets: bool = False) -> List[PairExample]:
    """Build candidate pairs for every non-neutral target utterance.

    Args:
        dialogues: parsed dialogues.
        window: number of turns of context (ending at the target).
        emotions_override: optional ``{(dialog_id, turn): emotion}`` with
            *predicted* emotions. Used by the pipeline at test time: targets
            are then the utterances predicted as non-neutral, and the gold
            label is still taken from the annotation.
        all_targets: used by the joint model. Neutral utterances are kept as
            targets too, but only with their *self* pair (label 0), so the
            emotion head also learns the "neutral" class without doubling the
            number of pairs. The joint model reads its emotion prediction
            from the self pair.
    """
    pairs: List[PairExample] = []
    for d in dialogues:
        for i, tgt in enumerate(d.utterances):
            emo = tgt.emotion if emotions_override is None else \
                emotions_override[(d.dialog_id, tgt.turn)]
            if emo == "neutral" and not all_targets:
                continue
            ctx = build_context(d.utterances, i, window)
            candidates = [tgt] if emo == "neutral" else d.utterances[: i + 1]
            for cand in candidates:
                pairs.append(PairExample(
                    dialog_id=d.dialog_id, target_turn=tgt.turn, cand_turn=cand.turn,
                    target_text=tgt.text, cand_text=cand.text, context=ctx,
                    emotion=emo, distance=tgt.turn - cand.turn,
                    same_speaker=(tgt.speaker == cand.speaker),
                    label=int(cand.turn in tgt.causes),
                ))
    return pairs


def format_pair_input(p: PairExample, use_emotion: bool = True,
                      use_context: bool = True) -> Tuple[str, str]:
    """Turn a pair into the two text segments fed to a cross-encoder.

    Segment A: (emotion) + target utterance. Segment B: candidate + context.
    The two toggles implement two of our ablations.
    """
    a = f"{p.emotion}: {p.target_text}" if use_emotion else p.target_text
    b = p.cand_text
    if use_context and p.context:
        b = f"{b} </s> {p.context}"
    return a, b


def gold_pairs(dialogues: Iterable[Dialogue]) -> set:
    """Set of gold ``(dialog_id, target_turn, emotion, cause_turn)`` tuples."""
    out = set()
    for d in dialogues:
        for u in d.utterances:
            if u.emotion != "neutral":
                for c in u.causes:
                    out.add((d.dialog_id, u.turn, u.emotion, c))
    return out


def main(raw_dir: str = "data/raw", out_dir: str = "data/processed") -> None:
    """Write processed jsonl files and print dataset statistics."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "valid", "test"]:
        dialogues = load_dialogues(Path(raw_dir) / f"dailydialog_{split}.json")
        emo = build_emotion_examples(dialogues)
        pairs = build_pair_examples(dialogues)
        with open(out / f"emotion_{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in emo)
        with open(out / f"pairs_{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(asdict(p)) + "\n" for p in pairs)
        pos = sum(p.label for p in pairs)
        print(f"{split}: {len(dialogues)} dialogues, {len(emo)} utterances, "
              f"{len(pairs)} pairs ({pos} positive, {pos / max(len(pairs), 1):.1%})")


if __name__ == "__main__":
    main()
