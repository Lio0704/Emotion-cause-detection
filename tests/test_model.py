"""Unit tests for preprocessing, model forward pass and evaluation metrics.

Run with ``pytest -q`` from the project root. No internet or GPU needed: the
model tests use a tiny randomly initialised BERT built in memory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.advanced import (CauseClassifier, EmotionClassifier,  # noqa: E402
                             JointEmotionCauseModel, compute_loss)
from models.baseline import PositionBaseline  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.inference import dialogue_from_lines, predicted_pairs  # noqa: E402
from src.preprocessing import (EMOTIONS, Dialogue, Utterance,  # noqa: E402
                               build_emotion_examples, build_pair_examples,
                               format_pair_input, gold_pairs, load_dialogues,
                               normalize_emotion)


# ----------------------------------------------------------------- fixtures --
@pytest.fixture
def dialogue() -> Dialogue:
    """A 3-turn toy dialogue: turn 3 is angry because of turn 2."""
    return Dialogue("d1", [
        Utterance(1, "A", "Hi there .", "neutral"),
        Utterance(2, "B", "I broke your phone .", "sadness", [2]),
        Utterance(3, "A", "You did what ?", "anger", [2]),
    ])


@pytest.fixture
def tiny_encoder() -> BertModel:
    torch.manual_seed(0)
    return BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=32))


# ------------------------------------------------------------ preprocessing --
def test_normalize_emotion_aliases() -> None:
    assert normalize_emotion("Happy") == "happiness"
    assert normalize_emotion("happines") == "happiness"
    assert normalize_emotion("sad") == "sadness"
    with pytest.raises(ValueError):
        normalize_emotion("bored")


def test_pairs_only_for_non_neutral_targets(dialogue: Dialogue) -> None:
    pairs = build_pair_examples([dialogue])
    # target 2 -> candidates 1,2 ; target 3 -> candidates 1,2,3
    assert [(p.target_turn, p.cand_turn) for p in pairs] == [(2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
    assert [p.label for p in pairs] == [0, 1, 0, 1, 0]
    assert pairs[2].distance == 2 and pairs[2].same_speaker is True


def test_all_targets_adds_neutral_self_pair(dialogue: Dialogue) -> None:
    pairs = build_pair_examples([dialogue], all_targets=True)
    neutral = [p for p in pairs if p.emotion == "neutral"]
    assert len(neutral) == 1 and neutral[0].distance == 0 and neutral[0].label == 0


def test_emotion_override_changes_targets(dialogue: Dialogue) -> None:
    override = {("d1", 1): "happiness", ("d1", 2): "neutral", ("d1", 3): "neutral"}
    pairs = build_pair_examples([dialogue], emotions_override=override)
    assert {p.target_turn for p in pairs} == {1}


def test_format_pair_input_ablations(dialogue: Dialogue) -> None:
    p = build_pair_examples([dialogue], window=2)[-1]
    a, b = format_pair_input(p, use_emotion=True, use_context=True)
    assert a.startswith("anger:") and "</s>" in b
    a, b = format_pair_input(p, use_emotion=False, use_context=False)
    assert a == p.target_text and b == p.cand_text


def test_emotion_examples_context_excludes_utterance(dialogue: Dialogue) -> None:
    ex = build_emotion_examples([dialogue], window=3)
    assert ex[0]["context"] == ""
    assert "You did what" not in ex[2]["context"] and "broke" in ex[2]["context"]


def test_real_data_loads() -> None:
    d = load_dialogues(ROOT / "data/raw/dailydialog_valid.json")
    assert len(d) == 47
    assert all(u.emotion in EMOTIONS for x in d for u in x.utterances)
    assert all(1 <= c <= u.turn for x in d for u in x.utterances for c in u.causes)


def test_dialogue_from_lines() -> None:
    d = dialogue_from_lines(["A: hello", "", "no speaker here"])
    assert [u.speaker for u in d.utterances] == ["A", "?"]
    with pytest.raises(ValueError):
        dialogue_from_lines(["   "])


# -------------------------------------------------------------------- models --
@pytest.mark.parametrize("cls,keys", [
    (EmotionClassifier, {"emotion_logits"}),
    (CauseClassifier, {"cause_logits"}),
    (JointEmotionCauseModel, {"emotion_logits", "cause_logits"}),
])
def test_forward_shapes_and_backward(cls, keys, tiny_encoder) -> None:
    model = cls(tiny_encoder)
    ids = torch.randint(0, 50, (4, 10))
    mask = torch.ones_like(ids)
    out = model(ids, mask)
    assert set(out) == keys
    if "emotion_logits" in out:
        assert out["emotion_logits"].shape == (4, len(EMOTIONS))
    if "cause_logits" in out:
        assert out["cause_logits"].shape == (4, 2)
    batch = {"cause_label": torch.tensor([0, 1, 0, 1]), "emotion_label": torch.tensor([0, 1, 2, 3])}
    loss = compute_loss(out, batch)
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0


def test_emotion_weight_zero_removes_emotion_loss(tiny_encoder) -> None:
    model = JointEmotionCauseModel(tiny_encoder).eval()
    ids = torch.randint(0, 50, (2, 6))
    out = model(ids, torch.ones_like(ids))
    batch = {"cause_label": torch.tensor([0, 1]), "emotion_label": torch.tensor([0, 1])}
    only_cause = torch.nn.functional.cross_entropy(out["cause_logits"], batch["cause_label"])
    assert torch.allclose(compute_loss(out, batch, emotion_weight=0.0), only_cause)


def test_collator_handles_long_first_segment(tmp_path) -> None:
    """Regression test: a long utterance with an empty context must not crash."""
    from transformers import BertTokenizerFast
    from src.training import Collator
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "word", "hi"]))
    tok = BertTokenizerFast(vocab_file=str(vocab))
    batch = [{"text_a": "word " * 40, "text_b": None, "emotion_label": 0},
             {"text_a": "hi", "text_b": "hi " * 40, "emotion_label": 1}]
    out = Collator(tok, max_length=16)(batch)
    assert out["input_ids"].shape == (2, 16)


# ------------------------------------------------------------------- metrics --
def test_pair_metrics() -> None:
    gold = {("d", 2, "anger", 1), ("d", 3, "joy", 3)}
    pred = {("d", 2, "anger", 1), ("d", 3, "sadness", 3)}  # wrong emotion -> not a match
    m = ev.pair_metrics(pred, gold)
    assert m["pair_P"] == 0.5 and m["pair_R"] == 0.5 and m["pair_F1"] == 0.5
    assert ev.pair_metrics(set(), gold)["pair_F1"] == 0.0


def test_emotion_metrics_ignore_neutral_in_weighted_f1() -> None:
    n, h = EMOTIONS.index("neutral"), EMOTIONS.index("happiness")
    m = ev.emotion_metrics([n, h, h], [h, h, h])  # neutral error does not affect wF1
    assert m["emotion_wF1_no_neutral"] < 1.0  # precision of 'happiness' drops
    m2 = ev.emotion_metrics([h, h], [h, h])
    assert m2["emotion_wF1_no_neutral"] == 1.0 and m2["emotion_acc"] == 1.0


def test_distance_metrics_and_bootstrap() -> None:
    y = [1, 0, 1, 1, 0, 1]
    p = [1, 0, 0, 1, 0, 1]
    r = ev.cause_f1_by_distance(y, p, [0, 0, 1, 2, 3, 5])
    assert r["cause_F1_d0"] == 1.0 and r["cause_F1_d1"] == 0.0
    assert 0 <= r["cause_F1_pos_weighted"] <= 1
    b = ev.paired_bootstrap(y, y, p, n_samples=200)
    assert b["delta"] > 0 and b["ci95_low"] <= b["delta"] <= b["ci95_high"] + 1e-9


def test_position_baseline_and_gold_pairs(dialogue: Dialogue) -> None:
    pairs = build_pair_examples([dialogue])
    assert PositionBaseline(k=1).predict(pairs) == [1, 1, 0, 1, 1]
    assert gold_pairs([dialogue]) == {("d1", 2, "sadness", 2), ("d1", 3, "anger", 2)}
    pred = {("d1", 3): {"emotion": "anger", "causes": [2]},
            ("d1", 1): {"emotion": "neutral", "causes": [1]}}
    assert predicted_pairs(pred) == {("d1", 3, "anger", 2)}
    assert np.isclose(ev.pair_metrics(predicted_pairs(pred), gold_pairs([dialogue]))["pair_P"], 1.0)
