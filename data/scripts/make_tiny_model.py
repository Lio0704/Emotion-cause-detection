"""Create a tiny, randomly initialised BERT + tokenizer for offline smoke tests.

The real experiments use ``roberta-base`` from the HuggingFace hub. This tiny
model lets the unit tests and a quick CPU sanity run of the training loop work
without internet or GPU::

    python data/scripts/make_tiny_model.py outputs/tiny-model
    python -m src.training --task joint --set model_name=outputs/tiny-model \
        --set max_train_examples=200 --set epochs=1 --set run_name=smoke
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

from transformers import BertConfig, BertModel, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing import EMOTIONS, load_dialogues  # noqa: E402


def make_tiny_model(out_dir: str | Path, vocab_size: int = 3000) -> Path:
    """Build and save the tiny model; returns the output directory."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    words: Counter = Counter()
    for d in load_dialogues(ROOT / "data/raw/dailydialog_train.json"):
        for u in d.utterances:
            words.update(re.findall(r"\w+|[^\w\s]", u.text.lower()))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "</s>", ":"] + EMOTIONS
    vocab += [w for w, _ in words.most_common(vocab_size) if w not in vocab]
    (out / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(out)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=64, max_position_embeddings=512)
    BertModel(cfg).save_pretrained(out)
    return out


if __name__ == "__main__":
    print(make_tiny_model(sys.argv[1] if len(sys.argv) > 1 else "outputs/tiny-model"))
