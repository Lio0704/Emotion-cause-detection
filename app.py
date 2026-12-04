"""Gradio demo: emotion-cause extraction in conversations.

Run::

    python app.py                     # uses outputs/default_joint if it exists
    MODEL=pipeline python app.py      # outputs/default_emotion + outputs/default_cause
    MODEL=baseline python app.py      # TF-IDF baseline (no checkpoint needed)

Then open http://localhost:7860.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Tuple

import gradio as gr

from src.inference import (BaselinePredictor, JointPredictor, PipelinePredictor,
                           dialogue_from_lines)
from src.preprocessing import EMOTIONS

OUT = Path(os.environ.get("OUTPUTS", "outputs"))
MAX_TURNS = 40
EMOJI = {"neutral": "😐", "happiness": "😊", "surprise": "😮", "anger": "😠",
         "sadness": "😢", "disgust": "🤢", "fear": "😨"}


def load_predictor():
    """Pick the best available model, falling back to the TF-IDF baseline."""
    choice = os.environ.get("MODEL", "joint")
    if choice == "joint" and (OUT / "default_joint/model.pt").exists():
        return JointPredictor(OUT / "default_joint"), "Joint RoBERTa model"
    if choice in ("joint", "pipeline") and (OUT / "default_cause/model.pt").exists():
        return (PipelinePredictor(OUT / "default_emotion", OUT / "default_cause"),
                "Pipeline RoBERTa models")
    return BaselinePredictor(), "TF-IDF + LR baseline (no trained checkpoint found)"


PREDICTOR, MODEL_NAME = load_predictor()
MODEL_MB = sum(p.numel() * p.element_size() for m in PREDICTOR.models
               for p in m.parameters()) / 1024 ** 2


def analyse(text: str) -> Tuple[List[Tuple[str, str | None]], List[list], str]:
    """Run the model on the dialogue typed by the user.

    Returns highlighted text, a table of emotion-cause pairs and a markdown
    string with timing / model information.
    """
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        raise gr.Error("Please type a dialogue: one utterance per line, e.g. 'A: Hello'.")
    if len(lines) > MAX_TURNS:
        raise gr.Error(f"Please keep the dialogue under {MAX_TURNS} turns.")
    dialogue = dialogue_from_lines(lines)

    start = time.perf_counter()
    pred = PREDICTOR.predict_dialogues([dialogue])
    ms = (time.perf_counter() - start) * 1000

    # Turns that are a cause of some emotion are highlighted with a "cause" label.
    cause_of = {c: [] for c in range(1, len(dialogue.utterances) + 1)}
    for u in dialogue.utterances:
        p = pred[(dialogue.dialog_id, u.turn)]
        for c in p["causes"]:
            cause_of[c].append(f"{p['emotion']}@{u.turn}")

    highlighted: List[Tuple[str, str | None]] = []
    rows: List[list] = []
    for u in dialogue.utterances:
        p = pred[(dialogue.dialog_id, u.turn)]
        conf = max(p["emotion_probs"])
        highlighted.append((f"[{u.turn}] {u.speaker}: {u.text}",
                            None if p["emotion"] == "neutral" else p["emotion"]))
        if cause_of[u.turn]:
            highlighted.append((f"  ← cause of {', '.join(cause_of[u.turn])}", "cause"))
        highlighted.append(("\n", None))
        if p["emotion"] != "neutral":
            scores = dict(p.get("cause_scores", []))
            causes = ", ".join(f"turn {c} ({scores.get(c, 0):.2f})" for c in p["causes"]) \
                or "— (no cause found in the dialogue)"
            rows.append([u.turn, f"{EMOJI[p['emotion']]} {p['emotion']}", f"{conf:.2f}", causes])

    info = (f"**Model:** {MODEL_NAME} · **Size:** {MODEL_MB:.0f} MB · "
            f"**Inference time:** {ms:.0f} ms for {len(dialogue.utterances)} turns")
    return highlighted, rows, info


EXAMPLES = [
    "A: I got the job offer from Google today!\nB: Wow, congratulations! That's amazing!\n"
    "A: Thanks, I still can't believe it.",
    "A: Did you take my car without asking again?\nB: I just needed to go to the store.\n"
    "A: I told you a hundred times not to do that!",
    "A: How was the trip?\nB: Terrible. They lost my luggage at the airport.\n"
    "A: Oh no, I'm so sorry to hear that.",
    "A: There's a spider on your shoulder!\nB: What? Get it off, get it off!",
]

with gr.Blocks(title="Emotion Cause Detection") as demo:
    gr.Markdown("# Emotion Cause Detection in Conversations\n"
                "Type a dialogue (one utterance per line, `Speaker: text`). The model "
                "finds the emotion of each utterance and **which earlier utterance caused it**.")
    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(lines=8, label="Dialogue", placeholder="A: ...\nB: ...")
            btn = gr.Button("Analyse", variant="primary")
            gr.Examples(EXAMPLES, inputs=inp)
        with gr.Column():
            hl = gr.HighlightedText(label="Emotions and causes", combine_adjacent=False,
                                    color_map={"cause": "#f2c14e", **{e: "#9ecae1" for e in EMOTIONS}})
            table = gr.Dataframe(headers=["Turn", "Emotion", "Confidence", "Cause turns (prob.)"],
                                 label="Emotion-cause pairs")
            info = gr.Markdown()
    btn.click(analyse, inputs=inp, outputs=[hl, table, info])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
