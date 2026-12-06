"""Gradio demo:  python app.py   (needs: pip install gradio)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import gradio as gr

from dialectid import predict as P

PIPE = P.load()
EXAMPLES = ["شلونك اليوم؟ وين رايح هالحين", "ازيك يا باشا، عامل ايه دلوقتي", "كيفك شو عم تعمل هلق",
            "واش راك، بغيت نمشي نشري شي حاجة", "إن التعليم هو أساس تقدم الأمم"]


def run(text):
    if not text.strip():
        return {}, "Enter some Arabic text."
    r = P.predict(PIPE, text)
    ev = ", ".join(f"`{f}`" for f, _ in r["evidence"])
    note = ("**Evidence** (character/word n-grams that pushed toward the winning class): " + ev +
            "\n\nScores are softmax-rescaled SVM margins used for ranking. They are not calibrated probabilities.")
    return r["scores"], f"**Prediction: {r['label']} ({r['name']})**\n\n{note}"


gr.Interface(run, gr.Textbox(lines=3, label="Arabic text", rtl=True), [gr.Label(label="Dialect"), gr.Markdown()],
             examples=EXAMPLES, title="Arabic Dialect Identification (EGY / GLF / LAV / NOR / MSA)",
             description="Research prototype. Trained on a small public corpus; short or code-mixed text is unreliable. "
                         "Yemeni is not a class: behaviour on Yemeni text has not been measured yet.").launch()
