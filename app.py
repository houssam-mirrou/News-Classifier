"""Streamlit interface for the trained AG News classifier."""

import json
from pathlib import Path

import numpy as np
import streamlit as st

from src.preprocessing import encode_text, normalize_text, pad_sequence

ROOT = Path(__file__).resolve().parent
MODEL_ARTIFACTS = ROOT / "artifacts" / "04_word2vec_lstm"
MODEL_FILENAME = "word2vec_lstm.keras"


@st.cache_resource
def load_classifier():
    from tensorflow.keras.models import load_model

    model_path = MODEL_ARTIFACTS / MODEL_FILENAME
    vocabulary_path = MODEL_ARTIFACTS / "vocabulary.json"
    if not model_path.is_file():
        output_dir = ROOT / "outputs" / "word2vec_lstm"
        model_path = output_dir / MODEL_FILENAME
        vocabulary_path = output_dir / "vocabulary.json"

    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    config = json.loads((MODEL_ARTIFACTS / "config.json").read_text(encoding="utf-8"))
    labels = json.loads((MODEL_ARTIFACTS / "labels.json").read_text(encoding="utf-8"))
    model = load_model(model_path, compile=False)
    return model, vocabulary, config["max_length"], labels


def main() -> None:
    st.set_page_config(page_title="AG News Classifier")
    st.title("AG News Classifier")
    with st.form("classify_news"):
        article = st.text_area("News headline or article", height=180)
        submitted = st.form_submit_button("Classify")

    if not submitted:
        return
    if not article.strip():
        st.warning("Enter a headline or article to classify.")
        return

    try:
        model, vocabulary, max_length, labels = load_classifier()
    except (OSError, ValueError):
        st.error("Could not load the classifier. Check the model files listed in the README.")
        return

    tokens = encode_text(normalize_text(article), vocabulary)
    if not tokens:
        st.warning("Enter an English headline or article to classify.")
        return

    sequence = pad_sequence(tokens, max_length, vocabulary["<PAD>"])
    scores = model(np.array([sequence], dtype=np.int32), training=False).numpy()[0]
    prediction = int(scores.argmax())
    st.success(f"Predicted category: {labels[str(prediction)]}")
    st.caption(f"Model confidence: {scores[prediction]:.1%}")


if __name__ == "__main__":
    main()
