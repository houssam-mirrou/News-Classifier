"""Text and label preprocessing helpers for AG News."""

import html
import re

import numpy as np


def normalize_text(text):
    """Apply the text cleanup used in the preprocessing notebook."""
    text = text.replace("#39;", "'").replace("quot;", '"')
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize_text(text):
    text = re.sub(r"\s+'", "'", str(text).lower())
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", text)


def encode_text(text, vocabulary):
    tokens = tokenize_text(text)
    oov_index = vocabulary["<OOV>"]
    return [vocabulary.get(token, oov_index) for token in tokens]


def pad_sequence(sequence, max_length, pad_index=0):
    sequence = sequence[:max_length]
    return sequence + [pad_index] * (max_length - len(sequence))


def process_dataset(data, vocabulary, max_length):
    pad_index = vocabulary["<PAD>"]
    sequences = [
        pad_sequence(encode_text(text, vocabulary), max_length, pad_index)
        for text in data["normalized_text"]
    ]
    return np.array(sequences)
