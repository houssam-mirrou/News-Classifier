# AG News Classification

Project scaffold for exploring the AG News dataset, preprocessing text, training
Keras and Word2Vec-based classifiers, and comparing their performance.

## Project layout

- `data/raw/`: original dataset files
- `data/processed/`: prepared datasets
- `notebooks/`: analysis, preprocessing, training, and evaluation workflows
- `src/`: reusable preprocessing, model, and evaluation code
- `artifacts/`: generated vocabulary, configuration, labels, and trained models
- `results/`: metrics and figures

Model files (`cbow.model`, `skipgram.model`, and `best_model.keras`) are generated
by training workflows and are intentionally not checked in as empty placeholders.

## Setup

Use Python 3.10 or later:

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the dataset in `data/raw/` before running the notebooks. The notebooks
currently provide workflow starting points; implement and run each stage to
produce processed data, trained models, and evaluation results.
