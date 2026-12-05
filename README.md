---
title: CITYSCOPE AI
emoji: 🏙️
colorFrom: green
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
---

# CITYSCOPE AI
### Urban planning document intelligence

CITYSCOPE AI is a research prototype for searching urban-planning guidelines, development regulations and policy documents. It retrieves source-linked passages and helps users inspect the original evidence.

## What it does

- Searches a prepared corpus of 4,010 planning-document paragraphs.
- Supports lexical retrieval using TF-IDF.
- Supports semantic retrieval using `sentence-transformers/all-MiniLM-L6-v2`.
- Filters by geography, document and document type.
- Displays retrieved passages with source metadata, page references and source links.

## Repository structure

```text
CITYSCOPE_AI_FINAL/
├── app.py
├── requirements.txt
├── Dockerfile
├── render.yaml
├── README.md
├── .gitignore
├── .dockerignore
└── m10_outputs/
    ├── m10_index_metadata.csv
    ├── m10_tfidf_vectorizer.joblib
    ├── m10_tfidf_matrix.npz
    ├── m10_sentence_embeddings.npy
    └── m10_run_manifest.json
```

## Run locally

Recommended: Python 3.11.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.

If you prefer the existing Conda environment:

```bash
conda activate ml-workbench
pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy on Render

This repository includes `render.yaml`.

1. Push the complete repository to GitHub.
2. In Render, choose **New → Blueprint**.
3. Connect the GitHub repository.
4. Render reads `render.yaml` and creates the web service.
5. Wait for the build and open the generated service URL.

Equivalent manual configuration:

- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`

## Deploy on Hugging Face Spaces

This repository includes a Dockerfile and Hugging Face Space metadata in this README.

1. Create a new Space.
2. Select **Docker** as the Space SDK.
3. Upload/push the repository contents to the Space repository.
4. The Space builds the Docker image and serves Streamlit on port `7860`.

The first semantic search may take longer because the sentence-transformer model is downloaded and loaded.

## M10 retrieval artifacts

The `m10_outputs/` directory contains the prepared retrieval index:

- `m10_index_metadata.csv`: paragraph text, document metadata, page references and source URLs.
- `m10_tfidf_vectorizer.joblib`: fitted TF-IDF vocabulary and weighting configuration.
- `m10_tfidf_matrix.npz`: sparse TF-IDF vectors for the 4,010 paragraphs.
- `m10_sentence_embeddings.npy`: precomputed 384-dimensional paragraph embeddings.
- `m10_run_manifest.json`: information about the index build and model configuration.

These files must be kept together and must originate from the same M10 run. They are runtime assets, not temporary notebook outputs.

## Research and legal-use limitations

- CITYSCOPE AI is an academic research prototype, not a legal decision-maker.
- Similarity scores are ranking signals, not probabilities or guarantees of relevance.
- Retrieved passages must be checked against the original document, applicable jurisdiction, amendments and current legal status.
- M05 topic labels were generated through weak supervision and are not individually human-verified.
- Public availability of a source document does not automatically grant permission to redistribute its full text. Check the source's terms and applicable licences before redistributing this repository or its data.
- The current application retrieves passages; it does not generate verified legal advice or LLM-synthesised answers.

## Technology

Python · Streamlit · scikit-learn · SciPy · Sentence Transformers · Docker
