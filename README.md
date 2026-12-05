<div align="center">

<img src="assets/gifs/cityscope-hero.gif" alt="CITYSCOPE AI — Urban planning document intelligence" width="100%">

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-1D5B48?style=for-the-badge&logo=render&logoColor=white)](https://cityscope-ai.onrender.com)
[![GitHub](https://img.shields.io/badge/Source-GitHub-172923?style=for-the-badge&logo=github)](https://github.com/fawadsaleem-gif/NLP-Cityscope-ai)
[![Model](https://img.shields.io/badge/Model-Hugging%20Face-yellow?style=for-the-badge&logo=huggingface)](https://huggingface.co/fawadsaleem-gif/cityscope-urban-planning-classifier)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

**Search. Classify. Verify.**

An AI-assisted document intelligence prototype for discovering evidence across urban-planning regulations, guidelines and policy documents.

</div>

---

## Contents

<details open>
<summary><strong>Navigate the project</strong></summary>

- [Overview](#-overview)
- [Live application](#-live-application)
- [How it works](#-how-it-works)
- [System architecture](#-system-architecture)
- [Core capabilities](#-core-capabilities)
- [Corpus and data](#-corpus-and-data)
- [Models and methods](#-models-and-methods)
- [Evaluation](#-evaluation)
- [Application preview](#-application-preview)
- [Technology stack](#-technology-stack)
- [Run locally](#-run-locally)
- [Deployment](#-deployment)
- [Repository structure](#-repository-structure)
- [Limitations and responsible use](#-limitations-and-responsible-use)
- [Acknowledgements](#-acknowledgements)

</details>

## 🏙️ Overview

Urban-planning information is distributed across regulations, development-control rules, master plans, guidelines and policy documents. Finding a relevant provision often requires searching across long documents and then checking the original context.

**CITYSCOPE AI** is a research prototype that makes this process easier by combining lexical search, semantic search and topic classification. It returns ranked passages with document metadata, page references and links to source documents so that users can inspect the underlying evidence.

### At a glance

| Corpus and system indicator | Current project snapshot |
|---|---:|
| Indexed paragraphs | **4,010** |
| Source documents | **4** |
| Geographies represented | **2** |
| Retrieval modes | **2** |
| Topic categories | **6** |

> Counts describe the currently indexed corpus and application configuration. They are not a measure of regulatory completeness.

## 🚀 Live application

<div align="center">

### [Open CITYSCOPE AI](https://cityscope-ai.onrender.com)

Search planning-document passages, switch retrieval modes, refine by metadata and follow the source link to verify the evidence.

</div>

The hosted service is provided through Render. Free or resource-constrained instances may occasionally restart or take time to wake; availability and performance can vary.

## 🔄 How it works

<img src="assets/gifs/workflow.gif" alt="Animated CITYSCOPE AI workflow" width="100%">

1. **Source documents** — planning regulations, guidelines and policy documents are collected.
2. **Preprocessing** — extracted text is cleaned and segmented into paragraph-level records while retaining source metadata.
3. **Text representation** — TF-IDF vectors and sentence embeddings represent the indexed passages.
4. **Retrieval and classification** — search ranks candidate passages; the M05 classifier predicts a topic category for retrieved text.
5. **Evidence interface** — users inspect the passage, metadata, page reference and source document.

## 🧩 System architecture

<img src="assets/gifs/architecture.gif" alt="Animated CITYSCOPE AI system architecture" width="100%">

The architecture keeps two tasks distinct:

- **Retrieval (M10):** finds and ranks passages using TF-IDF or SentenceTransformer embeddings.
- **Topic classification (M05):** predicts one of six urban-planning categories for a passage.

The topic prediction is an assistive label. It does not determine whether a provision is legally applicable or current.

## ✨ Core capabilities

| Capability | Description |
|---|---|
| TF-IDF keyword retrieval | Finds passages using lexical overlap and TF-IDF weighting. |
| Semantic retrieval | Encodes the query with `all-MiniLM-L6-v2` and compares it with precomputed passage embeddings. |
| Topic classification | Uses the M05 TF-IDF + LinearSVC pipeline to predict a planning topic. |
| Metadata filters | Refines the corpus by geography, document and document type. |
| Evidence display | Shows retrieved paragraph text, source metadata and page references. |
| Source navigation | Provides a link to the original source document when available. |

### Retrieval modes

<img src="assets/gifs/retrieval-modes.gif" alt="Animated comparison of keyword and semantic retrieval" width="100%">

**TF-IDF** is a lexical retrieval method: it rewards terms that are informative within the indexed corpus. **Semantic retrieval** uses sentence embeddings to compare meaning in vector space. Their scores are ranking signals; they are not calibrated probabilities.

## 🗂️ Corpus and data

The indexed corpus contains 4,010 paragraph records from four source documents. The project work includes urban-planning materials such as:

- URDPFI Guidelines, Volume I
- URDPFI Guidelines, Volume II
- Tamil Nadu Combined Development and Building Rules (2019)
- Tamil Nadu Gazette material (2026 issue)

The corpus also references other planning and policy sources during the broader research process. The live index should be treated as the exact set of records represented by the M10 metadata and run manifest, not as a complete collection of all referenced materials.

**Data provenance matters:** each passage should be interpreted with its source document, jurisdiction, page and version context. Check the original document and any later amendments before relying on a provision.

## 🧠 Models and methods

### M05 — Topic classification

A TF-IDF + LinearSVC pipeline predicts one of six project taxonomy labels:

| Label | Meaning |
|---|---|
| `LAND_USE_ZONING` | Land-use categories, zoning and spatial allocation |
| `DEVELOPMENT_CONTROLS` | Development permissions, building controls and standards |
| `TRANSPORT_MOBILITY` | Transport networks, mobility and parking |
| `INFRASTRUCTURE_SERVICES` | Infrastructure and urban services |
| `ENVIRONMENT_OPEN_SPACE` | Environmental provisions and open-space systems |
| `GOVERNANCE_IMPLEMENTATION` | Institutions, policy implementation and governance |

**Label provenance:** M05 training labels were generated through rule-based weak supervision. They were not individually human-verified. Consequently, model predictions should be treated as provisional research aids.

Model repository: [CITYSCOPE Urban Planning Classifier on Hugging Face](https://huggingface.co/fawadsaleem-gif/cityscope-urban-planning-classifier)

### M08 — Transformer experiment

The project also includes a DistilBERT fine-tuning experiment (`distilbert-base-uncased`). Its reported test metrics are documented in the M08 experiment outputs. This model is an experimental milestone and is **not the classifier currently integrated into the live application**.

### M10 — Semantic retrieval

M10 uses `sentence-transformers/all-MiniLM-L6-v2` to create 384-dimensional paragraph embeddings. Query embeddings are compared against the precomputed corpus embeddings to rank semantically related passages.

## 📊 Evaluation

The M05 LinearSVC model was evaluated using document-held-out validation (Leave-One-Group-Out by source document). Reported pooled results:

| Metric | M05 TF-IDF + LinearSVC |
|---|---:|
| Accuracy | **77.95%** |
| Macro F1 | **69.03%** |
| Weighted F1 | **76.82%** |

These metrics measure agreement with the project's weak-supervision labels. They do **not** establish agreement with an independently human-annotated ground-truth dataset.

The broader project also compared Logistic Regression and Multinomial Naive Bayes. See the M05/M09 experiment reports for per-source results and class-level analysis. Retrieval relevance has not yet been independently established with a human-labelled query–passage benchmark.

## 🖥️ Application preview

<div align="center">

<img src="assets/screenshots/live-app-semantic-search.jpg" alt="CITYSCOPE AI live application showing semantic retrieval results and a topic prediction" width="100%">

<sub>Live application example: semantic retrieval, topic badge, passage evidence, page reference and source link.</sub>

</div>

## 🧰 Technology stack

| Layer | Technologies |
|---|---|
| Language | Python |
| Application | Streamlit |
| Data processing | pandas, NumPy |
| Lexical retrieval | scikit-learn TF-IDF, SciPy sparse matrices |
| Semantic retrieval | Sentence Transformers, `all-MiniLM-L6-v2` |
| Topic classification | scikit-learn LinearSVC pipeline |
| Model persistence | joblib |
| Deployment | Render |
| Model publication | Hugging Face Hub |

## 💻 Run locally

### Requirements

- Python 3.11 recommended
- Git
- The repository's application files and M10 runtime artifacts

### 1. Clone the repository

```bash
git clone https://github.com/fawadsaleem-gif/NLP-Cityscope-ai.git
cd NLP-Cityscope-ai
```

### 2. Create and activate an environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Check runtime assets

The application expects the M10 files under `m10_outputs/`:

```text
m10_outputs/
├── m10_index_metadata.csv
├── m10_tfidf_vectorizer.joblib
├── m10_tfidf_matrix.npz
├── m10_sentence_embeddings.npy
└── m10_run_manifest.json
```

If the M05 classifier is included in the deployed application version, it is expected at:

```text
models/
└── cityscope_m05_final_tfidf_classifier.joblib
```

Keep model and index files from their matching project runs. Do not commit restricted source documents or files you do not have permission to redistribute.

### 5. Start Streamlit

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## ☁️ Deployment

### Render

The public application is hosted at:

**https://cityscope-ai.onrender.com**

The repository includes Render configuration. Typical service commands are:

```bash
pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

The deployed service must include the M10 index artifacts and the M05 model file if classifier badges are expected. Check the Render logs and memory metrics after deployment, especially when using semantic retrieval.

### Hugging Face

The M05 classifier is published separately on the Hugging Face Hub:

**[fawadsaleem-gif/cityscope-urban-planning-classifier](https://huggingface.co/fawadsaleem-gif/cityscope-urban-planning-classifier)**

The model card describes its intended use, taxonomy, evaluation and weak-label limitations. The Hugging Face model repository is not the live Streamlit application host.

## 📁 Repository structure

```text
NLP-Cityscope-ai/
├── app.py
├── requirements.txt
├── render.yaml
├── Dockerfile
├── README.md
├── m10_outputs/
│   ├── m10_index_metadata.csv
│   ├── m10_tfidf_vectorizer.joblib
│   ├── m10_tfidf_matrix.npz
│   ├── m10_sentence_embeddings.npy
│   └── m10_run_manifest.json
├── models/
│   └── cityscope_m05_final_tfidf_classifier.joblib
└── assets/
    ├── gifs/
    └── screenshots/
```

The exact contents may vary by deployment version. Large model/index artifacts may be managed separately if repository size or licensing requires it.

## ⚖️ Limitations and responsible use

- CITYSCOPE AI is an academic research prototype, not a legal decision-maker.
- Search similarity scores rank passages; they are not probabilities, guarantees of relevance or legal-validity scores.
- M05 labels originate from rule-based weak supervision and were not individually human-verified.
- M05 evaluation measures agreement with those weak labels, not independent legal or semantic correctness.
- Semantic retrieval quality has not yet been independently validated using a human-labelled relevance benchmark.
- A retrieved passage may be outdated, amended, superseded or inapplicable to a particular site or project.
- Always verify the original document, page, issuing authority, jurisdiction, version and amendments.
- Public availability of a document does not automatically grant redistribution rights. Review licences and terms before publishing source files or extracted text.
- The application retrieves evidence; it does not generate verified legal advice.

## 🙌 Acknowledgements

Developed as an academic AI and urban-planning document intelligence project. The project brings together natural language processing, machine learning, semantic retrieval and an interactive evidence-discovery interface.

---

<div align="center">

**CITYSCOPE AI · SEARCH THE DOCUMENTS. INSPECT THE EVIDENCE.**

[Live application](https://cityscope-ai.onrender.com) · [GitHub repository](https://github.com/fawadsaleem-gif/NLP-Cityscope-ai) · [Hugging Face model](https://huggingface.co/fawadsaleem-gif/cityscope-urban-planning-classifier)

</div>
