from pathlib import Path
from html import escape

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "m10_outputs"

st.set_page_config(
    page_title="CITYSCOPE AI | Urban Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- DESIGN SYSTEM --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --ink:#172923; --muted:#718078; --green:#1d5b48; --green-dark:#164637;
  --green-light:#e8f1eb; --paper:#f6f8f5; --line:#e1e8e1; --white:#fff;
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:var(--paper); color:var(--ink);}
.block-container {max-width:1420px; padding-top:1.6rem; padding-bottom:3.5rem;}
[data-testid="stSidebar"] {background:#eef2ed; border-right:1px solid var(--line);}
[data-testid="stSidebar"] > div:first-child {padding-top:1.25rem;}
h1,h2,h3 {font-family:'Manrope',sans-serif !important; color:var(--ink);}
.brand {display:flex;align-items:center;gap:11px;margin-bottom:28px;}
.brand-icon {width:42px;height:42px;border-radius:13px;background:var(--green);color:white;
 display:flex;align-items:center;justify-content:center;font-size:21px;}
.brand-name {font:800 20px 'Manrope',sans-serif;letter-spacing:-.6px;}
.brand-caption {font-size:10px;letter-spacing:1.5px;text-transform:uppercase;color:var(--muted);}
.sidebar-heading {font:700 11px 'Manrope',sans-serif;letter-spacing:1.2px;color:#66776d;
 text-transform:uppercase;margin:20px 0 10px;}
.hero {background:linear-gradient(115deg,#173f34 0%,#245d49 58%,#39775d 100%);
 border-radius:22px;padding:34px 38px;color:#fff;margin-bottom:22px;
 box-shadow:0 12px 30px rgba(24,62,49,.11);}
.hero-kicker {color:#c5ded0;text-transform:uppercase;letter-spacing:2px;font-size:10px;font-weight:700;}
.hero h1 {color:#fff!important;font-size:35px;line-height:1.16;letter-spacing:-1.3px;margin:10px 0;}
.hero p {color:#e0ece5;font-size:14px;max-width:720px;line-height:1.65;margin:0;}
.hero-pill {display:inline-block;margin-top:18px;padding:7px 12px;border-radius:30px;
 background:rgba(255,255,255,.13);color:#f3faf5;font-size:10px;letter-spacing:.6px;}
.metric-card {background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 17px;}
.metric-label {color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:1px;}
.metric-value {color:var(--ink);font:800 22px 'Manrope',sans-serif;margin-top:4px;}
.section-label {font:700 11px 'Manrope',sans-serif;text-transform:uppercase;letter-spacing:1.35px;
 color:#748279;margin:25px 0 10px;}
.search-panel {background:#fff;border:1px solid var(--line);border-radius:18px;
 padding:20px 22px 16px;box-shadow:0 5px 18px rgba(25,54,42,.035);}
.search-caption {font:700 14px 'Manrope',sans-serif;color:var(--ink);margin-bottom:10px;}
.search-hint {font-size:11px;color:var(--muted);margin-top:8px;}
div[data-testid="stTextInput"] input {min-height:48px!important;border-radius:11px!important;
 border:1px solid #d5e0d7!important;background:#fff!important;font-size:14px!important;}
div[data-testid="stTextInput"] input:focus {border-color:#39775d!important;
 box-shadow:0 0 0 2px rgba(57,119,93,.13)!important;}
div.stButton > button, div[data-testid="stFormSubmitButton"] button {
 background:#1d5b48!important;color:#fff!important;border:1px solid #1d5b48!important;
 border-radius:11px!important;min-height:48px!important;padding:.55rem 1.15rem!important;
 font-weight:700!important;white-space:nowrap!important;transition:.15s ease;
}
div.stButton > button:hover, div[data-testid="stFormSubmitButton"] button:hover {
 background:#164637!important;border-color:#164637!important;color:#fff!important;
}
div.stButton > button:focus, div[data-testid="stFormSubmitButton"] button:focus {
 box-shadow:0 0 0 3px rgba(29,91,72,.2)!important;
}
.result-card {background:#fff;border:1px solid var(--line);border-radius:16px;
 padding:19px 21px;margin:11px 0;box-shadow:0 4px 15px rgba(25,54,42,.03);}
.result-top {display:flex;justify-content:space-between;align-items:flex-start;gap:12px;}
.result-title {font:700 16px 'Manrope',sans-serif;color:var(--ink);line-height:1.4;}
.rank {color:var(--green);background:var(--green-light);border-radius:8px;padding:5px 9px;
 font:700 10px 'Manrope',sans-serif;white-space:nowrap;}
.meta {color:var(--muted);font-size:11px;margin-top:9px;line-height:1.5;}
.passage {color:#34443c;font-size:13px;line-height:1.75;margin-top:14px;overflow-wrap:anywhere;}
.score-track {height:4px;background:#edf1ed;border-radius:10px;margin-top:10px;overflow:hidden;}
.score-fill {height:4px;background:#43836a;border-radius:10px;}
.footer-note {color:#829087;font-size:11px;line-height:1.6;margin-top:28px;
 border-top:1px solid var(--line);padding-top:15px;}
div[data-testid="stAlert"] {border-radius:11px;}
a {color:#1d5b48!important;}
@media(max-width:800px){.hero{padding:25px 22px}.hero h1{font-size:28px}
 .block-container{padding-left:1rem;padding-right:1rem;}}
</style>
""", unsafe_allow_html=True)

# -------------------- DATA LOADING --------------------
@st.cache_data
def load_metadata(path):
    return pd.read_csv(path)

@st.cache_resource
def load_tfidf(vectorizer_path, matrix_path):
    return joblib.load(vectorizer_path), sp.load_npz(matrix_path)

@st.cache_resource
def load_semantic(embedding_path, model_name):
    from sentence_transformers import SentenceTransformer
    embeddings = np.load(embedding_path, mmap_mode="r")
    model = SentenceTransformer(model_name, device="cpu")
    return model, embeddings

metadata_path = DATA_DIR / "m10_index_metadata.csv"
vectorizer_path = DATA_DIR / "m10_tfidf_vectorizer.joblib"
tfidf_path = DATA_DIR / "m10_tfidf_matrix.npz"
embeddings_path = DATA_DIR / "m10_sentence_embeddings.npy"

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-icon">⌂</div>
      <div><div class="brand-name">CITYSCOPE</div>
      <div class="brand-caption">Urban intelligence</div></div>
    </div>
    <div class="sidebar-heading">Search configuration</div>
    """, unsafe_allow_html=True)
    method = st.radio(
        "Retrieval engine",
        ["TF-IDF · Keyword", "Semantic · Meaning"],
        help="Keyword retrieval finds shared terms. Semantic retrieval finds conceptually related passages."
    )
    top_k = st.slider("Results to display", 3, 15, 5)
    st.markdown("---")
    st.markdown('<div class="sidebar-heading">Refine your search</div>', unsafe_allow_html=True)
    st.caption("Narrow the document collection.")

if not all(p.exists() for p in [metadata_path, vectorizer_path, tfidf_path]):
    st.error("M10 retrieval files are missing. Place the metadata CSV, TF-IDF vectorizer and TF-IDF matrix inside `m10_outputs`.")
    st.stop()

metadata = load_metadata(str(metadata_path))
vectorizer, tfidf_matrix = load_tfidf(str(vectorizer_path), str(tfidf_path))

if len(metadata) != tfidf_matrix.shape[0]:
    st.error(f"Index mismatch: metadata has {len(metadata):,} rows but TF-IDF has {tfidf_matrix.shape[0]:,}. Use files from the same M10 run.")
    st.stop()
if "paragraph_text" not in metadata.columns:
    st.error("The M10 metadata file is missing the `paragraph_text` column.")
    st.stop()

with st.sidebar:
    if "geography" in metadata.columns:
        geo_options = sorted(metadata["geography"].dropna().astype(str).unique())
        geo_selected = st.multiselect("Geography", geo_options, default=geo_options)
    else:
        geo_selected = []
    if "title" in metadata.columns:
        doc_options = sorted(metadata["title"].dropna().astype(str).unique())
        doc_selected = st.multiselect("Document", doc_options)
    else:
        doc_selected = []
    if "document_type" in metadata.columns:
        type_options = sorted(metadata["document_type"].dropna().astype(str).unique())
        type_selected = st.multiselect("Document type", type_options)
    else:
        type_selected = []
    st.markdown("---")
    st.caption(f"Indexed corpus · {len(metadata):,} paragraphs")

# -------------------- MAIN HEADER --------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">CITYSCOPE AI · KNOWLEDGE DISCOVERY</div>
  <h1>Find the evidence<br>behind every decision.</h1>
  <p>Explore urban planning regulations, guidelines and policy documents through searchable, source-linked evidence.</p>
  <span class="hero-pill">DOCUMENT INTELLIGENCE&nbsp;&nbsp;·&nbsp;&nbsp;RETRIEVAL PROTOTYPE</span>
</div>
""", unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Indexed passages</div><div class="metric-value">{len(metadata):,}</div></div>', unsafe_allow_html=True)
with m2:
    docs = metadata["source_id"].nunique() if "source_id" in metadata.columns else "—"
    st.markdown(f'<div class="metric-card"><div class="metric-label">Source documents</div><div class="metric-value">{docs}</div></div>', unsafe_allow_html=True)
with m3:
    geos = metadata["geography"].nunique() if "geography" in metadata.columns else "—"
    st.markdown(f'<div class="metric-card"><div class="metric-label">Geographies</div><div class="metric-value">{geos}</div></div>', unsafe_allow_html=True)

st.markdown('<div class="section-label">Ask the planning corpus</div>', unsafe_allow_html=True)
st.markdown('<div class="search-panel"><div class="search-caption">What would you like to find?</div>', unsafe_allow_html=True)

# A form provides both button-click and Enter-key submission.
with st.form("cityscope_search_form", clear_on_submit=False):
    search_col, button_col = st.columns([6, 1.35], vertical_alignment="bottom")
    with search_col:
        query = st.text_input(
            "Search question",
            placeholder="e.g. What parking requirements apply to residential buildings?",
            label_visibility="collapsed",
        )
    with button_col:
        submitted = st.form_submit_button("Search evidence  →", use_container_width=True)

st.markdown('<div class="search-hint">Try: land-use zones · public open spaces · development permissions · road hierarchy</div></div>', unsafe_allow_html=True)

# -------------------- SEARCH --------------------
if submitted:
    if not query.strip():
        st.warning("Enter a planning question before searching.")
        st.stop()

    mask = pd.Series(True, index=metadata.index)
    if geo_selected and "geography" in metadata.columns:
        mask &= metadata["geography"].fillna("").astype(str).isin(geo_selected)
    if doc_selected and "title" in metadata.columns:
        mask &= metadata["title"].fillna("").astype(str).isin(doc_selected)
    if type_selected and "document_type" in metadata.columns:
        mask &= metadata["document_type"].fillna("").astype(str).isin(type_selected)

    candidate_idx = np.flatnonzero(mask.to_numpy())
    if not len(candidate_idx):
        st.warning("No passages match the selected filters. Broaden your filters and try again.")
        st.stop()

    with st.spinner("Searching the planning-document collection..."):
        if method.startswith("TF-IDF"):
            query_vector = vectorizer.transform([query])
            scores = cosine_similarity(query_vector, tfidf_matrix[candidate_idx]).ravel()
            engine_name = "TF-IDF keyword retrieval"
        else:
            if not embeddings_path.exists():
                st.error("Semantic embeddings are missing. Add `m10_sentence_embeddings.npy` to `m10_outputs`.")
                st.stop()
            try:
                model, all_embeddings = load_semantic(
                    str(embeddings_path), "sentence-transformers/all-MiniLM-L6-v2"
                )
                query_embedding = model.encode(
                    [query], normalize_embeddings=True, convert_to_numpy=True
                )[0]
                scores = np.asarray(all_embeddings[candidate_idx] @ query_embedding).ravel()
                engine_name = "Sentence Transformer semantic retrieval"
            except Exception as exc:
                st.error(f"Semantic retrieval failed: {exc}")
                st.stop()

    order = np.argsort(scores)[::-1][:top_k]
    result_ids = candidate_idx[order]
    result_scores = scores[order]

    st.markdown('<div class="section-label">Retrieved evidence</div>', unsafe_allow_html=True)
    st.caption(f"{len(result_ids)} results · {engine_name} · Query: “{query}”")

    for rank, (idx, score) in enumerate(zip(result_ids, result_scores), start=1):
        row = metadata.iloc[int(idx)]
        title = escape(str(row.get("title", row.get("file_name", "Source document"))))
        source_id = escape(str(row.get("source_id", "Unknown source")))
        page_value = row.get("page_number", "Not recorded")
        page = escape(str(page_value))
        geography = escape(str(row.get("geography", "Not recorded")))
        doc_type = escape(str(row.get("document_type", "Not recorded")))
        passage = escape(str(row.get("paragraph_text", "")))
        score_value = float(score)
        # Bar is only a visual cue; it is not a calibrated probability.
        bar_width = max(0.0, min(100.0, score_value * 100.0))

        st.markdown(f"""
        <div class="result-card">
          <div class="result-top">
            <div class="result-title">{rank:02d} &nbsp; {title}</div>
            <div class="rank">SCORE {score_value:.3f}</div>
          </div>
          <div class="meta">{geography} &nbsp;·&nbsp; {doc_type} &nbsp;·&nbsp; Source ID: {source_id} &nbsp;·&nbsp; Page: {page}</div>
          <div class="score-track"><div class="score-fill" style="width:{bar_width:.1f}%"></div></div>
          <div class="passage">{passage}</div>
        </div>
        """, unsafe_allow_html=True)

        source_url = row.get("url", None)
        if pd.notna(source_url) and str(source_url).startswith(("http://", "https://")):
            st.link_button("↗ Open source document", str(source_url), key=f"source_{rank}_{idx}")

    st.caption("Scores rank passages; they are not probabilities, guarantees of relevance or measures of legal validity.")
else:
    st.markdown('<div class="section-label">Explore the collection</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        st.markdown("**01 · Discover**")
        st.write("Search planning standards, regulations and policy language.")
    with b:
        st.markdown("**02 · Refine**")
        st.write("Filter evidence by geography, document and document type.")
    with c:
        st.markdown("**03 · Verify**")
        st.write("Inspect the source passage and return to the original document.")

st.markdown("""
<div class="footer-note">
CITYSCOPE AI is an academic research prototype. Verify every retrieved passage against the original document,
its amendments, jurisdiction and current legal status. The system retrieves evidence; it does not make legal
determinations or generate verified regulatory advice.
</div>
""", unsafe_allow_html=True)
