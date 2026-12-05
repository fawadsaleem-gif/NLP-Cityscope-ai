# Deployment checklist

## Before pushing
- [ ] Review source-document redistribution permissions.
- [ ] Confirm the five M10 files belong to the same M10 run.
- [ ] Run locally with `streamlit run app.py`.
- [ ] Test TF-IDF and semantic retrieval.
- [ ] Test Enter-key submission and filters.
- [ ] Check that no secrets, personal data or unrelated notebooks are included.

## GitHub
- [ ] Create a new repository named `cityscope-ai`.
- [ ] Push the contents of this folder to the repository root.
- [ ] Keep `m10_outputs/` in the repository for this initial small corpus.

## Render
- [ ] Create a Blueprint from the GitHub repository, or create a Python Web Service.
- [ ] Build: `pip install -r requirements.txt`
- [ ] Start: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`

## Hugging Face Spaces
- [ ] Create a Docker Space.
- [ ] Push the same repository contents.
- [ ] Confirm the Space uses port 7860 from the Dockerfile.
