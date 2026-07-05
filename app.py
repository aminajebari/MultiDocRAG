"""
app.py
======
INTERFACE DE DÉMONSTRATION (Streamlit).

Lancer avec :
    streamlit run app.py

Fonctionnalités :
    - Upload d'un ou plusieurs PDF (déclenche l'ingestion automatiquement)
    - Zone de saisie de question en langage naturel
    - Affichage de la réponse générée, des sources citées et des figures associées
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import streamlit as st
from config import PDF_DIR, FIGURES_DIR
from src.extraction import extract_document
from src.figure_extraction import extract_all_figures
from src.chunking import chunk_document
from src.indexing import index_chunks
from src.pipeline import answer_question
import json

st.set_page_config(page_title="RAG Multimodal — Documents Techniques", layout="wide")

st.title("🔎 Système RAG Multimodal — Documents Techniques et Normatifs")
st.caption("Interrogez vos normes IEC, recommandations UIT-T ou manuels techniques en langage naturel.")

# ------------------------------------------------------------------
# Barre latérale : upload et ingestion des PDF
# ------------------------------------------------------------------
with st.sidebar:
    st.header("📁 Ajouter des documents")
    uploaded_files = st.file_uploader("Déposez vos PDF ici", type=["pdf"], accept_multiple_files=True)

    if uploaded_files and st.button("Lancer l'ingestion"):
        all_figures_metadata = []
        progress = st.progress(0)

        for i, uploaded_file in enumerate(uploaded_files):
            pdf_path = PDF_DIR / uploaded_file.name
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.write(f"Traitement de **{uploaded_file.name}**...")
            extracted = extract_document(str(pdf_path))
            figures = extract_all_figures(str(pdf_path), uploaded_file.name)
            all_figures_metadata.extend(figures)
            chunks = chunk_document(extracted)
            index_chunks(chunks)

            progress.progress((i + 1) / len(uploaded_files))

        # fusionner avec les métadonnées de figures déjà existantes
        metadata_path = FIGURES_DIR / "figures_metadata.json"
        existing = []
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing.extend(all_figures_metadata)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)

        st.success(f"{len(uploaded_files)} document(s) indexé(s) avec succès !")

    st.markdown("---")
    st.caption("Ou placez directement vos PDF dans `data/pdfs/` puis lancez `python scripts/ingest.py` en ligne de commande.")

# ------------------------------------------------------------------
# Zone principale : question / réponse
# ------------------------------------------------------------------
question = st.text_input("Posez votre question :", placeholder="Ex : Quelle est la bande passante mesurée du dipôle ?")

if st.button("Interroger le système") and question:
    with st.spinner("Recherche et génération de la réponse en cours..."):
        result = answer_question(question)

    st.subheader("Réponse")
    st.write(result["answer"])

    if result["sources"]:
        st.subheader("📚 Sources utilisées")
        for src in result["sources"]:
            meta = src["metadata"]
            with st.expander(f"{meta['source']} — page {meta['page_number']} (score: {src.get('final_score', 0):.2f})"):
                st.write(src["text"])

    if result["figures"]:
        st.subheader("🖼️ Figures associées")
        cols = st.columns(min(3, len(result["figures"])))
        for i, fig in enumerate(result["figures"]):
            with cols[i % len(cols)]:
                st.image(fig["figure_path"], caption=f"{fig['source']} — page {fig['page_number']}")
