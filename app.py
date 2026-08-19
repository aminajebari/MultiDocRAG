"""
app.py
======
INTERFACE DE CHAT LOCALE — comme discuter avec Claude, mais 100% local.

Lancer avec :
    streamlit run app.py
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
from src.chat_router import route_message
from src.retrieval import invalidate_bm25_cache
import json

st.set_page_config(page_title="Assistant Documents Techniques", layout="wide", page_icon="🔧")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []


# ------------------------------------------------------------------
# Barre latérale : dépôt et ingestion des PDF
# ------------------------------------------------------------------
with st.sidebar:
    st.header("📁 Documents")
    st.caption("Déposez vos PDF techniques. Les fichiers volumineux sont acceptés.")

    uploaded_files = st.file_uploader("Ajouter des PDF", type=["pdf"], accept_multiple_files=True)

    include_vision_captioning = st.checkbox(
        "Légendage enrichi par modèle de vision (plus précis, beaucoup plus lent)",
        value=False,
        help="Sans cette option, les figures restent cherchables (légende d'origine + texte extrait), "
             "mais sans description générée par le modèle de vision. Recommandé de laisser décoché "
             "pour les PDF volumineux.",
    )

    if uploaded_files and st.button("📥 Traiter ces documents", use_container_width=True):
        all_figures_metadata = []
        progress = st.progress(0, text="Démarrage...")

        for i, uploaded_file in enumerate(uploaded_files):
            pdf_path = PDF_DIR / uploaded_file.name
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            progress.progress(i / len(uploaded_files), text=f"Extraction : {uploaded_file.name}...")
            extracted = extract_document(str(pdf_path))

            progress.progress(i / len(uploaded_files), text=f"Figures : {uploaded_file.name}...")
            figures = extract_all_figures(str(pdf_path), uploaded_file.name)
            all_figures_metadata.extend(figures)

            progress.progress(i / len(uploaded_files), text=f"Indexation : {uploaded_file.name}...")
            chunks = chunk_document(extracted)
            index_chunks(chunks)

            st.session_state.ingested_files.append(uploaded_file.name)
            progress.progress((i + 1) / len(uploaded_files))

        metadata_path = FIGURES_DIR / "figures_metadata.json"
        existing = []
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing.extend(all_figures_metadata)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)

        progress.progress(1.0, text="Indexation légère des figures...")
        from scripts.ingest import index_figures_lightweight
        index_figures_lightweight(all_figures_metadata)

        # Les nouveaux chunks (texte + figures) doivent être visibles par la
        # recherche BM25 dès la prochaine question, sans redémarrer l'app —
        # voir src/retrieval.py::invalidate_bm25_cache.
        invalidate_bm25_cache()

        if include_vision_captioning:
            progress.progress(1.0, text="Légendage enrichi (modèle de vision)...")
            try:
                from scripts.caption_figures import caption_all_figures
                caption_all_figures()
            except Exception as e:
                st.warning(f"Légendage enrichi indisponible : {e}")

        progress.empty()
        st.success(f"✅ {len(uploaded_files)} document(s) traité(s) et prêt(s) à être interrogés.")

    if st.session_state.ingested_files:
        st.markdown("**Documents traités cette session :**")
        for name in st.session_state.ingested_files:
            st.caption(f"• {name}")

    st.markdown("---")
    st.caption(
        "💡 Fichier trop volumineux pour l'upload ? Copiez-le dans `data/pdfs/` "
        "puis lancez `python scripts/ingest.py` en ligne de commande."
    )

    if st.button("🗑️ Effacer la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ------------------------------------------------------------------
# Zone principale : interface de chat
# ------------------------------------------------------------------
st.title("🔧 Assistant Documents Techniques")
st.caption(
    "Posez vos questions comme à un collègue : demandez à voir une courbe, un schéma, "
    "un tableau, combien il y en a, ou posez une question générale."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("figure_path"):
            st.image(msg["figure_path"], use_column_width=True)
        if msg.get("table_markdown"):
            st.markdown(msg["table_markdown"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for s in msg["sources"]:
                    label = f"{s['source']} — page {s['page_number']}"
                    if s.get("caption"):
                        label += f" ({s['caption']})"
                    st.caption(label)

user_input = st.chat_input("Posez votre question sur les documents...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Recherche et analyse en cours..."):
            # On transmet les derniers échanges pour comprendre les questions
            # de suivi vagues ("montre-moi l'image", sans autre précision).
            recent_history = st.session_state.messages[-6:-1]  # avant le message actuel
            result = route_message(user_input, history=recent_history)

        st.markdown(result["answer"])

        if result["figure_path"]:
            st.image(result["figure_path"], use_column_width=True)

        if result["table_markdown"]:
            st.markdown(result["table_markdown"])

        if result["sources"]:
            with st.expander("📚 Sources"):
                for s in result["sources"]:
                    label = f"{s['source']} — page {s['page_number']}"
                    if s.get("caption"):
                        label += f" ({s['caption']})"
                    st.caption(label)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "figure_path": result["figure_path"],
        "table_markdown": result["table_markdown"],
        "sources": result["sources"],
    })
