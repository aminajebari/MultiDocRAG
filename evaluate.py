"""
evaluate.py
===========
ÉVALUATION du système avec RAGAS, en utilisant exclusivement des modèles
LOCAUX (Ollama + embeddings bge-m3 déjà utilisés dans le projet), PAS OpenAI.

RAGAS a besoin en interne d'un LLM "juge" pour calculer ses métriques
(faithfulness, answer_relevancy, etc.) et d'un modèle d'embeddings pour
certaines comparaisons sémantiques. Par défaut, RAGAS utilise OpenAI (clé API
payante requise) — ce fichier le reconfigure pour utiliser Mistral (via Ollama)
et le modèle d'embeddings local du projet, donc tout reste gratuit et local.

Chaque question du jeu de référence doit préciser son "type" ("text", "figure",
ou "table") pour que le contexte fourni à RAGAS corresponde bien à ce qui a
réellement été utilisé pour générer la réponse.

Usage :
    python evaluate.py
"""

import json
import math
import time
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from langchain_community.chat_models import ChatOllama
from langchain_core.embeddings import Embeddings as LangchainEmbeddingsBase

from src.query_rewrite import rewrite_query
from src.pipeline import answer_question as answer_question_text
from src.figure_search import find_matching_figure, generate_figure_answer
from src.table_search import find_matching_table, generate_table_answer
from src.embeddings import embed_texts, embed_query
from src.ollama_utils import OllamaUnavailableError, safe_chat
from config import BASE_DIR, LLM_MODEL_NAME

QUESTIONS_FILE = BASE_DIR / "data" / "questions_reference.json"
NO_ANSWER = "Je n'ai pas de réponse."
METRIC_KEYS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def _to_json_safe(value):
    """Convertit numpy / NaN / Inf en types JSON valides (NaN et Inf -> null)."""
    if isinstance(value, dict):
        return {k: _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (bytes, str)):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _metrics_summary(records: list[dict]) -> dict:
    """Moyennes RAGAS en ignorant les scores absents (null / NaN)."""
    summary = {}
    for key in METRIC_KEYS:
        values = []
        for record in records:
            value = record.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if isinstance(value, float) and math.isnan(value):
                continue
            values.append(value)
        summary[key] = {
            "avg": (sum(values) / len(values)) if values else None,
            "count": len(values),
        }
    return summary


def _ensure_ollama_available() -> bool:
    """Évite d'écraser les résultats existants si Ollama est à l'arrêt."""
    try:
        safe_chat(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": "ping"}],
            options={"temperature": 0.0, "num_predict": 1},
        )
        return True
    except OllamaUnavailableError as e:
        print(str(e))
        return False


class LocalEmbeddings(LangchainEmbeddingsBase):
    """
    Adapte le modèle d'embeddings local du projet (bge-m3, voir src/embeddings.py)
    à l'interface attendue par LangChain/RAGAS, pour éviter tout appel à OpenAI.
    """
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        return embed_query(text)


def get_ragas_llm_and_embeddings():
    """Construit le LLM et les embeddings LOCAUX à passer à ragas.evaluate()."""
    ollama_llm = ChatOllama(model=LLM_MODEL_NAME, temperature=0.0)
    llm = LangchainLLMWrapper(ollama_llm)
    embeddings = LangchainEmbeddingsWrapper(LocalEmbeddings())
    return llm, embeddings


def load_questions() -> list[dict]:
    if not QUESTIONS_FILE.exists():
        print(f"❌ {QUESTIONS_FILE} introuvable.")
        return []
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def answer_and_get_context(item: dict) -> tuple[str, list[str]]:
    question = item["question"]
    q_type = item.get("type", "text")

    if q_type == "figure":
        corrected = rewrite_query(question)
        match = find_matching_figure(corrected)
        if match is None:
            return NO_ANSWER, []
        result = generate_figure_answer(match, corrected)
        context = f"{match['caption']} {match['text_in_figure']}".strip()
        return result["answer"], [context] if context else []

    if q_type == "table":
        corrected = rewrite_query(question)
        match = find_matching_table(corrected)
        if match is None:
            return NO_ANSWER, []
        result = generate_table_answer(match, corrected)
        return result["answer"], [match["table_markdown"]]

    result = answer_question_text(question)
    contexts = [s["text"] for s in result["sources"]]
    return result["answer"], contexts


def run_evaluation():
    questions_data = load_questions()
    if not questions_data:
        return

    if not _ensure_ollama_available():
        print("❌ Évaluation annulée : Ollama n'est pas accessible. "
              "Les résultats existants n'ont pas été écrasés.")
        return

    todo_items = [q for q in questions_data if q["question"].strip().startswith("TODO")
                  or q["question"].strip().startswith("NON VÉRIFIÉ")]
    ready_items = [q for q in questions_data if q not in todo_items]

    if todo_items:
        print(f"⚠️  {len(todo_items)} question(s) non prête(s) ignorée(s).\n")

    if not ready_items:
        print("❌ Aucune question prête à évaluer.")
        return

    records = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    latencies_s = []  # temps de réponse de bout en bout (retrieval + génération), en secondes
    latencies_by_type = {}

    for item in ready_items:
        q_type = item.get("type", "text")
        print(f"[{q_type}] {item['question'][:70]}...")

        start = time.time()
        answer, contexts = answer_and_get_context(item)
        elapsed = time.time() - start

        latencies_s.append(elapsed)
        latencies_by_type.setdefault(q_type, []).append(elapsed)
        print(f"   -> {elapsed:.1f}s")

        records["question"].append(item["question"])
        records["answer"].append(answer)
        records["contexts"].append(contexts if contexts else [""])
        records["ground_truth"].append(item["ground_truth"])

    dataset = Dataset.from_dict(records)

    print("\nConfiguration de RAGAS pour utiliser Ollama (Mistral) en local, "
          "pas OpenAI...")
    llm, embeddings = get_ragas_llm_and_embeddings()

    print("Calcul des métriques RAGAS (faithfulness, answer_relevancy, "
          "context_precision, context_recall)...")
    print("(Peut prendre plusieurs minutes : chaque métrique appelle Mistral "
          "en local, plusieurs fois par question.)\n")

    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
        # Ollama local sur CPU traite les requêtes en série : une forte
        # concurrence (défaut RAGAS) sature le serveur et provoque des
        # TimeoutError en cascade. On réduit à 1 requête à la fois, avec un
        # délai généreux par appel.
        run_config=RunConfig(max_workers=1, timeout=300),
    )

    print("\n=== Résultats RAGAS ===")
    print(scores)

    avg_latency = sum(latencies_s) / len(latencies_s)
    print("\n=== Latence (temps de réponse de bout en bout) ===")
    print(f"Moyenne globale : {avg_latency:.1f}s sur {len(latencies_s)} question(s)")
    latency_summary = {"overall_avg_s": avg_latency, "overall_count": len(latencies_s), "by_type": {}}
    for q_type, values in latencies_by_type.items():
        type_avg = sum(values) / len(values)
        print(f"  - {q_type} : {type_avg:.1f}s (n={len(values)})")
        latency_summary["by_type"][q_type] = {"avg_s": type_avg, "count": len(values)}

    records_with_latency = _to_json_safe(scores.to_pandas().to_dict(orient="records"))
    for record, elapsed in zip(records_with_latency, latencies_s):
        record["latency_s"] = round(elapsed, 2)

    metrics_summary = _metrics_summary(records_with_latency)
    latency_summary = _to_json_safe(latency_summary)

    print("\n=== Moyennes RAGAS (scores nuls/NaN ignorés) ===")
    for key, info in metrics_summary.items():
        avg_str = f"{info['avg']:.4f}" if info["avg"] is not None else "n/a"
        print(f"  - {key} : {avg_str} (n={info['count']})")

    output_path = BASE_DIR / "outputs" / "evaluation_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "per_question": records_with_latency,
                "metrics_summary": metrics_summary,
                "latency_summary": latency_summary,
            },
            f, indent=2, ensure_ascii=False, allow_nan=False,
        )
    print(f"\nRésultats détaillés (métriques RAGAS + latence) sauvegardés dans {output_path}")


if __name__ == "__main__":
    run_evaluation()
