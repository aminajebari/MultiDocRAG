"""
evaluate.py
===========
ÉVALUATION du système RAG avec RAGAS (Phase 4 du planning).

Principe :
----------
On construit un petit jeu de test "questions_reference.json" contenant :
    - la question
    - la réponse "idéale" attendue (ground truth), rédigée par vous
Le script fait ensuite passer chaque question dans le pipeline RAG,
récupère la réponse générée + les chunks utilisés, et calcule les métriques
RAGAS suivantes :
    - faithfulness       : la réponse est-elle fidèle aux documents (pas d'invention) ?
    - answer_relevancy   : la réponse répond-elle vraiment à la question posée ?
    - context_precision  : les chunks récupérés sont-ils pertinents ?
    - context_recall     : le retrieval a-t-il trouvé toute l'info nécessaire ?

Usage :
    1. Créez data/questions_reference.json (voir l'exemple ci-dessous)
    2. Lancez : python evaluate.py
"""

import json
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

from src.pipeline import answer_question
from config import BASE_DIR

QUESTIONS_FILE = BASE_DIR / "data" / "questions_reference.json"

# Exemple de contenu attendu pour questions_reference.json :
EXAMPLE_QUESTIONS = [
    {
        "question": "Quelle est la plage de fréquence testée dans le rapport ?",
        "ground_truth": "La plage de fréquence testée est de 2.4 GHz à 2.5 GHz."
    }
]


def load_or_create_questions() -> list[dict]:
    if not QUESTIONS_FILE.exists():
        QUESTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(QUESTIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(EXAMPLE_QUESTIONS, f, indent=2, ensure_ascii=False)
        print(f"Fichier d'exemple créé : {QUESTIONS_FILE}. "
              f"Complétez-le avec vos vraies questions puis relancez ce script.")
        return EXAMPLE_QUESTIONS

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation():
    questions_data = load_or_create_questions()

    records = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    for item in questions_data:
        result = answer_question(item["question"])
        records["question"].append(item["question"])
        records["answer"].append(result["answer"])
        records["contexts"].append([c["text"] for c in result["sources"]])
        records["ground_truth"].append(item["ground_truth"])

    dataset = Dataset.from_dict(records)

    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    print("\n=== Résultats RAGAS ===")
    print(scores)

    # Sauvegarder les résultats détaillés
    output_path = BASE_DIR / "outputs" / "evaluation_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scores.to_pandas().to_dict(orient="records"), f, indent=2, ensure_ascii=False)
    print(f"\nRésultats détaillés sauvegardés dans {output_path}")


if __name__ == "__main__":
    run_evaluation()
