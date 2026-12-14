"""
Run only the Greyia/Calibanus Question Decomposition case.

Run from the repository root:
    python reproduce_greyia.py

Requires the repository's normal dependencies and GOOGLE_API_KEY in .env
(or in the shell environment). Uses the archived selected-question and
document files; it does not download HotpotQA.
"""
import json
import traceback
from pathlib import Path

from src.experiment_logger import RESULTS_DIR, RUN_ID, utc_now
from src.policy_b import run_policy_b
from src.document_processor import group_documents_by_question
from src.retriever import Retriever
from src.llm_utils import GEMINI_MODEL, TEMPERATURE

QUESTION_ID = "5ab985eb554299131ca42360"
PROJECT_ROOT = Path(__file__).resolve().parent
QUESTIONS_PATH = PROJECT_ROOT / "hw2_results" / "hotpotqa_selected_questions.json"
DOCUMENTS_PATH = PROJECT_ROOT / "hw2_results" / "hotpotqa_documents.json"

def main():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        all_documents = json.load(f)

    question_item = next(
        (item for item in questions if item["question_id"] == QUESTION_ID),
        None,
    )
    if question_item is None:
        raise RuntimeError(f"Question ID not found: {QUESTION_ID}")

    question_docs = [
        doc for doc in all_documents
        if doc["question_id"] == QUESTION_ID
    ]
    if not question_docs:
        raise RuntimeError(f"No corpus documents found for {QUESTION_ID}")

    retriever = Retriever(
        group_documents_by_question(question_docs)
    )

    output_dir = RESULTS_DIR / "greyia_reproduction" / RUN_ID
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": RUN_ID,
        "created_at": utc_now(),
        "question_id": QUESTION_ID,
        "question": question_item["question"],
        "gold_answer": question_item["answer"],
        "policy": "question_decomposition",
        "model": GEMINI_MODEL,
        "temperature": TEMPERATURE,
        "retriever": "BM25",
        "top_k": 2,
        "max_retrieval_rounds": 4,
        "corpus_document_count": len(question_docs),
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("Greyia QD reproduction")
    print("RUN_ID:", RUN_ID)
    print("Question:", question_item["question"])
    print("Gold answer:", question_item["answer"])
    print("Question-specific corpus documents:", len(question_docs))

    try:
        result = run_policy_b(
            question=question_item["question"],
            question_id=QUESTION_ID,
            retriever=retriever,
        )
        record = {
            **manifest,
            "status": "success",
            "answer": result.get("answer"),
            "subquestions": result.get("subquestions"),
            "round_records": result.get("round_records"),
            "retrieved_doc_ids": [
                doc["doc_id"]
                for doc in result.get("retrieved_documents", [])
            ],
        }
        print("STATUS: SUCCESS")
        print("Answer:", result.get("answer"))
    except Exception as exc:
        record = {
            **manifest,
            "status": "failed",
            "exception_type": type(exc).__name__,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
        print("STATUS: FAILED")
        print("Error:", repr(exc))
        print("Detailed raw response log:",
              output_dir / "qd_selection_debug.jsonl")

    with open(output_dir / "qd_result.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print("Saved:", output_dir / "qd_result.json")
    print("Debug log:", output_dir / "qd_selection_debug.jsonl")

if __name__ == "__main__":
    main()
