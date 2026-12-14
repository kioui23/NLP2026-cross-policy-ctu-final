#!/usr/bin/env python3
"""Reproducible Adapted CTU analysis for Run96c5 (no LLM/API calls).

This is an explicitly adapted metric, NOT a reproduction of the paper's
original/official CTU definition.

Components per document-removal intervention:
  delta_answer = F1(baseline short answer, gold) - F1(removal short answer, gold)
  delta_next_query = nDCG@10(baseline next-query text) -
                     nDCG@10(counterfactual first replay-query text)

nDCG@10 uses BM25 over the fixed 10 HotpotQA paragraphs for that question,
with binary relevance from HotpotQA's is_supporting labels. The two deltas are
min-max normalized globally over all eligible interventions, then averaged
with equal weights (0.5 / 0.5), matching the prior notebook's Adapted CTU rule.

Run from the project root:
  python -m src.adapted_ctu_analysis
  python -m src.adapted_ctu_analysis --bootstrap 10000 --seed 20261208

No API calls are made. Outputs are written to the Run96c5 ctu_preparation/
adapted_ctu directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Use the project's BM25 retriever when its pinned dependency is installed.
# A small compatibility implementation below mirrors rank_bm25.BM25Okapi's
# default parameters so the analysis can also be validated in a clean runtime.
try:
    from src.retriever import Retriever as ProjectRetriever
except ModuleNotFoundError as exc:
    if exc.name != "rank_bm25":
        raise
    ProjectRetriever = None

DEFAULT_RUN_ID = "96c5b40d-d5a9-45da-8af0-5d998be18d34"
POLICIES = ("direct_iterative", "question_decomposition")
SCRIPT_VERSION = "1.0.0"


def tokenize(text: str) -> list[str]:
    import re
    return re.findall(r"\w+", str(text).lower())


class CompatibleBM25Retriever:
    """BM25Okapi-compatible fallback (k1=1.5, b=0.75, epsilon=0.25)."""
    def __init__(self, documents_by_question: dict[str, list[dict[str, Any]]]):
        self.documents_by_question = documents_by_question
        self.indexes: dict[str, tuple[list[Counter], list[int], float, dict[str, float]]] = {}

    def _index(self, question_id: str):
        if question_id not in self.indexes:
            docs = self.documents_by_question[question_id]
            tokenized = [tokenize(d["text"]) for d in docs]
            freqs = [Counter(tokens) for tokens in tokenized]
            lengths = [len(tokens) for tokens in tokenized]
            avgdl = sum(lengths) / len(lengths) if lengths else 0.0
            df = Counter()
            for freq in freqs:
                df.update(freq.keys())
            n_docs = len(freqs)
            idf = {term: math.log(n_docs - count + 0.5) - math.log(count + 0.5)
                   for term, count in df.items()}
            average_idf = sum(idf.values()) / len(idf) if idf else 0.0
            eps = 0.25
            for term, value in list(idf.items()):
                if value < 0:
                    idf[term] = eps * average_idf
            self.indexes[question_id] = (freqs, lengths, avgdl, idf)
        return self.indexes[question_id]

    def retrieve(self, query: str, question_id: str, top_k: int = 10, excluded=None):
        docs = self.documents_by_question[question_id]
        freqs, lengths, avgdl, idf = self._index(question_id)
        excluded = excluded or set()
        q_tokens = tokenize(query)
        scores = [0.0] * len(docs)
        k1, b = 1.5, 0.75
        for term in q_tokens:
            term_idf = idf.get(term)
            if term_idf is None:
                continue
            for i, freq in enumerate(freqs):
                f = freq.get(term, 0)
                denom = f + k1 * (1 - b + b * lengths[i] / avgdl) if avgdl else 0.0
                if denom:
                    scores[i] += term_idf * (f * (k1 + 1)) / denom
        ranked_indices = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        result = []
        for i in ranked_indices:
            if docs[i]["doc_id"] in excluded:
                continue
            item = docs[i].copy()
            item["score"] = float(scores[i])
            result.append(item)
            if len(result) >= top_k:
                break
        return result


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
    return rows


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalize_answer(text: str) -> str:
    # Exact normalization used by src/w4_correctness_utility.py.
    import re
    import string

    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def minmax(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("Cannot normalize an empty value list")
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi, rel_tol=0.0, abs_tol=1e-15):
        return [0.0] * len(values)
    return [(x - lo) / (hi - lo) for x in values]


def ndcg_at_k(query: str, question_id: str, retriever: Retriever,
              docs_by_question: dict[str, list[dict[str, Any]]], k: int = 10) -> float:
    ranked = retriever.retrieve(query=query, question_id=question_id,
                                top_k=k, excluded=None)
    docs = docs_by_question[question_id]
    supporting_ids = {
        d["doc_id"] for d in docs if bool(d.get("is_supporting", False))
    }
    relevance = [1 if d["doc_id"] in supporting_ids else 0 for d in ranked]
    dcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(relevance))
    ideal = sorted(
        [1 if d["doc_id"] in supporting_ids else 0 for d in docs],
        reverse=True,
    )[:k]
    idcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(ideal))
    if idcg == 0:
        raise ValueError(f"No supporting documents for question_id={question_id}")
    return dcg / idcg


def load_and_validate(root: Path, run_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    results_root = root / "hw2_results"
    run_dir = results_root / "full_10_question_baseline" / run_id
    prep_dir = run_dir / "ctu_preparation"
    w1_dir = prep_dir / "w1_validation"
    w4_dir = prep_dir / "w4_validation"

    interventions = read_jsonl(prep_dir / "interventions.jsonl")
    replays = read_jsonl(prep_dir / "counterfactual_replay" / "replay_results.jsonl")
    baseline_runs = read_jsonl(run_dir / "experiment_results.jsonl")
    w1_extractions = read_jsonl(w1_dir / "answer_extraction_pilot1.jsonl")
    w4_extractions = read_jsonl(w4_dir / "answer_extractions.jsonl")
    questions = read_json(results_root / "hotpotqa_selected_questions.json")
    documents = read_json(results_root / "hotpotqa_documents.json")

    def unique_index(rows: list[dict[str, Any]], key: str, label: str) -> dict[str, dict[str, Any]]:
        out = {}
        for row in rows:
            value = row[key]
            if value in out:
                raise ValueError(f"Duplicate {label}: {value}")
            out[value] = row
        return out

    replay_by_id = unique_index(replays, "intervention_id", "replay intervention_id")
    question_by_id = unique_index(questions, "question_id", "question_id")
    docs_by_id = unique_index(documents, "doc_id", "document doc_id")

    baseline_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in baseline_runs:
        if row.get("status") == "success" and row.get("answer") is not None:
            key = (row["question_id"], row["policy"])
            if key in baseline_by_key:
                raise ValueError(f"Duplicate successful baseline for {key}")
            baseline_by_key[key] = row

    # W1 provides baseline short answers keyed by (question, policy), and
    # also validates the raw baseline answer against the Run96c5 baseline.
    base_short_by_key: dict[tuple[str, str], str] = {}
    for row in w1_extractions:
        if row.get("status") not in ("completed", "success") or row.get("condition") != "baseline":
            continue
        short = row.get("short_answer") or row.get("short_answer_raw")
        if not isinstance(short, str) or not short.strip():
            continue
        key = (row["question_id"], row["policy"])
        baseline = baseline_by_key.get(key)
        if baseline is None:
            raise ValueError(f"W1 baseline extraction has no successful baseline: {key}")
        if row.get("raw_answer") != baseline.get("answer"):
            raise ValueError(f"W1 baseline raw answer mismatch for {key}")
        if key in base_short_by_key and base_short_by_key[key] != short.strip():
            raise ValueError(f"Conflicting W1 baseline short answers for {key}")
        base_short_by_key[key] = short.strip()

    # W4 contains removal short answers; validate raw answer against replay.
    removal_short_by_id: dict[str, str] = {}
    for row in w4_extractions:
        if row.get("status") not in ("completed", "success"):
            continue
        short = row.get("short_answer")
        if not isinstance(short, str) or not short.strip():
            continue
        iid = row["intervention_id"]
        replay = replay_by_id.get(iid)
        if replay is None:
            raise ValueError(f"W4 extraction has no matching replay: {iid}")
        if row.get("raw_answer") is not None and row["raw_answer"] != replay.get("answer"):
            raise ValueError(f"W4 removal raw answer mismatch for {iid}")
        if iid in removal_short_by_id and removal_short_by_id[iid] != short.strip():
            raise ValueError(f"Conflicting W4 removal short answers for {iid}")
        removal_short_by_id[iid] = short.strip()

    docs_by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in documents:
        docs_by_question[doc["question_id"]].append(doc)
    if set(docs_by_question) != set(question_by_id):
        raise ValueError("Question IDs in selected questions and document corpus differ")
    bad_doc_counts = {qid: len(ds) for qid, ds in docs_by_question.items() if len(ds) != 10}
    if bad_doc_counts:
        raise ValueError(f"Expected exactly 10 documents per question: {bad_doc_counts}")

    rows = []
    excluded = []
    seen_iids = set()
    for intervention in interventions:
        iid = intervention["intervention_id"]
        if iid in seen_iids:
            raise ValueError(f"Duplicate intervention ID: {iid}")
        seen_iids.add(iid)
        qid, policy = intervention["question_id"], intervention["policy"]
        replay = replay_by_id.get(iid)
        baseline = baseline_by_key.get((qid, policy))
        if replay is None or baseline is None:
            excluded.append({"intervention_id": iid,
                             "reason": "missing_replay" if replay is None else "missing_successful_baseline"})
            continue
        if replay.get("status") not in (None, "completed", "success"):
            excluded.append({"intervention_id": iid, "reason": f"replay_status_{replay.get('status')}"})
            continue
        if not isinstance(replay.get("answer"), str) or not replay["answer"].strip():
            excluded.append({"intervention_id": iid, "reason": "missing_replay_answer"})
            continue
        if not isinstance(intervention.get("baseline_next_query"), str) or not intervention["baseline_next_query"].strip():
            raise ValueError(f"Missing baseline_next_query for {iid}")
        cf_query = replay.get("first_replay_query")
        if not isinstance(cf_query, str) or not cf_query.strip():
            raise ValueError(f"Missing first_replay_query for {iid}")
        if (qid, policy) not in base_short_by_key:
            raise ValueError(f"Missing W1 baseline short answer for {(qid, policy)}")
        if iid not in removal_short_by_id:
            raise ValueError(f"Missing W4 removal short answer for {iid}")
        if qid not in question_by_id:
            raise ValueError(f"Question metadata missing for {qid}")
        if intervention["target_doc_id"] not in docs_by_id:
            raise ValueError(f"Target document missing from corpus: {intervention['target_doc_id']}")

        gold = question_by_id[qid]["answer"]
        baseline_short = base_short_by_key[(qid, policy)]
        removal_short = removal_short_by_id[iid]
        base_f1 = token_f1(baseline_short, gold)
        removal_f1 = token_f1(removal_short, gold)
        rows.append({
            "intervention_id": iid,
            "question_id": qid,
            "policy": policy,
            "intervention_round": intervention["intervention_round"],
            "target_doc_id": intervention["target_doc_id"],
            "target_doc_title": intervention.get("target_doc_title", ""),
            "is_supporting": bool(docs_by_id[intervention["target_doc_id"]].get("is_supporting", False)),
            "gold_answer": gold,
            "baseline_short_answer": baseline_short,
            "removal_short_answer": removal_short,
            "baseline_answer_f1": base_f1,
            "removal_answer_f1": removal_f1,
            "delta_answer": base_f1 - removal_f1,
            "baseline_next_query": intervention["baseline_next_query"],
            "counterfactual_next_query": cf_query,
        })

    if len(rows) != len(removal_short_by_id):
        # This catches orphaned extraction rows rather than silently ignoring them.
        valid_ids = {r["intervention_id"] for r in rows}
        orphaned = set(removal_short_by_id) - valid_ids
        if orphaned:
            raise ValueError(f"W4 extraction rows without eligible interventions: {sorted(orphaned)[:5]}")
    if not rows:
        raise ValueError("No eligible interventions after validation")

    context = {
        "run_dir": run_dir,
        "w4_dir": w4_dir,
        "docs_by_question": dict(docs_by_question),
        "excluded": excluded,
        "n_interventions_total": len(interventions),
        "n_replays": len(replays),
        "n_questions": len(question_by_id),
    }
    return rows, context


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        raise ValueError("Empty bootstrap distribution")
    pos = (len(sorted_values) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] * (hi - pos) + sorted_values[hi] * (pos - lo)


def cluster_bootstrap(rows: list[dict[str, Any]], n_bootstrap: int,
                      seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_question[row["question_id"]].append(row)
    qids = sorted(by_question)
    paired_qids = sorted(
        qid for qid, group in by_question.items()
        if {r["policy"] for r in group} >= set(POLICIES)
    )
    if not qids:
        raise ValueError("No question clusters available for bootstrap")

    distributions: dict[str, list[float]] = {
        f"mean_{p}": [] for p in POLICIES
    }
    distributions["mean_all"] = []
    distributions["difference_qd_minus_direct_paired"] = []

    for _ in range(n_bootstrap):
        sampled_qids = [rng.choice(qids) for _ in qids]
        sample = [r for qid in sampled_qids for r in by_question[qid]]
        distributions["mean_all"].append(statistics.mean(r["adapted_ctu"] for r in sample))
        for policy in POLICIES:
            subset = [r["adapted_ctu"] for r in sample if r["policy"] == policy]
            if subset:
                distributions[f"mean_{policy}"].append(statistics.mean(subset))

        if paired_qids:
            sampled_paired = [rng.choice(paired_qids) for _ in paired_qids]
            paired_sample = [r for qid in sampled_paired for r in by_question[qid]]
            direct = [r["adapted_ctu"] for r in paired_sample if r["policy"] == POLICIES[0]]
            qd = [r["adapted_ctu"] for r in paired_sample if r["policy"] == POLICIES[1]]
            if direct and qd:
                distributions["difference_qd_minus_direct_paired"].append(
                    statistics.mean(qd) - statistics.mean(direct)
                )

    summaries = []
    for metric, values in distributions.items():
        if not values:
            continue
        values.sort()
        summaries.append({
            "metric": metric,
            "bootstrap_unit": "question_id_cluster",
            "n_bootstrap_requested": n_bootstrap,
            "n_bootstrap_valid": len(values),
            "ci_95_low": percentile(values, 0.025),
            "ci_95_high": percentile(values, 0.975),
            "seed": seed,
            "paired_question_clusters": len(paired_qids) if "difference" in metric else "",
        })
    return summaries


def run_analysis(root: Path, run_id: str, k: int, n_bootstrap: int, seed: int) -> dict[str, Any]:
    rows, context = load_and_validate(root, run_id)
    retriever = (
        ProjectRetriever(context["docs_by_question"])
        if ProjectRetriever is not None
        else CompatibleBM25Retriever(context["docs_by_question"])
    )

    for row in rows:
        row["baseline_next_query_ndcg10"] = ndcg_at_k(
            row["baseline_next_query"], row["question_id"], retriever,
            context["docs_by_question"], k,
        )
        row["counterfactual_next_query_ndcg10"] = ndcg_at_k(
            row["counterfactual_next_query"], row["question_id"], retriever,
            context["docs_by_question"], k,
        )
        row["delta_next_query"] = (
            row["baseline_next_query_ndcg10"]
            - row["counterfactual_next_query_ndcg10"]
        )

    norm_answer = minmax([r["delta_answer"] for r in rows])
    norm_query = minmax([r["delta_next_query"] for r in rows])
    for i, row in enumerate(rows):
        row["normalized_delta_answer"] = norm_answer[i]
        row["normalized_delta_next_query"] = norm_query[i]
        row["adapted_ctu"] = (norm_answer[i] + norm_query[i]) / 2.0

    summary_rows = []
    for policy in (*POLICIES, "all"):
        subset = rows if policy == "all" else [r for r in rows if r["policy"] == policy]
        if not subset:
            continue
        summary_rows.append({
            "policy": policy,
            "n_interventions": len(subset),
            "n_questions": len({r["question_id"] for r in subset}),
            "mean_baseline_answer_f1": statistics.mean(r["baseline_answer_f1"] for r in subset),
            "mean_removal_answer_f1": statistics.mean(r["removal_answer_f1"] for r in subset),
            "mean_delta_answer": statistics.mean(r["delta_answer"] for r in subset),
            "mean_baseline_next_query_ndcg10": statistics.mean(r["baseline_next_query_ndcg10"] for r in subset),
            "mean_counterfactual_next_query_ndcg10": statistics.mean(r["counterfactual_next_query_ndcg10"] for r in subset),
            "mean_delta_next_query": statistics.mean(r["delta_next_query"] for r in subset),
            "mean_normalized_delta_answer": statistics.mean(r["normalized_delta_answer"] for r in subset),
            "mean_normalized_delta_next_query": statistics.mean(r["normalized_delta_next_query"] for r in subset),
            "mean_adapted_ctu": statistics.mean(r["adapted_ctu"] for r in subset),
        })

    bootstrap_rows = cluster_bootstrap(rows, n_bootstrap, seed)
    out_dir = context["run_dir"] / "ctu_preparation" / "adapted_ctu"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "adapted_ctu_components.csv", rows)
    write_csv(out_dir / "adapted_ctu_summary.csv", summary_rows)
    write_csv(out_dir / "adapted_ctu_bootstrap_ci.csv", bootstrap_rows)
    if context["excluded"]:
        write_csv(out_dir / "excluded_interventions.csv", context["excluded"])

    manifest = {
        "script": "src/adapted_ctu_analysis.py",
        "script_version": SCRIPT_VERSION,
        "run_id": run_id,
        "metric_name": "Adapted CTU (not official CTU)",
        "n_interventions_total": context["n_interventions_total"],
        "n_interventions_analyzed": len(rows),
        "n_excluded": len(context["excluded"]),
        "n_questions_in_corpus": context["n_questions"],
        "policy_counts": {p: sum(r["policy"] == p for r in rows) for p in POLICIES},
        "retrieval": {
            "method": "project src.retriever.Retriever (BM25Okapi)",
            "corpus": "10 selected HotpotQA paragraphs per question",
            "k": k,
            "relevance": "binary HotpotQA is_supporting label",
            "counterfactual_query_field": "replay_results.jsonl:first_replay_query",
        },
        "answer_utility": "HotpotQA token F1(baseline W1 short answer, gold) - token F1(W4 removal short answer, gold)",
        "normalization": "global min-max over all eligible interventions, separately per component",
        "aggregation": "equal-weight arithmetic mean of normalized answer and next-query deltas",
        "bootstrap": {
            "replicates": n_bootstrap,
            "unit": "question_id cluster",
            "seed": seed,
            "paired_policy_difference": "QD minus Direct, restricted to questions containing both policies",
        },
        "outputs": [
            "adapted_ctu_components.csv",
            "adapted_ctu_summary.csv",
            "adapted_ctu_bootstrap_ci.csv",
            *( ["excluded_interventions.csv"] if context["excluded"] else [] ),
        ],
        "caveats": [
            "This is an adapted operational metric, not the official CTU definition from the cited paper.",
            "nDCG is evaluated only over the selected 10 HotpotQA paragraphs per question, not a full-Wikipedia corpus.",
            "Binary relevance uses HotpotQA is_supporting labels; this does not identify a paragraph as bridge evidence.",
            "The first replay query is used as the counterfactual next-query text, including cases where the agent may be near termination.",
            "Global min-max scores depend on the intervention set and should not be compared across differently normalized runs.",
        ],
    }
    (out_dir / "adapted_ctu_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("ADAPTED CTU ANALYSIS COMPLETE")
    print(f"Run ID: {run_id}")
    print(f"Interventions analyzed: {len(rows)} / {context['n_interventions_total']}")
    print(f"Excluded: {len(context['excluded'])}")
    for row in summary_rows:
        print(f"{row['policy']}: N={row['n_interventions']}, questions={row['n_questions']}, "
              f"mean Adapted CTU={row['mean_adapted_ctu']:.6f}, "
              f"mean ΔAnswer={row['mean_delta_answer']:.6f}, "
              f"mean ΔQuery={row['mean_delta_next_query']:.6f}")
    print(f"Outputs: {out_dir}")
    return {"rows": rows, "summary": summary_rows, "bootstrap": bootstrap_rows,
            "manifest": manifest, "out_dir": out_dir}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if args.k <= 0 or args.bootstrap <= 0:
        parser.error("--k and --bootstrap must be positive integers")
    run_analysis(args.project_root.resolve(), args.run_id, args.k, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
