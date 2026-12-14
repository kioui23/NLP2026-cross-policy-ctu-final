#!/usr/bin/env python3
"""W4: correctness-based document-removal utility for Run96c5.

This script deliberately does NOT label its score as the paper's official CTU.
It computes a transparent correctness-based utility:
    utility(d) = F1(baseline short answer, gold) - F1(removal short answer, gold)
Positive values mean that removing the target document reduced answer F1.

Stages:
  --check    Validate inputs and report how many answer extractions are missing.
  --extract  Reuse W1 extractions and call the configured LLM only for missing
             counterfactual answers (checkpointed JSONL; safe to resume).
  --analyze  Compute EM/F1, utility by supporting label, and cross-policy
             correlation over shared supporting documents.

Run from the project root with: python -m src.w4_correctness_utility ...
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import string
import statistics
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_RUN_ID = "96c5b40d-d5a9-45da-8af0-5d998be18d34"
POLICIES = ("direct_iterative", "question_decomposition")
EXTRACTION_MODEL = "gemini-3.5-flash-lite"
EXTRACTION_TEMPERATURE = 0.0

ANSWER_EXTRACTION_PROMPT_TEMPLATE = """Extract the core answer from the following text.

Rules:
- Return only the answer itself.
- Do not include explanations.
- Do not include quotation marks.
- Preserve names, dates, and important details.
- If the text contains multiple possible answers, choose the
  answer that most directly addresses the original question.

Original question:
{question}

Generated answer:
{answer}
"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL: {path}:{line_no}") from exc
    return rows


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalize_answer(text: str) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_em(prediction: str, gold: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(gold))


def answer_f1(prediction: str, gold: str) -> float:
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


def load_inputs(root: Path, run_id: str) -> dict[str, Any]:
    results_root = root / "hw2_results"
    run_dir = results_root / "full_10_question_baseline" / run_id
    prep_dir = run_dir / "ctu_preparation"
    w1_dir = prep_dir / "w1_validation"
    w4_dir = prep_dir / "w4_validation"

    required = {
        "baseline": run_dir / "experiment_results.jsonl",
        "interventions": prep_dir / "interventions.jsonl",
        "replays": prep_dir / "counterfactual_replay" / "replay_results.jsonl",
        "questions": results_root / "hotpotqa_selected_questions.json",
        "documents": results_root / "hotpotqa_documents.json",
        "w1_extractions": w1_dir / "answer_extraction_pilot1.jsonl",
    }

    missing = [str(p) for p in required.values() if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required input files:\n" + "\n".join(missing)
        )

    return {
        "run_dir": run_dir,
        "prep_dir": prep_dir,
        "w1_dir": w1_dir,
        "w4_dir": w4_dir,
        "baseline": read_jsonl(required["baseline"]),
        "interventions": read_jsonl(required["interventions"]),
        "replays": read_jsonl(required["replays"]),
        "questions": json.loads(
            required["questions"].read_text(encoding="utf-8")
        ),
        "documents": json.loads(
            required["documents"].read_text(encoding="utf-8")
        ),
        "w1_extractions": read_jsonl(required["w1_extractions"]),
    }


def build_eligible(inputs: dict[str, Any]) -> dict[str, Any]:
    baseline_success = {
        (r["question_id"], r["policy"]): r
        for r in inputs["baseline"]
        if r.get("status") == "success" and r.get("answer") is not None
    }

    questions = {
        q["question_id"]: q for q in inputs["questions"]
    }

    docs = {
        d["doc_id"]: d for d in inputs["documents"]
    }

    replay_by_id = {}

    for r in inputs["replays"]:
        iid = r["intervention_id"]

        if iid in replay_by_id:
            raise ValueError(f"Duplicate replay intervention_id: {iid}")

        replay_by_id[iid] = r

    eligible = []
    excluded = []
    seen = set()

    for it in inputs["interventions"]:
        iid = it["intervention_id"]

        if iid in seen:
            raise ValueError(f"Duplicate intervention_id: {iid}")

        seen.add(iid)

        key = (it["question_id"], it["policy"])

        if key not in baseline_success:
            excluded.append({
                "intervention_id": iid,
                "reason": "baseline_policy_question_not_successful",
            })
            continue

        replay = replay_by_id.get(iid)

        if replay is None:
            excluded.append({
                "intervention_id": iid,
                "reason": "missing_replay",
            })
            continue

        if replay.get("status") not in (None, "completed", "success"):
            excluded.append({
                "intervention_id": iid,
                "reason": f"replay_status_{replay.get('status')}",
            })
            continue

        if (
            not isinstance(replay.get("answer"), str)
            or not replay["answer"].strip()
        ):
            excluded.append({
                "intervention_id": iid,
                "reason": "missing_replay_answer",
            })
            continue

        if it["question_id"] not in questions:
            raise KeyError(
                f"Question metadata missing: {it['question_id']}"
            )

        if it["target_doc_id"] not in docs:
            raise KeyError(
                f"Target document label missing: {it['target_doc_id']}"
            )

        eligible.append({
            "intervention": it,
            "replay": replay,
            "baseline": baseline_success[key],
            "question": questions[it["question_id"]],
            "document": docs[it["target_doc_id"]],
        })

    return {
        "eligible": eligible,
        "excluded": excluded,
        "baseline_success": baseline_success,
        "questions": questions,
        "documents": docs,
        "replay_by_id": replay_by_id,
    }


def load_reusable_w1_extractions(
    inputs: dict[str, Any],
    eligible: list[dict[str, Any]],
) -> tuple[dict, dict]:

    base_by_key: dict[tuple[str, str], str] = {}
    removal_by_id: dict[str, str] = {}

    replay_by_id = {
        x["intervention"]["intervention_id"]: x["replay"]
        for x in eligible
    }

    baseline_by_key = {
        (
            x["intervention"]["question_id"],
            x["intervention"]["policy"],
        ): x["baseline"]
        for x in eligible
    }

    for row in inputs["w1_extractions"]:
        if row.get("status") not in ("completed", "success"):
            continue

        short = row.get("short_answer") or row.get("short_answer_raw")

        if not isinstance(short, str) or not short.strip():
            continue

        condition = row.get("condition")

        if condition == "baseline":
            key = (row["question_id"], row["policy"])

            if (
                key in baseline_by_key
                and row.get("raw_answer")
                != baseline_by_key[key].get("answer")
            ):
                raise ValueError(
                    f"W1 baseline raw answer does not match Run baseline for {key}"
                )

            if key in base_by_key and base_by_key[key] != short:
                raise ValueError(
                    f"Conflicting W1 baseline extractions for {key}"
                )

            base_by_key[key] = short.strip()

        elif condition == "removal":
            iid = row["intervention_id"]

            if (
                iid in replay_by_id
                and row.get("raw_answer")
                != replay_by_id[iid].get("answer")
            ):
                raise ValueError(
                    f"W1 removal raw answer does not match replay for {iid}"
                )

            if iid in removal_by_id and removal_by_id[iid] != short:
                raise ValueError(
                    f"Conflicting W1 removal extractions for {iid}"
                )

            removal_by_id[iid] = short.strip()

    required_baselines = {
        (
            x["intervention"]["question_id"],
            x["intervention"]["policy"],
        )
        for x in eligible
    }

    missing_baselines = required_baselines - set(base_by_key)

    if missing_baselines:
        raise ValueError(
            f"W1 baseline extraction missing for: {sorted(missing_baselines)}"
        )

    return base_by_key, removal_by_id


def check_stage(
    inputs: dict[str, Any],
    built: dict[str, Any],
) -> None:

    eligible = built["eligible"]

    _, removal_w1 = load_reusable_w1_extractions(inputs, eligible)

    extraction_path = inputs["w4_dir"] / "answer_extractions.jsonl"

    cached = {
        r.get("intervention_id"): r.get("short_answer")
        for r in read_jsonl(extraction_path)
        if (
            r.get("status") in ("completed", "success")
            and r.get("short_answer")
        )
    }

    have = set(removal_w1) | set(cached)

    needed = {
        x["intervention"]["intervention_id"]
        for x in eligible
    }

    missing = needed - have

    print("W4 INPUT CHECK")
    print("=" * 60)

    print(f"Interventions in file: {len(inputs['interventions'])}")
    print(f"Eligible intervention/replay pairs: {len(eligible)}")
    print(f"Excluded: {len(built['excluded'])}")

    print("Eligible by policy:")

    for p in POLICIES:
        subset = [
            x for x in eligible
            if x["intervention"]["policy"] == p
        ]
        print(f"  {p}: {len(subset)}")

    print(
        "Reusable W1 baseline extractions: "
        f"{len({(x['intervention']['question_id'], x['intervention']['policy']) for x in eligible})}"
    )

    print(
        "Reusable W1 removal extractions: "
        f"{len(set(removal_w1) & needed)}"
    )

    print(
        "Cached W4 removal extractions: "
        f"{len(set(cached) & needed)}"
    )

    print(f"New LLM extractions required: {len(missing)}")

    print("Target labels:")

    for p in POLICIES:
        sub = [
            x for x in eligible
            if x["intervention"]["policy"] == p
        ]

        n_sup = sum(
            bool(x["document"].get("is_supporting", False))
            for x in sub
        )

        print(
            f"  {p}: supporting={n_sup}, "
            f"non-supporting={len(sub) - n_sup}"
        )

    print(
        "Question types:",
        dict(Counter(x["question"]["type"] for x in eligible)),
    )

    if built["excluded"]:
        print("Exclusions:")

        for row in built["excluded"]:
            print(" ", row)


def extraction_stage(
    inputs: dict[str, Any],
    built: dict[str, Any],
) -> None:

    from src.llm_utils import clean_extracted_answer, generate_llm

    eligible = built["eligible"]

    _, removal_w1 = load_reusable_w1_extractions(inputs, eligible)

    out_dir = inputs["w4_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "answer_extractions.jsonl"

    cached_rows = read_jsonl(out_path)

    cached = {
        r["intervention_id"]: r
        for r in cached_rows
        if (
            r.get("status") in ("completed", "success")
            and r.get("short_answer")
        )
    }

    execution_id = f"w4-answer-extraction-{uuid.uuid4()}"

    # Persist the exact W1-reused extraction source so every final metric is auditable.
    for item in eligible:
        it = item["intervention"]
        iid = it["intervention_id"]

        if iid in removal_w1 and iid not in cached:
            append_jsonl(out_path, {
                "intervention_id": iid,
                "question_id": it["question_id"],
                "policy": it["policy"],
                "answer_type": "removal",
                "raw_answer": item["replay"]["answer"],
                "short_answer": removal_w1[iid],
                "status": "completed",
                "source": "reused_w1_answer_extraction_pilot1",
                "call_id": None,
            })

            cached[iid] = {
                "short_answer": removal_w1[iid],
                "status": "completed",
            }

    pending = [
        x for x in eligible
        if x["intervention"]["intervention_id"] not in cached
    ]

    print(
        f"W4 answer extraction: {len(pending)} new LLM calls required."
    )

    for index, item in enumerate(pending, 1):
        it = item["intervention"]
        iid = it["intervention_id"]

        prompt = ANSWER_EXTRACTION_PROMPT_TEMPLATE.format(
            question=item["question"]["question"],
            answer=item["replay"]["answer"],
        )

        try:
            raw, call_id = generate_llm(
                prompt=prompt,
                execution_id=execution_id,
                policy=it["policy"],
                task="w4_counterfactual_answer_extraction",
                question_id=it["question_id"],
                max_output_tokens=128,
            )

            short = clean_extracted_answer(raw)

            if not short:
                raise ValueError("Empty cleaned short answer")

            record = {
                "intervention_id": iid,
                "question_id": it["question_id"],
                "policy": it["policy"],
                "answer_type": "removal",
                "raw_answer": item["replay"]["answer"],
                "extraction_raw": raw,
                "short_answer": short,
                "status": "completed",
                "source": "new_w4_llm_extraction",
                "call_id": call_id,
                "execution_id": execution_id,
            }

            append_jsonl(out_path, record)
            cached[iid] = record

            print(f"[{index}/{len(pending)}] completed {iid}")

        except Exception as exc:
            append_jsonl(out_path, {
                "intervention_id": iid,
                "question_id": it["question_id"],
                "policy": it["policy"],
                "answer_type": "removal",
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "execution_id": execution_id,
            })

            print(
                f"[{index}/{len(pending)}] FAILED {iid}: "
                f"{type(exc).__name__}: {exc}"
            )

    final_cached = {
        r["intervention_id"]
        for r in read_jsonl(out_path)
        if (
            r.get("status") in ("completed", "success")
            and r.get("short_answer")
        )
    }

    expected = {
        x["intervention"]["intervention_id"]
        for x in eligible
    }

    print(
        f"Extraction complete: {len(final_cached & expected)}/{len(expected)}"
    )

    if expected - final_cached:
        print(
            "Still missing extractions:",
            len(expected - final_cached),
            "— rerun --extract to resume.",
        )


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def cluster_bootstrap_mean(
    rows: list[dict[str, Any]],
    value_key: str,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> tuple[float | None, float | None]:

    by_q = defaultdict(list)

    for row in rows:
        by_q[row["question_id"]].append(
            float(row[value_key])
        )

    qids = sorted(by_q)

    if len(qids) < 2:
        return None, None

    rng = random.Random(seed)
    estimates = []

    for _ in range(n_bootstrap):
        sampled_qids = [
            rng.choice(qids)
            for _ in qids
        ]

        sampled_values = [
            value
            for qid in sampled_qids
            for value in by_q[qid]
        ]

        estimates.append(mean(sampled_values))

    estimates.sort()

    lo = estimates[
        int(0.025 * (len(estimates) - 1))
    ]
    hi = estimates[
        int(0.975 * (len(estimates) - 1))
    ]

    return lo, hi


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(
        range(len(values)),
        key=lambda i: values[i],
    )

    ranks = [0.0] * len(values)
    i = 0

    while i < len(order):
        j = i

        while (
            j + 1 < len(order)
            and values[order[j + 1]] == values[order[i]]
        ):
            j += 1

        rank = (i + j) / 2 + 1

        for k in range(i, j + 1):
            ranks[order[k]] = rank

        i = j + 1

    return ranks


def pearson(
    x: list[float],
    y: list[float],
) -> float | None:

    if len(x) < 2:
        return None

    mx, my = mean(x), mean(y)

    dx = sum((v - mx) ** 2 for v in x)
    dy = sum((v - my) ** 2 for v in y)

    if dx == 0 or dy == 0:
        return None

    return (
        sum((a - mx) * (b - my) for a, b in zip(x, y))
        / math.sqrt(dx * dy)
    )


def spearman(
    x: list[float],
    y: list[float],
) -> float | None:

    if len(x) < 2:
        return None

    return pearson(
        average_ranks(x),
        average_ranks(y),
    )


def analysis_stage(
    inputs: dict[str, Any],
    built: dict[str, Any],
    n_bootstrap: int,
) -> None:

    eligible = built["eligible"]

    base_by_key, _ = load_reusable_w1_extractions(
        inputs,
        eligible,
    )

    extraction_path = inputs["w4_dir"] / "answer_extractions.jsonl"
    extraction_rows = read_jsonl(extraction_path)

    removal_by_id = {}

    replay_by_id = {
        x["intervention"]["intervention_id"]: x["replay"]
        for x in eligible
    }

    for row in extraction_rows:
        if (
            row.get("status") in ("completed", "success")
            and row.get("short_answer")
        ):
            iid = row["intervention_id"]

            if (
                iid in replay_by_id
                and row.get("raw_answer") is not None
            ):
                if (
                    row["raw_answer"]
                    != replay_by_id[iid].get("answer")
                ):
                    raise ValueError(
                        f"Cached extraction raw answer does not match replay for {iid}"
                    )

            removal_by_id[iid] = row["short_answer"].strip()

    expected = {
        x["intervention"]["intervention_id"]
        for x in eligible
    }

    missing = expected - set(removal_by_id)

    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} removal extractions. Run --extract first."
        )

    records = []

    for item in eligible:
        it = item["intervention"]
        replay = item["replay"]
        question = item["question"]
        doc = item["document"]

        iid = it["intervention_id"]

        baseline_short = base_by_key[
            (it["question_id"], it["policy"])
        ]

        removal_short = removal_by_id[iid]
        gold = question["answer"]

        base_em = answer_em(baseline_short, gold)
        removal_em = answer_em(removal_short, gold)

        base_f1 = answer_f1(baseline_short, gold)
        removal_f1 = answer_f1(removal_short, gold)

        supporting = bool(doc.get("is_supporting", False))

        records.append({
            "intervention_id": iid,
            "question_id": it["question_id"],
            "question_type": question.get("type", "unknown"),
            "policy": it["policy"],
            "intervention_round": it["intervention_round"],
            "target_doc_id": it["target_doc_id"],
            "target_doc_title": it.get(
                "target_doc_title",
                doc.get("title", ""),
            ),
            "is_supporting": supporting,
            "evidence_group": (
                "supporting" if supporting else "non_supporting"
            ),
            "baseline_short_answer": baseline_short,
            "removal_short_answer": removal_short,
            "gold_answer": gold,
            "baseline_em": base_em,
            "removal_em": removal_em,
            "delta_em": base_em - removal_em,
            "baseline_f1": base_f1,
            "removal_f1": removal_f1,
            "delta_f1_utility": base_f1 - removal_f1,
            "em_transition": (
                "correct_to_incorrect"
                if base_em == 1 and removal_em == 0
                else "incorrect_to_correct"
                if base_em == 0 and removal_em == 1
                else "correct_to_correct"
                if base_em == 1 and removal_em == 1
                else "incorrect_to_incorrect"
            ),
        })

    out_dir = inputs["w4_dir"]

    write_csv(
        out_dir / "intervention_correctness_utility.csv",
        records,
    )

    summary = []

    for policy in POLICIES:
        for evidence_group in (
            "supporting",
            "non_supporting",
        ):
            subset = [
                r for r in records
                if (
                    r["policy"] == policy
                    and r["evidence_group"] == evidence_group
                )
            ]

            if not subset:
                continue

            ci_lo, ci_hi = cluster_bootstrap_mean(
                subset,
                "delta_f1_utility",
                n_bootstrap=n_bootstrap,
            )

            transitions = Counter(
                r["em_transition"]
                for r in subset
            )

            summary.append({
                "policy": policy,
                "target_type": evidence_group,
                "n_interventions": len(subset),
                "n_questions": len({
                    r["question_id"] for r in subset
                }),
                "baseline_em": mean([
                    r["baseline_em"] for r in subset
                ]),
                "removal_em": mean([
                    r["removal_em"] for r in subset
                ]),
                "baseline_f1": mean([
                    r["baseline_f1"] for r in subset
                ]),
                "removal_f1": mean([
                    r["removal_f1"] for r in subset
                ]),
                "mean_delta_f1_utility": mean([
                    r["delta_f1_utility"] for r in subset
                ]),
                "delta_f1_cluster_bootstrap_95ci_low": ci_lo,
                "delta_f1_cluster_bootstrap_95ci_high": ci_hi,
                "positive_utility_rate": mean([
                    float(r["delta_f1_utility"] > 0)
                    for r in subset
                ]),
                "correct_to_incorrect": transitions[
                    "correct_to_incorrect"
                ],
                "incorrect_to_correct": transitions[
                    "incorrect_to_correct"
                ],
                "correct_to_correct": transitions[
                    "correct_to_correct"
                ],
                "incorrect_to_incorrect": transitions[
                    "incorrect_to_incorrect"
                ],
            })

    write_csv(
        out_dir / "supporting_label_utility_summary.csv",
        summary,
    )

    question_rows = []

    for (qid, policy, group), subset in _group_records(
        records,
        ("question_id", "policy", "evidence_group"),
    ).items():

        question_rows.append({
            "question_id": qid,
            "question_type": subset[0]["question_type"],
            "policy": policy,
            "target_type": group,
            "n_interventions": len(subset),
            "mean_delta_f1_utility": mean([
                r["delta_f1_utility"] for r in subset
            ]),
            "em_drop_count": sum(
                r["em_transition"] == "correct_to_incorrect"
                for r in subset
            ),
            "em_gain_count": sum(
                r["em_transition"] == "incorrect_to_correct"
                for r in subset
            ),
        })

    write_csv(
        out_dir / "question_level_utility.csv",
        question_rows,
    )

    # Compare supporting and non-supporting document utility.
    # Bootstrap resampling is performed at the question level.
    comparison_rows = []

    for policy_name in [*POLICIES, "combined"]:
        subset = [
            r for r in records
            if policy_name == "combined" or r["policy"] == policy_name
        ]

        supporting = [
            r for r in subset
            if r["evidence_group"] == "supporting"
        ]
        non_supporting = [
            r for r in subset
            if r["evidence_group"] == "non_supporting"
        ]

        if not supporting or not non_supporting:
            continue

        supporting_mean = mean([
            r["delta_f1_utility"] for r in supporting
        ])
        non_supporting_mean = mean([
            r["delta_f1_utility"] for r in non_supporting
        ])

        by_q = defaultdict(list)
        for r in subset:
            by_q[r["question_id"]].append(r)

        qids = sorted(by_q)
        rng = random.Random(42)
        bootstrap_differences = []

        if len(qids) >= 2:
            for _ in range(n_bootstrap):
                sampled_qids = [
                    rng.choice(qids) for _ in qids
                ]
                sampled_rows = [
                    r for qid in sampled_qids
                    for r in by_q[qid]
                ]

                s_values = [
                    r["delta_f1_utility"] for r in sampled_rows
                    if r["evidence_group"] == "supporting"
                ]
                n_values = [
                    r["delta_f1_utility"] for r in sampled_rows
                    if r["evidence_group"] == "non_supporting"
                ]

                if s_values and n_values:
                    bootstrap_differences.append(
                        mean(s_values) - mean(n_values)
                    )

        bootstrap_differences.sort()
        ci_lo = (
            bootstrap_differences[int(0.025 * (len(bootstrap_differences) - 1))]
            if bootstrap_differences else None
        )
        ci_hi = (
            bootstrap_differences[int(0.975 * (len(bootstrap_differences) - 1))]
            if bootstrap_differences else None
        )

        comparison_rows.append({
            "policy": policy_name,
            "n_questions": len(qids),
            "n_supporting": len(supporting),
            "n_non_supporting": len(non_supporting),
            "supporting_mean_utility": supporting_mean,
            "non_supporting_mean_utility": non_supporting_mean,
            "utility_difference": supporting_mean - non_supporting_mean,
            "bootstrap_95ci_low": ci_lo,
            "bootstrap_95ci_high": ci_hi,
            "valid_bootstrap_replicates": len(bootstrap_differences),
        })

    write_csv(
        out_dir / "supporting_vs_non_supporting_bootstrap.csv",
        comparison_rows,
    )

    # Cross-policy transfer is assessed only on identical gold-supporting target docs.
    by_key = {}

    for r in records:
        if r["is_supporting"]:
            by_key[
                (r["question_id"], r["target_doc_id"], r["policy"])
            ] = r

    paired = []

    for (qid, doc_id, policy), row in by_key.items():
        if policy != "direct_iterative":
            continue

        other = by_key.get(
            (qid, doc_id, "question_decomposition")
        )

        if other is not None:
            paired.append({
                "question_id": qid,
                "question_type": row["question_type"],
                "target_doc_id": doc_id,
                "target_doc_title": row["target_doc_title"],
                "direct_utility": row["delta_f1_utility"],
                "qd_utility": other["delta_f1_utility"],
            })

    write_csv(
        out_dir / "shared_supporting_document_utility.csv",
        paired,
    )

    transfer_summary = []

    for subset_name, subset in (
        ("all_shared_supporting", paired),
        (
            "bridge_question_supporting",
            [
                r for r in paired
                if r["question_type"] == "bridge"
            ],
        ),
    ):

        x = [r["direct_utility"] for r in subset]
        y = [r["qd_utility"] for r in subset]

        rho = spearman(x, y)

        qids = sorted({
            r["question_id"] for r in subset
        })

        rng = random.Random(42)
        boots = []

        if len(qids) >= 2:
            by_q = {
                q: [
                    r for r in subset
                    if r["question_id"] == q
                ]
                for q in qids
            }

            for _ in range(n_bootstrap):
                sample_q = [
                    rng.choice(qids)
                    for _ in qids
                ]

                sampled_rows = [
                    row
                    for q in sample_q
                    for row in by_q[q]
                ]

                value = spearman(
                    [
                        r["direct_utility"]
                        for r in sampled_rows
                    ],
                    [
                        r["qd_utility"]
                        for r in sampled_rows
                    ],
                )

                if value is not None and math.isfinite(value):
                    boots.append(value)

        boots.sort()

        lo = (
            boots[int(0.025 * (len(boots) - 1))]
            if boots else None
        )

        hi = (
            boots[int(0.975 * (len(boots) - 1))]
            if boots else None
        )

        transfer_summary.append({
            "subset": subset_name,
            "n_shared_documents": len(subset),
            "n_questions": len(qids),
            "spearman_rho": rho,
            "question_cluster_bootstrap_95ci_low": lo,
            "question_cluster_bootstrap_95ci_high": hi,
            "valid_bootstrap_replicates": len(boots),
        })

    write_csv(
        out_dir / "supporting_document_transfer_summary.csv",
        transfer_summary,
    )

    # Rank bridge-question supporting targets by mean utility across policies.
    bridge_rows = [
        r for r in records
        if (
            r["question_type"] == "bridge"
            and r["is_supporting"]
        )
    ]

    by_doc = defaultdict(list)

    for r in bridge_rows:
        by_doc[
            (
                r["question_id"],
                r["target_doc_id"],
                r["target_doc_title"],
            )
        ].append(r)

    bridge_doc_summary = []

    for (qid, doc_id, title), subset in by_doc.items():
        by_policy = {
            r["policy"]: r["delta_f1_utility"]
            for r in subset
        }

        bridge_doc_summary.append({
            "question_id": qid,
            "target_doc_id": doc_id,
            "target_doc_title": title,
            "available_policies": ";".join(
                sorted(by_policy)
            ),
            "direct_utility": by_policy.get("direct_iterative"),
            "qd_utility": by_policy.get("question_decomposition"),
            "mean_available_policy_utility": mean(
                list(by_policy.values())
            ),
        })

    bridge_doc_summary.sort(
        key=lambda r: (
            r["mean_available_policy_utility"] is None,
            -(r["mean_available_policy_utility"] or 0),
        )
    )

    write_csv(
        out_dir / "bridge_question_supporting_document_utility.csv",
        bridge_doc_summary,
    )

    exclusions = built["excluded"]

    manifest = {
        "run_id": inputs["run_dir"].name,
        "metric_name": "correctness_based_document_removal_utility",
        "answer_extraction_model": EXTRACTION_MODEL,
        "answer_extraction_temperature": EXTRACTION_TEMPERATURE,
        "answer_extraction_prompt_template": ANSWER_EXTRACTION_PROMPT_TEMPLATE,
        "definition": (
            "baseline short-answer token F1 minus removal short-answer "
            "token F1; positive values mean removal reduced answer correctness"
        ),
        "not_official_ctu": True,
        "interventions_in_source": len(inputs["interventions"]),
        "eligible_completed_replays": len(records),
        "excluded_interventions": exclusions,
        "eligible_by_policy": dict(
            Counter(r["policy"] for r in records)
        ),
        "supporting_label_counts": {
            policy: {
                label: sum(
                    r["policy"] == policy
                    and r["evidence_group"] == label
                    for r in records
                )
                for label in (
                    "supporting",
                    "non_supporting",
                )
            }
            for policy in POLICIES
        },
        "question_counts_by_policy": {
            policy: len({
                r["question_id"]
                for r in records
                if r["policy"] == policy
            })
            for policy in POLICIES
        },
        "bootstrap_replicates": n_bootstrap,
        "bootstrap_unit": "question",
        "files": [
            "answer_extractions.jsonl",
            "intervention_correctness_utility.csv",
            "supporting_label_utility_summary.csv",
            "question_level_utility.csv",
            "shared_supporting_document_utility.csv",
            "supporting_document_transfer_summary.csv",
            "bridge_question_supporting_document_utility.csv",
            "supporting_vs_non_supporting_bootstrap.csv",
        ],
    }

    (
        out_dir / "w4_manifest.json"
    ).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("W4 ANALYSIS COMPLETE")
    print(f"Eligible interventions: {len(records)}")

    print(
        "By policy:",
        dict(Counter(r["policy"] for r in records)),
    )

    print("By evidence group:")

    for row in summary:
        print(row)

    print("Cross-policy supporting-document transfer:")

    for row in transfer_summary:
        print(row)

    print("Outputs:", out_dir)


def _group_records(
    records: list[dict[str, Any]],
    keys: tuple[str, ...],
) -> dict[tuple, list[dict[str, Any]]]:

    groups = defaultdict(list)

    for row in records:
        groups[
            tuple(row[k] for k in keys)
        ].append(row)

    return groups


def main() -> None:
    parser = argparse.ArgumentParser(
        description="W4 correctness-based document utility"
    )

    parser.add_argument(
        "--project-root",
        default=".",
    )

    parser.add_argument(
        "--run-id",
        default=DEFAULT_RUN_ID,
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate inputs; no API calls",
    )

    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract missing counterfactual short answers using the configured LLM",
    )

    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Compute correctness-based utility tables",
    )

    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
    )

    args = parser.parse_args()

    if not (args.check or args.extract or args.analyze):
        parser.error(
            "Choose at least one of --check, --extract, or --analyze"
        )

    root = Path(args.project_root).resolve()

    inputs = load_inputs(root, args.run_id)
    built = build_eligible(inputs)

    if args.check:
        check_stage(inputs, built)

    if args.extract:
        extraction_stage(inputs, built)

    if args.analyze:
        analysis_stage(
            inputs,
            built,
            args.bootstrap,
        )


if __name__ == "__main__":
    main()