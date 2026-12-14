#!/usr/bin/env python3
"""Create a deterministic, question-policy-stratified pilot sample for W1 controls."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

DEFAULT_RUN_ID = "96c5b40d-d5a9-45da-8af0-5d998be18d34"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    run_dir = root / "hw2_results" / "full_10_question_baseline" / args.run_id
    replay_dir = run_dir / "ctu_preparation" / "counterfactual_replay"
    interventions = read_jsonl(run_dir / "ctu_preparation" / "interventions.jsonl")
    removal_results = read_jsonl(replay_dir / "replay_results.jsonl")
    completed_ids = {
        row.get("intervention_id") for row in removal_results
        if row.get("status") == "completed" and row.get("intervention_id")
    }

    grouped = {}
    for item in interventions:
        iid = item.get("intervention_id")
        if iid not in completed_ids:
            continue
        key = (item.get("question_id"), item.get("policy"))
        grouped.setdefault(key, []).append(item)

    if not grouped:
        raise SystemExit("No interventions have completed removal replay results.")

    rng = random.Random(args.seed)
    chosen = []
    round_counts = Counter()
    strata = list(sorted(grouped))
    rng.shuffle(strata)
    for key in strata:
        candidates = grouped[key]
        available_rounds = sorted({row.get("intervention_round") for row in candidates})
        least_used = min(round_counts.get(round_num, 0) for round_num in available_rounds)
        balanced_rounds = [
            round_num for round_num in available_rounds
            if round_counts.get(round_num, 0) == least_used
        ]
        selected_round = rng.choice(balanced_rounds)
        round_candidates = [
            row for row in candidates
            if row.get("intervention_round") == selected_round
        ]
        selected = rng.choice(sorted(round_candidates, key=lambda row: row["intervention_id"]))
        chosen.append(selected)
        round_counts[selected_round] += 1

    expected_strata = len(grouped)
    if len(chosen) != expected_strata:
        raise SystemExit("Internal sampling error: not exactly one item per stratum.")

    output_dir = run_dir / "ctu_preparation" / "w1_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    ids_path = output_dir / "control_pilot_ids.txt"
    manifest_path = output_dir / "control_pilot_manifest.json"

    ids_path.write_text(
        "# One completed removal intervention per available question-policy stratum.\n"
        + "\n".join(row["intervention_id"] for row in chosen)
        + "\n",
        encoding="utf-8",
    )

    round_counts = Counter(row.get("intervention_round") for row in chosen)
    policy_counts = Counter(row.get("policy") for row in chosen)
    manifest = {
        "run_id": args.run_id,
        "seed": args.seed,
        "sampling_unit": "one intervention per available (question_id, policy) stratum",
        "selection_rule": "uniform random choice among interventions with completed removal replay",
        "selected_count": len(chosen),
        "available_question_policy_strata": len(grouped),
        "policy_counts": dict(policy_counts),
        "intervention_round_counts": dict(sorted(round_counts.items(), key=lambda x: str(x[0]))),
        "selected": [
            {
                "intervention_id": row["intervention_id"],
                "question_id": row["question_id"],
                "policy": row["policy"],
                "intervention_round": row.get("intervention_round"),
                "target_doc_id": row.get("target_doc_id"),
                "target_doc_title": row.get("target_doc_title"),
            }
            for row in chosen
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("W1 CONTROL PILOT SAMPLE CREATED")
    print("Run ID:", args.run_id)
    print("Completed removal interventions available:", len(completed_ids))
    print("Question-policy strata selected:", len(chosen))
    print("Policy counts:", dict(policy_counts))
    print("Intervention-round counts:", dict(round_counts))
    print("IDs file:", ids_path.relative_to(root))
    print("Manifest:", manifest_path.relative_to(root))
    print("No API calls were made.")


if __name__ == "__main__":
    main()
