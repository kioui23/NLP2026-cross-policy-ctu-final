#!/usr/bin/env python3
"""Run Run96c5 counterfactual replay under removal or restored-target control.

Dry-run by default. Use --execute to make Gemini/API calls.
The removal condition resumes the historical replay_results.jsonl checkpoint.
The control condition writes to separate control_* files.
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ID = "96c5b40d-d5a9-45da-8af0-5d998be18d34"
POLICY_A = "direct_iterative"
POLICY_B = "question_decomposition"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl_line(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        f.flush()


def reconstruct_questions(experiment_records):
    """Recover the original 10 question texts from successful Run96c5 records."""
    questions = {}
    for row in experiment_records:
        if row.get("status") != "success":
            continue
        qid = row.get("question_id")
        question = row.get("question")
        if qid and question:
            previous = questions.get(qid)
            if previous is not None and previous != question:
                raise ValueError(f"Inconsistent question text for {qid}")
            questions[qid] = question
    return [
        {"question_id": qid, "question": question}
        for qid, question in sorted(questions.items())
    ]


def reconstruct_clean_events(experiment_records):
    """Rebuild only the baseline QD query events consumed by replay_policy_b."""
    events = []
    for row in experiment_records:
        if row.get("status") != "success" or row.get("policy") != POLICY_B:
            continue
        qid = row["question_id"]
        for rr in row.get("round_records") or []:
            events.append({
                "question_id": qid,
                "policy": POLICY_B,
                "event_type": "query_generation",
                "round": rr.get("round"),
                "subquestion_id": rr.get("subquestion_id"),
            })
    return events


def build_document_lookup(interventions):
    """Recover target document bodies embedded in other interventions."""
    lookup = {}
    for intervention in interventions:
        for field in ("prefix_documents", "sibling_documents"):
            for doc in intervention.get(field, []):
                doc_id = doc.get("doc_id")
                if not doc_id:
                    continue
                previous = lookup.get(doc_id)
                if previous is not None and previous != doc:
                    raise ValueError(f"Conflicting embedded document copies: {doc_id}")
                lookup[doc_id] = doc
    return lookup


def rebuild_corpus_from_hotpotqa(output_dir, expected_question_ids):
    """Recreate the selected-question corpus using the project's fixed loader."""
    from src.data_loader import load_hotpotqa
    from src.document_processor import extract_documents, save_documents

    experiment_data, selected_questions, _ = load_hotpotqa(
        output_dir=output_dir
    )
    actual_ids = {q["question_id"] for q in selected_questions}
    if actual_ids != set(expected_question_ids):
        raise ValueError(
            "Re-downloaded HotpotQA selection does not match Run96c5. "
            "Do not use this corpus for replay."
        )
    all_documents = extract_documents(experiment_data)
    save_documents(all_documents, output_dir)
    return all_documents


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--condition", choices=["removal", "control"], default="removal",
                    help="removal omits the target; control restores it to initial evidence.")
    ap.add_argument("--execute", action="store_true",
                    help="Actually call the LLM API. Omitted means dry-run.")
    ap.add_argument("--rebuild-corpus", action="store_true",
                    help="Re-download the fixed HotpotQA selection and rebuild its BM25 corpus if missing during execution.")
    ap.add_argument("--prepare-corpus", action="store_true",
                    help="Rebuild and validate the Run96c5 HotpotQA corpus, then exit without API calls.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Limit interventions for a small test; 0 means all.")
    ap.add_argument("--policy", choices=[POLICY_A, POLICY_B, "both"], default="both")
    ap.add_argument("--intervention-ids-file", type=Path, default=None,
                    help="Optional newline-separated intervention IDs to execute.")
    ap.add_argument("--replicate-id", default=None,
                    help="Optional unique replicate label; supported for control runs only.")
    args = ap.parse_args()

    if args.replicate_id is not None:
        if args.condition != "control":
            raise SystemExit("--replicate-id can only be used with --condition control.")
        if not args.replicate_id or any(
            not (ch.isalnum() or ch in "_-") for ch in args.replicate_id
        ):
            raise SystemExit("--replicate-id may contain only letters, digits, '_' and '-'.")
        
    run_dir = ROOT / "hw2_results" / "full_10_question_baseline" / args.run_id
    prep_dir = run_dir / "ctu_preparation"
    intervention_path = prep_dir / "interventions.jsonl"
    experiment_path = run_dir / "experiment_results.jsonl"
    docs_path = ROOT / "hw2_results" / "hotpotqa_documents.json"

    for required in (intervention_path, experiment_path):
        if not required.exists():
            raise SystemExit(f"Missing required Run96c5 input: {required}")

    interventions = read_jsonl(intervention_path)
    experiment_records = read_jsonl(experiment_path)
    if not interventions or not experiment_records:
        raise SystemExit("Run96c5 intervention or experiment-results file is empty.")

    selected_questions = reconstruct_questions(experiment_records)
    if len(selected_questions) != 10:
        raise SystemExit(
            f"Expected 10 unique Run96c5 questions; reconstructed {len(selected_questions)}."
        )

    clean_events = reconstruct_clean_events(experiment_records)
    document_lookup = build_document_lookup(interventions)

    # Recover each target's original position within its baseline retrieval round.
    baseline_round_order = {}
    for row in experiment_records:
        if row.get("status") != "success":
            continue
        round_records = row.get("round_records") or []
        if row.get("policy") == POLICY_A:
            for rr in round_records:
                key = (row["question_id"], row["policy"], rr.get("round"))
                baseline_round_order[key] = rr.get("retrieved_doc_ids") or []
        elif row.get("policy") == POLICY_B:
            # Run96c5 QD round_records store num_new_documents, while the
            # ordered document IDs are stored once in retrieved_doc_ids.
            flat_ids = row.get("retrieved_doc_ids") or []
            cursor = 0
            for rr in sorted(round_records, key=lambda item: item.get("round", 0)):
                count = rr.get("num_new_documents")
                if not isinstance(count, int) or count < 0:
                    raise SystemExit(
                        f"Invalid QD num_new_documents for {row['question_id']} "
                        f"round {rr.get('round')}"
                    )
                key = (row["question_id"], row["policy"], rr.get("round"))
                baseline_round_order[key] = flat_ids[cursor:cursor + count]
                cursor += count
            if cursor != len(flat_ids):
                raise SystemExit(
                    f"QD round document counts do not match retrieved_doc_ids "
                    f"for {row['question_id']}"
                )

    # Attach the target document reconstructed from other intervention records.
    unresolved = []
    for intervention in interventions:
        target_id = intervention["target_doc_id"]
        target_doc = document_lookup.get(target_id)
        if target_doc is None:
            unresolved.append(target_id)
        else:
            intervention["target_document"] = target_doc
            order_key = (
                intervention["question_id"],
                intervention["policy"],
                intervention["intervention_round"],
            )
            ordered_ids = baseline_round_order.get(order_key, [])
            positions = [
                idx for idx, doc_id in enumerate(ordered_ids)
                if doc_id == target_id
            ]
            if len(positions) != 1:
                raise SystemExit(
                    f"Cannot uniquely recover original target position for {target_id}"
                )
            intervention["target_position"] = positions[0]
    if unresolved:
        raise SystemExit(
            f"Could not reconstruct {len(unresolved)} target documents; "
            f"first missing ID: {unresolved[0]}"
        )

    policy_filter = {POLICY_A, POLICY_B} if args.policy == "both" else {args.policy}
    selected = [x for x in interventions if x.get("policy") in policy_filter]

    if args.intervention_ids_file is not None:
        ids_path = args.intervention_ids_file
        if not ids_path.is_absolute():
            ids_path = ROOT / ids_path
        if not ids_path.exists():
            raise SystemExit(f"Intervention ID file not found: {ids_path}")
        requested_ids = {
            line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        known_ids = {item["intervention_id"] for item in selected}
        unknown_ids = requested_ids - known_ids
        if unknown_ids:
            raise SystemExit(
                f"ID file contains {len(unknown_ids)} IDs not selected by --policy; "
                f"first: {sorted(unknown_ids)[0]}"
            )
        selected = [item for item in selected if item["intervention_id"] in requested_ids]
        if len(selected) != len(requested_ids):
            raise SystemExit("Duplicate or unresolved intervention IDs in the ID file.")

    if args.limit:
        if args.limit < 0:
            raise SystemExit("--limit must be zero or a positive integer.")
        selected = selected[:args.limit]

    out_dir = prep_dir / "counterfactual_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "control":
        suffix = f"_{args.replicate_id}" if args.replicate_id else ""
        results_path = out_dir / f"control_results{suffix}.jsonl"
        failures_path = out_dir / f"control_failures{suffix}.jsonl"
        manifest_path = out_dir / f"control_manifest{suffix}.json"
    else:
        # Preserve and resume the historical Run96c5 removal replay.
        results_path = out_dir / "replay_results.jsonl"
        failures_path = out_dir / "failures.jsonl"
        manifest_path = out_dir / "replay_manifest.json"

    completed_ids = set()
    if results_path.exists():
        completed_ids = {
            row["intervention_id"]
            for row in read_jsonl(results_path)
            if row.get("intervention_id")
        }

    pending = [i for i in selected if i["intervention_id"] not in completed_ids]

    print(f"Run ID: {args.run_id}")
    print(f"Condition: {args.condition}")
    print(f"Reconstructed questions: {len(selected_questions)}")
    print(f"Reconstructed QD query events: {len(clean_events)}")
    print(f"Recovered unique target documents: {len(document_lookup)}")
    print(f"Selected interventions: {len(selected)}")
    print(f"Already completed in this condition: {len(selected) - len(pending)}")
    print(f"Pending: {len(pending)}")
    print(f"Output: {results_path}")

    if args.prepare_corpus:
        print("Preparing and validating the HotpotQA corpus; no API calls will be made.")
        all_documents = rebuild_corpus_from_hotpotqa(
            ROOT / "hw2_results",
            {q["question_id"] for q in selected_questions},
        )
        corpus_doc_ids = {d.get("doc_id") for d in all_documents}
        required_target_ids = {i["target_doc_id"] for i in interventions}
        missing = sorted(required_target_ids - corpus_doc_ids)
        if missing:
            raise SystemExit(
                f"Rebuilt corpus is missing {len(missing)} Run96c5 targets; first: {missing[0]}"
            )
        print(f"Validated {len(all_documents)} documents across {len(selected_questions)} questions.")
        print(f"Saved corpus: {docs_path}")
        return

    if not args.execute:
        print("DRY RUN — no API calls and no retrieval execution.")
        if not docs_path.exists():
            print(f"CORPUS MISSING: {docs_path}")
            print("To rebuild and validate the corpus without API calls, run with --prepare-corpus.")
        else:
            print(f"Corpus file found: {docs_path}")
        print("After reviewing this plan, use --execute to run.")
        return

    if not docs_path.exists():
        if args.rebuild_corpus:
            print("Rebuilding HotpotQA corpus; this may require dataset/network access.")
            all_documents = rebuild_corpus_from_hotpotqa(
                ROOT / "hw2_results",
                {q["question_id"] for q in selected_questions},
            )
        else:
            raise SystemExit(
                f"Missing retrieval corpus: {docs_path}. "
                "Restore the exact Run96c5 corpus or rerun with --rebuild-corpus. "
                "Do not substitute only the documents embedded in interventions."
            )
    else:
        all_documents = json.loads(docs_path.read_text(encoding="utf-8"))

    corpus_qids = {d.get("question_id") for d in all_documents}
    expected_qids = {q["question_id"] for q in selected_questions}
    if not expected_qids.issubset(corpus_qids):
        raise SystemExit("Corpus is missing one or more Run96c5 question IDs.")

    corpus_doc_ids = {d.get("doc_id") for d in all_documents}
    missing_targets = sorted({
        i["target_doc_id"] for i in selected
        if i["target_doc_id"] not in corpus_doc_ids
    })
    if missing_targets:
        raise SystemExit(
            f"Corpus is missing {len(missing_targets)} intervention target docs; "
            f"first: {missing_targets[0]}"
        )

    manifest = {
        "run_id": args.run_id,
        "condition": args.condition,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selected_count": len(selected),
        "pending_count": len(pending),
        "policies": sorted(policy_filter),
        "limit": args.limit,
        "target_document_restored": args.condition == "control",
        "replicate_id": args.replicate_id,
        "intervention_ids_file": str(args.intervention_ids_file) if args.intervention_ids_file else None,
        "corpus_path": str(docs_path),
        "resume_behavior": "skip intervention IDs already present in the condition-specific results file",
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    from src.document_processor import group_documents_by_question
    from src.retriever import configure_retriever
    configure_retriever(group_documents_by_question(all_documents))

    from src.counterfactual_replay import replay_policy_a, replay_policy_b

    print(f"EXECUTION MODE — API calls enabled. Pending: {len(pending)}")
    for idx, intervention in enumerate(pending, start=1):
        iid = intervention["intervention_id"]
        print(
            f"[{idx}/{len(pending)}] {intervention.get('policy')} | "
            f"round {intervention.get('intervention_round')} | {iid}",
            flush=True,
        )
        try:
            keep_target = args.condition == "control"
            if intervention["policy"] == POLICY_A:
                result = replay_policy_a(
                    intervention, selected_questions, keep_target=keep_target
                )
            elif intervention["policy"] == POLICY_B:
                result = replay_policy_b(
                    intervention, clean_events, selected_questions,
                    keep_target=keep_target,
                )
            else:
                raise ValueError(f"Unknown policy: {intervention['policy']}")

            result.update({
                "intervention_id": iid,
                "run_id": args.run_id,
                "intervention_round": intervention.get("intervention_round"),
                "condition": args.condition,
                "replicate_id": args.replicate_id,
                "status": "completed",
            })
            write_jsonl_line(results_path, result)
            print("  checkpoint saved", flush=True)
        except Exception as exc:
            failure = {
                "intervention_id": iid,
                "run_id": args.run_id,
                "question_id": intervention.get("question_id"),
                "policy": intervention.get("policy"),
                "intervention_round": intervention.get("intervention_round"),
                "condition": args.condition,
                "replicate_id": args.replicate_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            write_jsonl_line(failures_path, failure)
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)

    print("Finished.")
    print(f"Results: {results_path}")
    print(f"Failures: {failures_path}")


if __name__ == "__main__":
    main()
