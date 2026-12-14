#!/usr/bin/env python3
"""Safely add ID-subset and replicate support to the current W1 control runner."""
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src" / "counterfactual_runner.py"

if not TARGET.exists():
    raise SystemExit(f"Cannot find {TARGET}. Run this script from the project copy containing src/.")

source = TARGET.read_text(encoding="utf-8")
if "--intervention-ids-file" in source and "--replicate-id" in source:
    print("W1 runner options already appear to be installed; no changes made.")
    raise SystemExit(0)

replacements = [
    (
'''    ap.add_argument("--policy", choices=[POLICY_A, POLICY_B, "both"], default="both")
    args = ap.parse_args()
''',
'''    ap.add_argument("--policy", choices=[POLICY_A, POLICY_B, "both"], default="both")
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
        '''),
    (
'''    policy_filter = {POLICY_A, POLICY_B} if args.policy == "both" else {args.policy}
    selected = [x for x in interventions if x.get("policy") in policy_filter]
    if args.limit:
''',
'''    policy_filter = {POLICY_A, POLICY_B} if args.policy == "both" else {args.policy}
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
'''),
    (
'''    if args.condition == "control":
        results_path = out_dir / "control_results.jsonl"
        failures_path = out_dir / "control_failures.jsonl"
        manifest_path = out_dir / "control_manifest.json"
''',
'''    if args.condition == "control":
        suffix = f"_{args.replicate_id}" if args.replicate_id else ""
        results_path = out_dir / f"control_results{suffix}.jsonl"
        failures_path = out_dir / f"control_failures{suffix}.jsonl"
        manifest_path = out_dir / f"control_manifest{suffix}.json"
'''),
    (
'''        "target_document_restored": args.condition == "control",
        "corpus_path": str(docs_path),
''',
'''        "target_document_restored": args.condition == "control",
        "replicate_id": args.replicate_id,
        "intervention_ids_file": str(args.intervention_ids_file) if args.intervention_ids_file else None,
        "corpus_path": str(docs_path),
'''),
    (
'''                "condition": args.condition,
                "status": "completed",
''',
'''                "condition": args.condition,
                "replicate_id": args.replicate_id,
                "status": "completed",
'''),
    (
'''                "condition": args.condition,
                "error_type": type(exc).__name__,
''',
'''                "condition": args.condition,
                "replicate_id": args.replicate_id,
                "error_type": type(exc).__name__,
'''),
]

for old, new in replacements:
    count = source.count(old)
    if count != 1:
        raise SystemExit(
            "Patch aborted safely: expected exactly one occurrence of a source block, "
            f"found {count}. No file was modified.\nMissing/ambiguous block begins:\n{old[:240]}"
        )
    source = source.replace(old, new, 1)

backup = TARGET.with_suffix(TARGET.suffix + ".pre_w1.bak")
if backup.exists():
    raise SystemExit(f"Backup already exists: {backup}. Inspect it before patching again.")
backup.write_text(TARGET.read_text(encoding="utf-8"), encoding="utf-8")
TARGET.write_text(source, encoding="utf-8")
print(f"Patched: {TARGET}")
print(f"Backup:  {backup}")
print("Added --intervention-ids-file and --replicate-id; existing default paths are preserved.")
