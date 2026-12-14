# Run96c5 counterfactual replay code update

## What changed

- `src/counterfactual_replay.py`
  - Added `keep_target` to replay initialization and both policy replay functions.
  - `control` restores the removed target document to the initial evidence.
  - The target is still excluded from subsequent retrieval to prevent duplicate retrieval.
  - The restored document is inserted at its original baseline position, preserving evidence order.

- `src/counterfactual_runner.py`
  - Added `--condition removal|control`.
  - `removal` continues to use the historical `replay_results.jsonl` / `failures.jsonl` checkpoint.
  - `control` writes to separate `control_results.jsonl` / `control_failures.jsonl` files.
  - Reconstructs the 10 selected questions and QD prior-query events from Run96c5 `experiment_results.jsonl`.
  - Reconstructs target document bodies from the embedded `prefix_documents` / `sibling_documents` in `interventions.jsonl`.
  - Recovers the target's original round position from baseline retrieval ordering. For QD, this uses the ordered `retrieved_doc_ids` split according to each round's `num_new_documents`.
  - Adds `--prepare-corpus` to regenerate and validate the HotpotQA corpus without making LLM API calls.
  - Keeps execution opt-in through `--execute`.

## Validation performed on the uploaded Run96c5 archive

- Python compilation: passed for both modified files.
- Control dry-run: passed; 108 interventions selected, 108 pending.
- Removal dry-run: passed; 107 historical replay records detected, 1 intervention pending.
- Unique target documents reconstructed: 76/76.
- Selected questions reconstructed: 10/10.
- QD prior query events reconstructed: 32.
- No LLM/API calls were made during validation.

## Important: corpus is not included in this archive

The archive does not contain `hw2_results/hotpotqa_documents.json`. The 76 target documents can be reconstructed from intervention records, but that is not the full BM25 candidate corpus. Do not use only those 76 documents as the retrieval corpus.

In PowerShell, from the repository root:

```powershell
# 1. Compile the modified files
python -m py_compile src/counterfactual_replay.py src/counterfactual_runner.py

# 2. Rebuild and validate the original 10-question HotpotQA corpus.
# This downloads/loads the configured dataset but makes no Gemini/API calls.
python -m src.counterfactual_runner --prepare-corpus

# 3. Dry-run the control condition (no API calls)
python -m src.counterfactual_runner --condition control

# 4. After checking the corpus and dry-run output, test a small sample
python -m src.counterfactual_runner --condition control --limit 2 --execute

# 5. If the sample behaves as expected, run the full control condition
python -m src.counterfactual_runner --condition control --execute
```

The `--prepare-corpus` step validates that the reloaded HotpotQA question IDs match Run96c5 and that all intervention target documents exist in the rebuilt corpus. If that validation fails, stop; do not run the replay.

The existing removal replay data is preserved. Running `--condition removal --execute` would only retry the one intervention without a matching historical result record.
