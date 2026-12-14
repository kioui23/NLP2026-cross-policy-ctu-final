
# Cross-Policy Counterfactual Document-Impact Analysis

## 1. Environment Setup

### Requirements

- Python 3.11.8
- Google Gemini API key

### Clone the repository

```bash
git https://github.com/kioui23/NLP2026-cross-policy-ctu-final.git
cd NLP2026-cross-policy-ctu-final
```

### Create and activate a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Configure the API

Copy the environment template:

```bash
cp .env.example .env
```

Open `.env` and add your Gemini API key:

```text
GOOGLE_API_KEY=your_google_api_key_here
```

Do not commit `.env` or share your API key.

## 3. Prepare the Dataset

### Select HotpotQA questions

Run:

```bash
python -m src.data_loader
```

This generates:

```text
hw2_results/hotpotqa_selected_questions.json
```

### Extract documents

Run:

```bash
python -m src.document_processor
```

This generates:

```text
hw2_results/hotpotqa_documents.json
```

These files are used by the baseline experiment and counterfactual pipeline.

## 4. Run the Baseline Experiment

Run both search policies on the selected questions:

```bash
python -m src.experiment_runner
```

The experiment schedules 10 questions for each policy (20 runs total). A new run ID is generated for each execution and printed in the console. The run ID is also recorded in `experiment_manifest.json`.

Baseline outputs are saved under:

```text
hw2_results/
└── full_10_question_baseline/
    └── [RUN_ID]/
        ├── experiment_results.jsonl
        ├── experiment_summary.csv
        └── experiment_manifest.json
```

Shared logs are also appended to:

```text
hw2_results/llm_calls.jsonl
hw2_results/trajectory_log.jsonl
```

Some runs may fail. Check successful and failed runs in the output before proceeding. Save the generated run ID for the following steps.

## 5. Prepare Counterfactual Interventions

Replace `[RUN_ID]` with the run ID from the baseline experiment:

```bash
python src/ctu_prepare.py --run-id [RUN_ID]
```

This step does not call the LLM API. It loads the baseline trajectories for the selected run, validates trajectory pairs, excludes incomplete pairs, and generates document-removal interventions.

Outputs:

```text
hw2_results/full_10_question_baseline/[RUN_ID]/
└── ctu_preparation/
    ├── clean_trajectories.jsonl
    ├── clean_trajectory_validation.json
    └── interventions.jsonl
```

Intervention counts may differ between policies because only validated baseline trajectory pairs are used.

## 6. Inspect Counterfactual Replay (Dry Run)

Run the replay runner without `--execute` to inspect the planned interventions:

```bash
python -m src.counterfactual_runner --run-id [RUN_ID]
```

The default mode is dry-run. It reports the selected intervention count, completed and pending interventions, counts by policy, and output directory. No LLM API calls are made.

Confirm that the run ID and output directory are correct before executing replay.

## 7. Execute Counterfactual Replay

Counterfactual replay uses LLM API calls and may incur API costs.

```bash
python -m src.counterfactual_runner --run-id [RUN_ID] --execute
```

Results are checkpointed as interventions finish:

```text
hw2_results/full_10_question_baseline/[RUN_ID]/
└── ctu_preparation/
    └── counterfactual_replay/
        ├── replay_results.jsonl
        ├── failures.jsonl
        └── replay_manifest.json
```

Completed intervention IDs are skipped when the script is resumed. Failed interventions are recorded separately and may be retried.

### Run a limited replay

Use `--limit` to execute a small number of interventions:

```bash
python -m src.counterfactual_runner --run-id [RUN_ID] --limit 1 --execute
```

### Run a limited replay for one policy

```bash
python -m src.counterfactual_runner --run-id [RUN_ID] --policy direct_iterative --limit 1 --execute
```

Available policy values:

```text
direct_iterative
question_decomposition
both
```

## 8. Run the Exploratory Analysis

Run the offline analysis script:

```bash
python src/stage6_8_exploratory_analysis.py
```

No LLM API calls are required for this step.

The script generates:

```text
analysis/
└── stage6_8_exploratory_results.txt
```

The script is pinned to a specific run. Its output reflects that run and may not match results from a separately reproduced experiment. Running it may overwrite the existing summary file.

For a newly reproduced experiment, use the run ID and raw outputs from that experiment when performing run-specific analysis.

## 9. Additional Analyses and Validation

The following analyses use the existing baseline and counterfactual replay
outputs.

### W1. Prepare the No-Removal Control Pilot Sample

Run:

~~~bash
python -m src.w1_prepare_control_sample \
  --run-id 96c5b40d-d5a9-45da-8af0-5d998be18d34 \
  --seed 42
~~~

This script selects one completed removal intervention for each available
question-policy stratum using deterministic sampling.

Outputs are saved under:

~~~text
hw2_results/full_10_question_baseline/[RUN_ID]/
└── ctu_preparation/
    └── w1_validation/
        ├── control_pilot_ids.txt
        └── control_pilot_manifest.json
~~~

No LLM API calls are required for this step.

### W2. Extended Cross-Policy Retrieval Analysis

Run:

~~~bash
python analyze_cross_policy_w2_extended.py
~~~

The current script uses a fixed run ID:

~~~text
96c5b40d-d5a9-45da-8af0-5d998be18d34
~~~

Input:

~~~text
hw2_results/full_10_question_baseline/[RUN_ID]/experiment_results.jsonl
~~~

Output directory:

~~~text
hw2_results/full_10_question_baseline/[RUN_ID]/analysis_w2_extended/
~~~

The analysis includes:

- Retrieval-order consistency measured using Spearman rank correlation
- Kendall's tau rank correlation
- Micro and macro Jaccard similarity
- Question-level bootstrap confidence intervals
- Leave-one-question-out robustness analysis

The bootstrap uses 10,000 replicates with random seed `20261207`.

The document arrays preserve retrieval acquisition order; they should not
be interpreted as relevance-ranked retrieval lists.

To analyze a different experiment, update the `RUN_ID` variable in the script.

### W4. Correctness-Based Document-Removal Utility

First, validate the input files:

~~~bash
python src/w4_correctness_utility.py --check
~~~

If answer extractions are missing, run:

~~~bash
python src/w4_correctness_utility.py --extract
~~~

This step calls the configured LLM and may incur API costs.

After the required answer extractions are available, generate the analysis:

~~~bash
python src/w4_correctness_utility.py --analyze --bootstrap 10000
~~~

Outputs are saved under:

~~~text
hw2_results/full_10_question_baseline/[RUN_ID]/
└── ctu_preparation/
    └── w4_validation/
~~~

Generated files:

- `answer_extractions.jsonl`
- `intervention_correctness_utility.csv`
- `supporting_label_utility_summary.csv`
- `question_level_utility.csv`
- `shared_supporting_document_utility.csv`
- `supporting_document_transfer_summary.csv`
- `bridge_question_supporting_document_utility.csv`
- `supporting_vs_non_supporting_bootstrap.csv`
- `w4_manifest.json`

#### Metric Definition and Limitations

W4 defines correctness-based document-removal utility as baseline
short-answer token F1 minus removal short-answer token F1. Positive values
indicate that removing a document reduced answer correctness.

This is an operational correctness-based utility measure, not the official
CTU metric.

The `is_supporting` field represents the HotpotQA supporting-paragraph label.
It does not establish that an individual paragraph is bridge evidence.

## 10. Run Tests

Run all unit and artifact validation tests:

~~~bash
python -m unittest discover -s tests -v
~~~

The tests cover answer perturbation metrics and W4 output and manifest
consistency.
