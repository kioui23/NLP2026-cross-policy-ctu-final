import json
import csv
import math
import random
from pathlib import Path
from collections import defaultdict

RUN_ID = "96c5b40d-d5a9-45da-8af0-5d998be18d34"
BASE = Path("hw2_results/full_10_question_baseline") / RUN_ID
INPUT = BASE / "experiment_results.jsonl"
OUT = BASE / "analysis_w2"
OUT.mkdir(parents=True, exist_ok=True)

POLICY_A = "direct_iterative"
POLICY_B = "question_decomposition"
BOOTSTRAP_N = 10000
SEED = 20261207


def average_ranks(values):
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0

    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1

        rank = (i + 1 + j + 1) / 2
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = rank

        i = j + 1

    return ranks


def spearman(x, y):
    if len(x) < 2:
        return None

    rx = average_ranks(x)
    ry = average_ranks(y)

    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)

    numerator = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)

    denominator = math.sqrt(dx * dy)

    if denominator == 0:
        return None

    return numerator / denominator


def ordered_unique(items):
    return list(dict.fromkeys(items or []))


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None

    position = (len(values) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    return (
        values[lower] * (upper - position)
        + values[upper] * (position - lower)
    )


records = [
    json.loads(line)
    for line in INPUT.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

data = defaultdict(dict)
questions = {}

for r in records:
    qid = r.get("question_id")
    policy = r.get("policy")

    if not qid or policy not in (POLICY_A, POLICY_B):
        continue

    questions[qid] = r.get("question", "")

    data[qid][policy] = {
        "status": r.get("status"),
        "docs": ordered_unique(r.get("retrieved_doc_ids", [])),
        "num_rounds": r.get("num_rounds"),
    }


rows = []
valid_rhos = []

total_a = 0
total_b = 0
total_shared = 0
total_union = 0

for qid in sorted(questions):
    a = data[qid].get(POLICY_A)
    b = data[qid].get(POLICY_B)

    a_ok = a is not None and a["status"] == "success"
    b_ok = b is not None and b["status"] == "success"

    docs_a = a["docs"] if a_ok else []
    docs_b = b["docs"] if b_ok else []

    set_a = set(docs_a)
    set_b = set(docs_b)

    shared = set_a & set_b
    union = set_a | set_b

    jaccard = len(shared) / len(union) if union else None

    rank_a = {doc: i + 1 for i, doc in enumerate(docs_a)}
    rank_b = {doc: i + 1 for i, doc in enumerate(docs_b)}

    common = sorted(shared)

    rho = None
    if len(common) >= 2:
        rho = spearman(
            [rank_a[d] for d in common],
            [rank_b[d] for d in common],
        )

    if rho is not None:
        valid_rhos.append((qid, rho))

    total_a += len(set_a)
    total_b += len(set_b)
    total_shared += len(shared)
    total_union += len(union)

    rows.append({
        "question_id": qid,
        "question": questions[qid],
        "direct_status": a["status"] if a else "missing",
        "qd_status": b["status"] if b else "missing",
        "direct_docs": len(set_a),
        "qd_docs": len(set_b),
        "shared_docs": len(shared),
        "union_docs": len(union),
        "jaccard": jaccard,
        "spearman": rho,
    })


# Question-level bootstrap: resample question-level correlations.
rng = random.Random(SEED)
rho_values = [rho for _, rho in valid_rhos]
bootstrap_means = []

if rho_values:
    for _ in range(BOOTSTRAP_N):
        sample = [
            rng.choice(rho_values)
            for _ in range(len(rho_values))
        ]
        bootstrap_means.append(sum(sample) / len(sample))

    mean_rho = sum(rho_values) / len(rho_values)
    ci_low = percentile(bootstrap_means, 0.025)
    ci_high = percentile(bootstrap_means, 0.975)
else:
    mean_rho = ci_low = ci_high = None


# Leave-one-question-out sensitivity.
loo_rows = []

if len(valid_rhos) >= 2:
    for omitted_qid, _ in valid_rhos:
        remaining = [
            rho for qid, rho in valid_rhos
            if qid != omitted_qid
        ]
        loo_rows.append({
            "omitted_question_id": omitted_qid,
            "mean_spearman": sum(remaining) / len(remaining),
        })


# Write question-level results.
question_csv = OUT / "question_level_w2.csv"

with question_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


# Write bootstrap results.
bootstrap_csv = OUT / "bootstrap_w2.csv"

with bootstrap_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["replicate", "mean_spearman"]
    )
    writer.writeheader()

    for i, value in enumerate(bootstrap_means, start=1):
        writer.writerow({
            "replicate": i,
            "mean_spearman": value,
        })


# Write leave-one-out results.
loo_csv = OUT / "leave_one_question_out.csv"

with loo_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["omitted_question_id", "mean_spearman"]
    )
    writer.writeheader()
    writer.writerows(loo_rows)


# Corpus overlap summary.
micro_jaccard = (
    total_shared / total_union if total_union else None
)

macro_jaccard_values = [
    r["jaccard"] for r in rows if r["jaccard"] is not None
]

macro_jaccard = (
    sum(macro_jaccard_values) / len(macro_jaccard_values)
    if macro_jaccard_values else None
)

summary_path = OUT / "w2_summary.txt"

with summary_path.open("w", encoding="utf-8") as f:
    f.write("W2 CROSS-POLICY RANKING ROBUSTNESS\n")
    f.write("=" * 50 + "\n")
    f.write(f"Input: {INPUT}\n")
    f.write(f"Total baseline records: {len(records)}\n")
    f.write(f"Questions: {len(rows)}\n")
    f.write(f"Questions with valid rho: {len(valid_rhos)}\n\n")

    f.write("[Corpus overlap]\n")
    f.write(f"Direct document appearances: {total_a}\n")
    f.write(f"QD document appearances: {total_b}\n")
    f.write(f"Shared document appearances: {total_shared}\n")
    f.write(f"Union document appearances: {total_union}\n")
    f.write(f"Micro Jaccard: {micro_jaccard}\n")
    f.write(f"Macro Jaccard: {macro_jaccard}\n\n")

    f.write("[Within-question Spearman]\n")
    f.write(f"Mean rho: {mean_rho}\n")
    f.write(f"Question-level bootstrap replicates: {BOOTSTRAP_N}\n")
    f.write(f"Bootstrap seed: {SEED}\n")
    f.write(f"95% percentile CI: [{ci_low}, {ci_high}]\n\n")

    f.write("[Question-level correlations]\n")
    for qid, rho in valid_rhos:
        f.write(f"{qid}: {rho:.6f}\n")

    f.write("\n[Leave-one-question-out]\n")
    for r in loo_rows:
        f.write(
            f"Omitted {r['omitted_question_id']}: "
            f"{r['mean_spearman']:.6f}\n"
        )

print("W2 ANALYSIS COMPLETE")
print("Output directory:", OUT)
print("Valid question correlations:", len(valid_rhos))
print("Mean within-question Spearman:", mean_rho)
print("Question-level bootstrap 95% CI:", ci_low, ci_high)
print("Micro Jaccard:", micro_jaccard)
print("Macro Jaccard:", macro_jaccard)
print("Document appearances A/B/shared/union:",
      total_a, total_b, total_shared, total_union)
