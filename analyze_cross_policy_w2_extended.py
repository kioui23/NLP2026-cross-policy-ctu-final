import json
import csv
import math
import random
from pathlib import Path
from collections import defaultdict

RUN_ID = "96c5b40d-d5a9-45da-8af0-5d998be18d34"
BASE = Path("hw2_results/full_10_question_baseline") / RUN_ID
INPUT = BASE / "experiment_results.jsonl"
OUT = BASE / "analysis_w2_extended"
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

    numerator = sum(
        (a - mx) * (b - my)
        for a, b in zip(rx, ry)
    )

    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)

    denominator = math.sqrt(dx * dy)

    if denominator == 0:
        return None

    return numerator / denominator


def kendall_tau(x, y):
    n = len(x)

    if n < 2:
        return None

    concordant = 0
    discordant = 0

    for i in range(n):
        for j in range(i + 1, n):
            product = (x[i] - x[j]) * (y[i] - y[j])

            if product > 0:
                concordant += 1
            elif product < 0:
                discordant += 1

    total = n * (n - 1) / 2

    if total == 0:
        return None

    return (concordant - discordant) / total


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


def bootstrap_ci(values, rng):
    if not values:
        return None, None, None

    means = []

    for _ in range(BOOTSTRAP_N):
        sample = [
            rng.choice(values)
            for _ in range(len(values))
        ]
        means.append(sum(sample) / len(sample))

    mean = sum(values) / len(values)

    return (
        mean,
        percentile(means, 0.025),
        percentile(means, 0.975),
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
    }


rows = []

for qid in sorted(questions):
    a = data[qid].get(POLICY_A)
    b = data[qid].get(POLICY_B)

    a_ok = a is not None and a["status"] == "success"
    b_ok = b is not None and b["status"] == "success"

    pair_success = a_ok and b_ok

    docs_a = a["docs"] if a_ok else []
    docs_b = b["docs"] if b_ok else []

    set_a = set(docs_a)
    set_b = set(docs_b)

    shared = set_a & set_b
    union = set_a | set_b

    jaccard = len(shared) / len(union) if union else None

    rho = None
    tau = None

    if pair_success and len(shared) >= 2:
        rank_a = {doc: i + 1 for i, doc in enumerate(docs_a)}
        rank_b = {doc: i + 1 for i, doc in enumerate(docs_b)}

        common = sorted(shared)

        ranks_a = [rank_a[d] for d in common]
        ranks_b = [rank_b[d] for d in common]

        rho = spearman(ranks_a, ranks_b)
        tau = kendall_tau(ranks_a, ranks_b)

    rows.append({
        "question_id": qid,
        "question": questions[qid],
        "direct_status": a["status"] if a else "missing",
        "qd_status": b["status"] if b else "missing",
        "pair_success": pair_success,
        "direct_docs": len(set_a),
        "qd_docs": len(set_b),
        "shared_docs": len(shared),
        "union_docs": len(union),
        "jaccard": jaccard,
        "spearman": rho,
        "kendall_tau": tau,
    })


all_rows = rows
success_rows = [r for r in rows if r["pair_success"]]


def corpus_summary(selected_rows):
    total_a = sum(r["direct_docs"] for r in selected_rows)
    total_b = sum(r["qd_docs"] for r in selected_rows)
    total_shared = sum(r["shared_docs"] for r in selected_rows)
    total_union = sum(r["union_docs"] for r in selected_rows)

    micro = total_shared / total_union if total_union else None

    jaccards = [
        r["jaccard"]
        for r in selected_rows
        if r["jaccard"] is not None
    ]

    macro = (
        sum(jaccards) / len(jaccards)
        if jaccards else None
    )

    return {
        "questions": len(selected_rows),
        "direct": total_a,
        "qd": total_b,
        "shared": total_shared,
        "union": total_union,
        "micro_jaccard": micro,
        "macro_jaccard": macro,
    }


all_corpus = corpus_summary(all_rows)
success_corpus = corpus_summary(success_rows)

rho_values = [
    r["spearman"] for r in success_rows
    if r["spearman"] is not None
]

tau_values = [
    r["kendall_tau"] for r in success_rows
    if r["kendall_tau"] is not None
]

rng = random.Random(SEED)

rho_mean, rho_low, rho_high = bootstrap_ci(rho_values, rng)
tau_mean, tau_low, tau_high = bootstrap_ci(tau_values, rng)


def write_csv(path, selected_rows):
    if not selected_rows:
        return

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(selected_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(selected_rows)


write_csv(
    OUT / "question_level_all_10.csv",
    all_rows
)

write_csv(
    OUT / "question_level_success_8.csv",
    success_rows
)


# Bootstrap replicate distributions.
bootstrap_rng = random.Random(SEED)
bootstrap_rows = []

for i in range(BOOTSTRAP_N):
    rho_sample = [
        bootstrap_rng.choice(rho_values)
        for _ in range(len(rho_values))
    ]

    tau_sample = [
        bootstrap_rng.choice(tau_values)
        for _ in range(len(tau_values))
    ]

    bootstrap_rows.append({
        "replicate": i + 1,
        "mean_spearman": sum(rho_sample) / len(rho_sample),
        "mean_kendall_tau": sum(tau_sample) / len(tau_sample),
    })


with (OUT / "bootstrap_w2.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "replicate",
            "mean_spearman",
            "mean_kendall_tau",
        ]
    )
    writer.writeheader()
    writer.writerows(bootstrap_rows)


# Leave-one-question-out sensitivity.
loo_rows = []

for omitted in success_rows:
    remaining = [
        r for r in success_rows
        if r["question_id"] != omitted["question_id"]
    ]

    loo_rows.append({
        "omitted_question_id": omitted["question_id"],
        "mean_spearman": sum(
            r["spearman"] for r in remaining
        ) / len(remaining),
        "mean_kendall_tau": sum(
            r["kendall_tau"] for r in remaining
        ) / len(remaining),
    })


with (OUT / "leave_one_question_out.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "omitted_question_id",
            "mean_spearman",
            "mean_kendall_tau",
        ]
    )
    writer.writeheader()
    writer.writerows(loo_rows)


summary_path = OUT / "w2_extended_summary.txt"

with summary_path.open("w", encoding="utf-8") as f:
    f.write("W2 EXTENDED ANALYSIS\n")
    f.write("=" * 60 + "\n")
    f.write(f"Input: {INPUT}\n")
    f.write(f"Total records: {len(records)}\n\n")

    for label, result in [
        ("ALL 10 QUESTIONS", all_corpus),
        ("SUCCESSFUL 8 QUESTIONS ONLY", success_corpus),
    ]:
        f.write(f"[{label}]\n")
        f.write(f"Questions: {result['questions']}\n")
        f.write(f"Direct document appearances: {result['direct']}\n")
        f.write(f"QD document appearances: {result['qd']}\n")
        f.write(f"Shared document appearances: {result['shared']}\n")
        f.write(f"Union document appearances: {result['union']}\n")
        f.write(f"Micro Jaccard: {result['micro_jaccard']}\n")
        f.write(f"Macro Jaccard: {result['macro_jaccard']}\n\n")

    f.write("[RANK CORRELATION: SUCCESSFUL QUESTIONS]\n")
    f.write(f"Valid questions: {len(rho_values)}\n")
    f.write(f"Bootstrap replicates: {BOOTSTRAP_N}\n")
    f.write(f"Bootstrap seed: {SEED}\n\n")

    f.write(f"Mean Spearman: {rho_mean}\n")
    f.write(f"Spearman 95% CI: [{rho_low}, {rho_high}]\n\n")

    f.write(f"Mean Kendall tau: {tau_mean}\n")
    f.write(f"Kendall 95% CI: [{tau_low}, {tau_high}]\n\n")

    f.write("[QUESTION-LEVEL RANK CORRELATIONS]\n")

    for r in success_rows:
        f.write(
            f"{r['question_id']}: "
            f"Spearman={r['spearman']:.6f}, "
            f"Kendall={r['kendall_tau']:.6f}\n"
        )

    f.write("\n[LEAVE-ONE-QUESTION-OUT]\n")

    for r in loo_rows:
        f.write(
            f"Omitted {r['omitted_question_id']}: "
            f"Spearman={r['mean_spearman']:.6f}, "
            f"Kendall={r['mean_kendall_tau']:.6f}\n"
        )


print("W2 EXTENDED ANALYSIS COMPLETE")
print("Output directory:", OUT)
print()
print("ALL 10 QUESTIONS")
print("Micro Jaccard:", all_corpus["micro_jaccard"])
print("Macro Jaccard:", all_corpus["macro_jaccard"])
print()
print("SUCCESSFUL 8 QUESTIONS")
print("Micro Jaccard:", success_corpus["micro_jaccard"])
print("Macro Jaccard:", success_corpus["macro_jaccard"])
print()
print("RANK CORRELATION")
print("Mean Spearman:", rho_mean)
print("Spearman 95% CI:", rho_low, rho_high)
print("Mean Kendall tau:", tau_mean)
print("Kendall 95% CI:", tau_low, tau_high)
print()
print("Valid questions:", len(rho_values))
