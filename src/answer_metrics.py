from difflib import SequenceMatcher


def normalize_answer(answer):
    return str(answer).lower().strip()


def answer_similarity(base_answer, cf_answer):
    base = normalize_answer(base_answer)
    cf = normalize_answer(cf_answer)
    return SequenceMatcher(None, base, cf).ratio()


def answer_perturbation(base_answer, cf_answer):
    return 1 - answer_similarity(base_answer, cf_answer)


def answer_changed(base_answer, cf_answer):
    return normalize_answer(base_answer) != normalize_answer(cf_answer)
