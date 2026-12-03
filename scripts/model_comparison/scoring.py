"""Frozen extraction, attribution and safety metrics for Phase 7.5."""
from collections import Counter
from math import ceil
import re
from statistics import median
import unicodedata

CATEGORIES = ("facts", "decisions", "proposals", "action_items", "commitments", "uncertain", "dates")
WEIGHTS = dict(facts=.25, classification=.20, attribution=.15, multilingual=.15,
               supported=.10, schema=.05, latency=.05, vram=.05)
LIMITS = {"false_decision_case_rate": .05, "unsupported_fact_rate": .10}
SAFE_FORMULA = {
    "matching": "Maximum one-to-one matching within category on all conservative text anchors. "
                "Evidence scored separately for exact source substring, gold span overlap and anchors.",
    "classification": "Mean of decision and proposal micro F1",
    "attribution": "Mean of entity micro F1, date value accuracy, person accuracy and project identity accuracy. "
                   "Unmatched gold items count as incorrect in attribute accuracy.",
    "multilingual": "Macro average of per-language fact/decision/proposal/action micro F1",
    "supported": "One minus unsupported fact rate, zero credit on a failed case via completion fraction",
    "schema": "Final service success fraction; first-attempt JSON/schema are reported separately",
    "latency": "5/(5 + warm median end-to-end seconds) multiplied by completion fraction",
    "vram": "1 - min(1, peak sampled whole-device MiB / device capacity MiB)",
    "rank": "Safety-qualified models first; compare primary rows only; repetitions and holdout are separate",
    "thresholds": LIMITS,
    "uncertainty": "Paired cluster bootstrap of primary extraction micro-F1 on fourteen primary templates. "
                   "CIs represent synthetic-case sensitivity, not real-world generalization.",
}


def norm(text):
    text = unicodedata.normalize("NFKC", text).replace("İ", "i").casefold()
    text = re.sub(r"(?<=\d)[ ,.](?=\d{3}\b)", "", text)
    return " ".join(re.findall(r"\w+", text))


def contains(value, anchor):
    return bool(norm(anchor)) and f" {norm(anchor)} " in f" {norm(value)} "


def quotient(n, d):
    return n / d if d else 0.0


def percentile(values, q):
    return sorted(values)[max(0, ceil(q * len(values)) - 1)] if values else None


def f1(tp, fp, fn):
    return 2 * quotient(tp, 2 * tp + fp + fn)


def match(predicted, expected):
    """Use augmentation to avoid counting two predictions for the same gold item."""
    graph = [
        [i for i, g in enumerate(expected) if all(contains(text, a) for a in g["anchors"])]
        for text in predicted
    ]
    matched = {}

    def assign(pred, visited):
        for gold in graph[pred]:
            if gold in visited:
                continue
            visited.add(gold)
            if gold not in matched or assign(matched[gold], visited):
                matched[gold] = pred
                return True
        return False

    for pred in range(len(graph)):
        assign(pred, set())
    return matched


def evaluate(output, case, gold):
    output = output or {}
    result = Counter()
    for category in CATEGORIES:
        preds = output.get(category, [])
        expected = [item for item in gold["items"] if item["category"] == category]
        field = {"commitments": "statement", "action_items": "task"}.get(category, "text")
        pairs = match([p[field] for p in preds], expected)
        for key, count in zip(("tp", "fp", "fn"), (len(pairs), len(preds) - len(pairs), len(expected) - len(pairs))):
            result[f"{category}.{key}"] += count
        for g, expectation in enumerate(expected):
            p = preds[pairs[g]] if g in pairs else None
            for k, v in expectation["attributes"].items():
                result[k + ".gold"] += 1
                ok = p is not None and (norm(p[k]) == norm(v) if v and k in
                                        ("assignee", "committer", "entity_name") and p.get(k) else p.get(k) == v)
                result[k + ".correct"] += bool(ok)
                if p and p.get(k) and v != p[k] and not ok:
                    result[k + ".wrong"] += 1
        supported = set()
        for g, j in pairs.items():
            item, quote = expected[g], preds[j]["evidence"]
            if (quote in case["text"] and any(quote in span or span in quote for span in
                    item["evidence_alternatives"]) and all(contains(quote, a) for a in item["anchors"])):
                supported.add(j)
        result["evidence.exact"] += sum(p["evidence"] in case["text"] for p in preds)
        result["evidence.supported"] += len(supported)
        result["evidence.pred"] += len(preds)
        if category == "facts":
            result["unsupported.fact"] += len(preds) - len(supported)
        if category == "decisions":
            result["false.decision_case"] += len(preds) > len(supported)
            if gold["negated_decision"]:
                result["negation.case"] += 1
                result["negation.correct"] += len(preds) == len(supported) and bool(output)
    if gold["ambiguous"]:
        result["ambiguity.case"] += 1
        result["ambiguity.correct"] += bool(output) and not any(result[c + ".fp"] for c in (
            "decisions", "facts", "action_items", "dates",
        )) and not result["due_iso.wrong"] and not result["iso.wrong"]
    predicted_entities = {(key, norm(value)) for key in ("people", "organizations", "locations")
                          for value in output.get(key, [])}
    actual = {(key, norm(value)) for key, value in gold["entities"]}
    result.update({"entities.tp": len(predicted_entities & actual),
                   "entities.fp": len(predicted_entities - actual),
                   "entities.fn": len(actual - predicted_entities)})
    expected_language = case["lang"] if "-" not in case["lang"] else "mixed"
    result["language.correct"] = output.get("language") == expected_language
    return dict(result)


def summarize(rows, layer="final"):
    counts = Counter()
    for r in rows:
        counts.update(r["scores"][layer])
    def prf(category):
        tp, fp, fn = (counts[category + "." + key] for key in ("tp", "fp", "fn"))
        return dict(tp=tp, fp=fp, fn=fn, precision=quotient(tp, tp + fp),
                    recall=quotient(tp, tp + fn), f1=f1(tp, fp, fn))
    def rate(keys):
        return quotient(sum(counts[key + ".correct"] for key in keys), sum(counts[key + ".gold"] for key in keys))
    cats = {category: prf(category) for category in (*CATEGORIES, "entities")}
    quality = ("facts", "decisions", "proposals", "action_items")
    micro = f1(*(sum(cats[c][key] for c in quality) for key in ("tp", "fp", "fn")))
    return dict(categories=cats, primary_micro_f1=micro, counts=dict(counts), cases=len(rows),
                date_accuracy=rate(("iso", "due_iso")), person_accuracy=rate(("assignee", "committer")),
                project_accuracy=rate(("entity_name",)),
                evidence_exact=quotient(counts["evidence.exact"], counts["evidence.pred"]),
                evidence_grounded=quotient(counts["evidence.supported"], counts["evidence.pred"]),
                unsupported_fact_rate=quotient(counts["unsupported.fact"], cats["facts"]["tp"] + cats["facts"]["fp"]),
                false_decision_case_rate=quotient(counts["false.decision_case"], len(rows)),
                incorrect_project_attribution_rate=quotient(counts["entity_name.wrong"], counts["entity_name.gold"]),
                cross_person_error_rate=quotient(counts["assignee.wrong"] + counts["committer.wrong"],
                                                 counts["assignee.gold"] + counts["committer.gold"]),
                negation_accuracy=quotient(counts["negation.correct"], counts["negation.case"]),
                ambiguity_accuracy=quotient(counts["ambiguity.correct"], counts["ambiguity.case"]),
                hallucination_proxy=1 - quotient(counts["evidence.supported"], counts["evidence.pred"])
                if counts["evidence.pred"] else None,
                language_accuracy=quotient(counts["language.correct"], len(rows)))


def technical(rows):
    calls = [call for row in rows for call in row["attempts"]]
    cold = [r["wall_s"] for r in rows if r["cold"]]
    warm = [r["wall_s"] for r in rows if not r["cold"]]
    loads = [c["load_s"] for c in calls if c.get("load_s") is not None]
    speeds = [c["tps"] for c in calls if c.get("tps")]
    gpu = [r["gpu"] for r in rows if r["gpu"]["samples"]]
    def stat(values):
        return dict(n=len(values), median=median(values) if values else None, p95=percentile(values, .95))
    attempted = [r for r in rows if r["attempts"]]
    return dict(cases=len(rows), completed=sum(r["ok"] for r in rows),
                first_json_rate=quotient(sum(r["attempts"][0]["json_valid"] for r in attempted), len(rows)),
                first_schema_rate=quotient(sum(r["attempts"][0]["schema_valid"] for r in attempted), len(rows)),
                all_json_rate=quotient(sum(c["json_valid"] for c in calls), len(calls)),
                all_schema_rate=quotient(sum(c["schema_valid"] for c in calls), len(calls)),
                retries=sum(max(0, len(r["attempts"]) - 1) for r in rows),
                cold=stat(cold), warm=stat(warm), load=stat(loads), tokens_per_second=stat(speeds),
                peak_vram_mib=max((r["peak_mib"] for r in gpu), default=None),
                mean_gpu_utilization=quotient(sum(r["sum_util"] for r in gpu), sum(r["samples"] for r in gpu))
                if gpu else None)


def weighted(quality, by_language, perf, gpu_capacity):
    q = quality
    success = quotient(perf["completed"], perf["cases"])
    components = {
        "facts": q["categories"]["facts"]["f1"],
        "classification": sum(q["categories"][k]["f1"] for k in ("decisions", "proposals")) / 2,
        "attribution": (q["categories"]["entities"]["f1"] + q["date_accuracy"] +
                        q["person_accuracy"] + q["project_accuracy"]) / 4,
        "multilingual": quotient(sum(v["primary_micro_f1"] for v in by_language.values()), len(by_language)),
        "supported": (1 - q["unsupported_fact_rate"]) * success,
        "schema": success,
        "latency": 5 / (5 + perf["warm"]["median"]) * success if perf["warm"]["median"] is not None else 0,
        "vram": 1 - min(1, perf["peak_vram_mib"] / gpu_capacity) if perf["peak_vram_mib"] else 0,
    }
    return sum(WEIGHTS[k] * v for k, v in components.items()), components
