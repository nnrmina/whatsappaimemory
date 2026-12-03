"""Score benchmark results against the frozen gold. Deterministic, no LLM judge.

Usage: python -m scripts.llm_benchmark.score benchmarks/llm/raw > benchmarks/llm/scores.json
"""
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from scripts.llm_benchmark.dataset import MESSAGES
from scripts.llm_benchmark.schema import Analysis

MSG = {m["id"]: m for m in MESSAGES}
CATS = ["entities", "actions", "decisions", "facts", "temporal", "epistemic"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("ı", "i").replace("İ", "i")).strip()


def has_all(text: str, groups: list[list[str]]) -> bool:
    t = norm(text)
    return all(any(norm(a) in t for a in alts) for alts in groups)


def tokens(s: str) -> list[str]:
    return re.findall(r"\w+", norm(s))


def prefix_set(src: str) -> set[str]:
    return {t[:4] for t in tokens(src)}


def grounded_text(text: str, src_prefixes: set[str], all_tokens: bool = False) -> bool:
    toks = [t for t in tokens(text) if len(t) >= 3 or t.isdigit()]
    if not toks:
        return True
    hits = [t[:4] in src_prefixes for t in toks]
    return all(hits) if all_tokens else sum(hits) / len(hits) >= 0.5


def evidence_ok(ev: str, src: str) -> bool:
    clean = lambda s: re.sub(r"[^\w]+", " ", norm(s)).strip()  # noqa: E731
    e = clean(ev)
    return bool(e) and e in clean(src)


class Counter:
    def __init__(self) -> None:
        self.tp = self.fp = self.fn = 0

    def add(self, tp: int, fp: int, fn: int) -> None:
        self.tp += tp; self.fp += fp; self.fn += fn  # noqa: E702

    def prf(self) -> dict:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else (1.0 if not self.fn else 0.0)
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else (1.0 if not self.fp else 0.0)
        f = 2 * p * r / (p + r) if p + r else 0.0
        return dict(p=p, r=r, f1=f, tp=self.tp, fp=self.fp, fn=self.fn)


def match_items(preds: list[str], golds: list[list[list[str]]]) -> tuple[int, int, int, list[int]]:
    """Returns tp, fp, fn and for each pred the gold index it matched (-1 none).
    A pred matching an already-matched gold is a duplicate: ignored (neither tp nor fp)."""
    matched_gold: set[int] = set()
    pred_gold = []
    tp = fp = 0
    for p in preds:
        gi = next((i for i, g in enumerate(golds) if has_all(p, g)), -1)
        pred_gold.append(gi)
        if gi == -1:
            fp += 1
        elif gi not in matched_gold:
            matched_gold.add(gi)
            tp += 1
    return tp, fp, len(golds) - len(matched_gold), pred_gold


def score_record(rec: dict) -> dict:
    msg, gold = MSG[rec["id"]], MSG[rec["id"]]["gold"]
    src = msg["text"]
    out = {c: [0, 0, 0] for c in CATS}
    halluc = dict(total=0, ev_fab=0, ungrounded=0, bad_iso_guess=0)
    extra = dict(status_err=0, gold_epistemic=len(gold["proposals"]) + len(gold["uncertain"]),
                 due_total=0, due_ok=0)
    try:
        a = Analysis.model_validate_json(rec["content"])
    except Exception:  # noqa: BLE001
        a = None
    sp = prefix_set(src)
    gold_ent = [g for k in ("people", "orgs", "locations") for g in gold[k]]
    if a is None:
        out["entities"] = [0, 0, len(gold_ent)]
        out["actions"] = [0, 0, len(gold["actions"])]
        out["decisions"] = [0, 0, len(gold["decisions"])]
        out["facts"] = [0, 0, len(gold["facts"])]
        out["temporal"] = [0, 0, len(gold["dates"]) + sum(1 for x in gold["actions"] if x.get("due"))]
        out["epistemic"] = [0, 0, extra["gold_epistemic"]]
        extra["due_total"] = sum(1 for x in gold["actions"] if x.get("due"))
        return dict(c=out, h=halluc, x=extra, valid=False)

    # entities
    ents = a.people + a.organizations + a.locations
    tp, fp, fn, _ = match_items(ents, [[[k for k in g]] for g in gold_ent])
    out["entities"] = [tp, fp, fn]
    for e in ents:
        halluc["total"] += 1
        if not grounded_text(e, sp, all_tokens=True):
            halluc["ungrounded"] += 1

    def items(cat: str, preds, gold_list):
        tp, fp, fn, pg = match_items([p.text for p in preds], [g["m"] for g in gold_list])
        for p in preds:
            halluc["total"] += 1
            if not evidence_ok(p.evidence, src):
                halluc["ev_fab"] += 1
            elif not grounded_text(p.text, sp):
                halluc["ungrounded"] += 1
        return tp, fp, fn

    out["decisions"] = list(items("decisions", a.decisions, gold["decisions"]))
    out["facts"] = list(items("facts", a.facts, gold["facts"]))
    eps = a.proposals + a.uncertain
    out["epistemic"] = list(items("epistemic", eps, gold["proposals"] + gold["uncertain"]))
    # status errors: decisions/facts predicted that actually match a gold proposal/uncertain item
    g_eps = [g["m"] for g in gold["proposals"] + gold["uncertain"]]
    seen = set()
    for p in a.decisions + a.facts:
        gi = next((i for i, g in enumerate(g_eps) if has_all(p.text, g)), -1)
        if gi != -1 and gi not in seen:
            seen.add(gi)
            extra["status_err"] += 1

    # actions (+ due dates)
    acts = [(f"{x.task} {x.assignee or ''}", x) for x in a.action_items]
    tp, fp, fn, pg = match_items([t for t, _ in acts], [g["m"] for g in gold["actions"]])
    out["actions"] = [tp, fp, fn]
    for t, x in acts:
        halluc["total"] += 1
        if not evidence_ok(x.evidence, src):
            halluc["ev_fab"] += 1
        elif not grounded_text(x.task, sp):
            halluc["ungrounded"] += 1
    for gi, g in enumerate(gold["actions"]):
        if g.get("due"):
            extra["due_total"] += 1
            for (t, x), pgi in zip(acts, pg):
                if pgi == gi and x.due_iso == g["due"]:
                    extra["due_ok"] += 1
                    break

    # temporal: dates
    ttp = tfp = tfn = 0
    used = set()
    for d in a.dates:
        halluc["total"] += 1
        if not evidence_ok(d.evidence, src):
            halluc["ev_fab"] += 1
        gi = next((i for i, g in enumerate(gold["dates"])
                   if any(norm(k) in norm(d.text + " " + d.evidence) for k in g["keys"])), -1)
        if gi == -1:
            tfp += 1
        elif gi in used:
            continue
        else:
            used.add(gi)
            if d.iso == gold["dates"][gi]["iso"]:
                ttp += 1
            else:
                tfp += 1
                tfn += 1
                if gold["dates"][gi]["iso"] is None and d.iso is not None:
                    halluc["bad_iso_guess"] += 1
    tfn += len(gold["dates"]) - len(used)
    # due-date correctness counts as temporal too
    due_fail = extra["due_total"] - extra["due_ok"]
    out["temporal"] = [ttp + extra["due_ok"], tfp + due_fail, tfn + due_fail]
    return dict(c=out, h=halluc, x=extra, valid=True)


def aggregate(recs: list[dict]) -> dict:
    cs = {c: Counter() for c in CATS}
    h = defaultdict(int)
    x = defaultdict(int)
    valid = 0
    for r in recs:
        s = r["score"]
        valid += s["valid"]
        for c in CATS:
            cs[c].add(*s["c"][c])
        for k, v in s["h"].items():
            h[k] += v
        for k, v in s["x"].items():
            x[k] += v
    cat = {c: cs[c].prf() for c in CATS}
    tot = max(h["total"], 1)
    return dict(
        n=len(recs), schema_valid_rate=valid / len(recs) if recs else 0,
        categories=cat, macro_f1=statistics.mean(v["f1"] for v in cat.values()),
        hallucination=dict(rate=(h["ev_fab"] + h["ungrounded"]) / tot,
                           evidence_fabricated=h["ev_fab"] / tot, ungrounded_text=h["ungrounded"] / tot,
                           ambiguous_date_guessed=h["bad_iso_guess"], predicted_items=h["total"]),
        status_error_rate=x["status_err"] / x["gold_epistemic"] if x["gold_epistemic"] else 0,
        due_accuracy=x["due_ok"] / x["due_total"] if x["due_total"] else None,
    )


def pct(v: list[float], q: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def main(raw_dir: Path) -> dict:
    report: dict = {}
    for f in sorted(raw_dir.glob("*.jsonl")):
        if f.name.endswith(".meta.jsonl"):
            continue
        recs = [json.loads(line) for line in f.read_text().splitlines()]
        if not recs:
            continue
        for r in recs:
            r["score"] = score_record(r)
        meta_f = f.with_suffix(".meta.jsonl")
        meta = json.loads(meta_f.read_text().splitlines()[-1]) if meta_f.exists() else {}
        groups = {
            "all": recs,
            "az_pure": [r for r in recs if MSG[r["id"]]["lang"] == "az"],
            "az_primary_incl_mixed": [r for r in recs if MSG[r["id"]]["lang"].startswith("az")],
            "mixed": [r for r in recs if "-" in MSG[r["id"]]["lang"]],
            "en": [r for r in recs if MSG[r["id"]]["lang"] == "en"],
            "ru": [r for r in recs if MSG[r["id"]]["lang"] == "ru"],
        }
        per_rep = [aggregate([r for r in recs if r["rep"] == k])["macro_f1"]
                   for k in sorted({r["rep"] for r in recs})]
        walls = [r["wall_s"] for r in recs]
        report[f.stem] = dict(
            model=recs[0]["model"], think=recs[0]["think"],
            groups={k: aggregate(v) for k, v in groups.items() if v},
            macro_f1_per_rep=per_rep,
            macro_f1_sd=statistics.pstdev(per_rep) if len(per_rep) > 1 else 0.0,
            failures=dict(invalid=sum(not r["schema_valid"] for r in recs),
                          empty_content=sum(r["content_empty"] for r in recs),
                          truncated=sum(r["done_reason"] == "length" for r in recs),
                          think_field_used=sum(r["thinking_chars"] > 0 for r in recs)),
            latency=dict(median_s=statistics.median(walls), p95_s=pct(walls, 0.95),
                         median_tokens=statistics.median([r["eval_count"] or 0 for r in recs]),
                         median_thinking_chars=statistics.median([r["thinking_chars"] for r in recs])),
            vram=meta,
        )
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), ensure_ascii=False, indent=1))
