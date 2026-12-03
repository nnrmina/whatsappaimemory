"""Summarize checkpointed evaluations and paired uncertainty in Azerbaijani."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import random

from scripts.model_comparison.scoring import LIMITS, percentile, summarize, technical, weighted


def ranking(config, rows):
    results = []
    for model, metadata in config["inventory"]["models"].items():
        main = [r for r in rows if r["phase"] == "main" and r["model"] == model]
        if not main:
            continue
        phases = {phase: [r for r in rows if r["model"] == model and r["phase"] == phase]
                  for phase in ("smoke", "main", "deep")}
        final = summarize(main)
        langs = {lang: summarize([r for r in main if r["lang"] == lang]) for lang in sorted({r["lang"] for r in main})}
        perf = technical(main)
        score, components = weighted(final, langs, perf, config["inventory"]["capacity_mib"])
        results.append(dict(model=model, score=score, components=components, mode=metadata["think"],
                            complete=len(main) == 196, safety=all(final[k] <= v for k, v in LIMITS.items()),
                            final=final, parsed=summarize(main, "parsed"), validated=summarize(main, "validated"),
                            languages=langs, performance=perf,
                            smoke=technical(phases["smoke"]), deep=technical(phases["deep"]),
                            deep_quality=summarize([r for r in phases["deep"] if r["rep"] == 0]),
                            stability=stability({p: phases[p] for p in ("smoke", "deep")})))
    return sorted(results, key=lambda val: (val["complete"], val["safety"], val["score"]), reverse=True)


def stability(phases):
    grouped = defaultdict(list)
    for phase, rows in phases.items():
        for r in rows:
            grouped[phase, r["id"]].append(r)
    stats = {}
    for phase in phases:
        pairs = [p for (stage, _), p in grouped.items() if stage == phase and len(p) == 2]
        values = []
        for a, b in pairs:
            def signature(row):
                final = row["final"] or {}
                categories = ("facts", "decisions", "proposals", "action_items", "commitments", "uncertain", "dates")
                return {(cat, item.get("text", item.get("task", item.get("statement"))), item["evidence"],
                         item.get("assignee"), item.get("committer"), item.get("entity_name"),
                         item.get("iso"), item.get("due_iso"))
                        for cat in categories for item in final.get(cat, [])}
            if a["ok"] and b["ok"]:
                left, right = signature(a), signature(b)
                values.append(len(left & right) / len(left | right) if left | right else 1)
        stats[phase] = {"pairs": len(pairs), "both_valid": len(values),
                        "mean_exact_item_jaccard": sum(values) / len(values) if values else None}
    return stats


def paired(rows, first, second):
    """Resample the same authored scenario families for both models."""
    from scripts.model_comparison.scoring import f1

    keys = [(category, key) for category in ("facts", "decisions", "proposals", "action_items")
            for key in ("tp", "fp", "fn")]
    model_groups = {m: defaultdict(Counter) for m in (first, second)}
    for row in rows:
        if row["phase"] == "main" and row["model"] in model_groups:
            model_groups[row["model"]][row["template"]].update(row["scores"]["final"])
    if any(len(groups) != 14 for groups in model_groups.values()):
        return None
    vectors = {m: [[groups[i][f"{c}.{k}"] for c, k in keys] for i in range(14)]
               for m, groups in model_groups.items()}

    def score(m, sample):
        totals = [sum(vectors[m][i][j] for i in sample) for j in range(len(keys))]
        return f1(sum(totals[::3]), sum(totals[1::3]), sum(totals[2::3]))
    rng = random.Random(9217)
    diffs = []
    for _ in range(2000):
        sample = rng.choices(range(14), k=14)
        diffs.append(score(first, sample) - score(second, sample))
    return {"first": first, "second": second, "difference": score(first, range(14)) - score(second, range(14)),
            "ci95": [percentile(diffs, .025), percentile(diffs, .975)], "replicates": 2000}


def pct(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def value(v):
    return "—" if v is None else f"{v:.2f}"


def generate_report(directory: Path, config, rows):
    from scripts.model_comparison.run import write_json

    ranked = ranking(config, rows)
    complete = [m for m in ranked if m["complete"]]
    intervals = [paired(rows, complete[0]["model"], result["model"]) for result in complete[1:]] if complete else []
    models = config["inventory"]["models"]
    smoke = {model: technical([r for r in rows if r["phase"] == "smoke" and r["model"] == model])
             for model, meta in models.items() if meta["available"]}
    smoke_errors = Counter((r["model"], r["error"]["type"]) for r in rows if r["error"])
    covered = {m: {phase: sum(r["model"] == m and r["phase"] == phase for r in rows)
                   for phase in ("smoke", "main", "deep")} for m in models}
    write_json(directory / "metrics.json", dict(ranking=ranked, coverage=covered, smoke=smoke, paired_ci=intervals))
    with (directory / "model_ranking.csv").open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["rank", "model", "mode", "cases", "complete", "safety", "score", "primary_micro_f1",
                         "facts_f1", "decision_f1", "proposal_f1", "action_f1", "unsupported_fact_rate",
                         "false_decision_case_rate", "warm_median_s", "warm_p95_s", "peak_vram_mib"])
        for i, row in enumerate(ranked, 1):
            q, p = row["final"], row["performance"]
            writer.writerow([i, row["model"], row["mode"], p["cases"], row["complete"], row["safety"], row["score"],
                             q["primary_micro_f1"], *(q["categories"][k]["f1"] for k in
                             ("facts", "decisions", "proposals", "action_items")), q["unsupported_fact_rate"],
                             q["false_decision_case_rate"], p["warm"]["median"], p["warm"]["p95"], p["peak_vram_mib"]])

    notes = ["# Xəta təhlili", "", "Bütün identifikatorlar sintetik hallara aiddir.", "",
             "| Model | Mərhələ | Hal | Rep | Servis xətası | Yanlış qərar | Dəstəksiz fakt | Yanlış layihə | Yanlış şəxs |",
             "|---|---|---|---:|---|---:|---:|---:|---:|"]
    for row in sorted(rows, key=lambda r: (r["phase"], r["model"], r["id"], r["rep"])):
        final = row["scores"]["final"]
        errors = (final["false.decision_case"], final["unsupported.fact"], final.get("entity_name.wrong", 0),
                  final.get("assignee.wrong", 0) + final.get("committer.wrong", 0))
        if row["error"] or any(errors) or any(not a["schema_valid"] for a in row["attempts"]):
            notes.append(f"| {row['model']} | {row['phase']} | {row['id']} | {row['rep']} | "
                         f"{row['error']['type'] if row['error'] else '—'} | "
                         + " | ".join(str(n) for n in errors) + " |")
    (directory / "error_analysis.md").write_text("\n".join(notes) + "\n")

    hw = config["inventory"]
    lines = [
        "# Phase 7.5 — Yerli LLM müqayisəsi", "",
        f"{hw['gpu']}, {hw['capacity_mib']} MiB VRAM, sürücü {hw['driver']}, "
        f"Ollama {hw['ollama']}, Python {hw['python']}. Başlanğıcda {hw['initial_free_mib']} MiB boş idi.", "",
        "## Ölçülmüş əhatə", "",
        "| Model | Kvant | Digest | Native kontekst | Think | Smoke | Əsas | Çətin |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for m, meta in models.items():
        if not meta["available"]:
            lines.append(f"| {m} | quraşdırılmayıb | — | — | — | 0 | 0 | 0 |")
            continue
        mode = {None: "göndərilməyib", False: "false", "low": "low"}[meta["think"]]
        c = covered[m]
        lines.append(f"| {m} | {meta['quantization']} | `{meta['digest'][:16]}` | "
                     f"{', '.join(str(v) for v in meta['native_context'].values())} | {mode} | "
                     f"{c['smoke']}/14 | {c['main']}/196 | {c['deep']}/28 |")
    lines += [
        "", "## Dataset və metod", "",
        "196 əsas, 14 ayrıca çətin hal. Hər dil qrupunda 28 əsas və 2 çətin hal var. "
        "Smoke əsas dəstdən əvvəlcədən seçilmiş 10 halı əhatə edir, dörd hal iki toxumla təkrarlanır. "
        "Etiketlər sintetikdir, proqramla yoxlanılıb və müstəqil annotasiya gözləyir. "
        "Şablonlar təkrarlanır və nəticələr real WhatsApp paylanmasını təmsil etmir.", "",
        "Eyni production AnalysisService, prompt, Pydantic sxemi və retry qaydaları işlədi. "
        "Raw cavablar, sxemdən keçən çıxışlar, grounding/uncertainty yoxlamasından sonrakı nəticə "
        "və MemoryIngestionRequest ilə uyğun çıxış ayrılıqda saxlanıb. "
        "Verilənlər bazasında saxlanma, temporal supersession və modelin real səs tanıması ayrıca qiymətləndirilir.", "",
        "Bütün modellər üçün 8 192 kontekst, 6 144 çıxış limiti, temperature 0.2, top-p 0.9, top-k 20. "
        "Qwen-də thinking söndürülüb, GPT-OSS üçün low göndərilib, Gemma və Ministral üçün parametr buraxılıb. "
        "Bunlar ayrı icra profilləridir. VRAM və GPU istifadəsi bütün cihaz üzrə hər 250 ms-də nümunələnib. "
        "Soyuq hal başlananda model Ollama yaddaşında olmur. Bu ölçü əməliyyat sistemi keşini təmizləmir.", "",
        "F1 mətn lövbərlərinə və birəbir uyğunlaşdırmaya əsaslanır. Sitat ölçüsü ayrıca alt-sətir və span uyğunluğunu yoxlayır. "
        "Sinonimlər və sərbəst parafrazlar əlavə manual yoxlama tələb edə bilər. "
        "Dəstəksiz çıxarış ölçüsü hallüsinasiya üçün proksidir, semantik ekspert hökmü deyil.", "",
        "## Əsas qiymətləndirmə", "",
        "| Model | Bal | Fakt F1 | Qərar F1 | Təklif F1 | Tapşırıq F1 | Şəxs | Tarix | Layihə |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ranked:
        q = m["final"]
        label = m["model"] + (" *(qismən)*" if not m["complete"] else "")
        lines.append("| " + " | ".join([label, pct(m["score"]), *(pct(q["categories"][k]["f1"])
            for k in ("facts", "decisions", "proposals", "action_items")), pct(q["person_accuracy"]),
            pct(q["date_accuracy"]), pct(q["project_accuracy"])]) + " |")
    lines += ["", "## Dil üzrə əsas çıxarış micro-F1", "",
              "| Model | az | ru | en | az-ru | az-en | ru-en | az-ru-en |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ranked:
        lines.append("| " + " | ".join([m["model"], *(pct(m["languages"].get(lang, {}).get("primary_micro_f1"))
             for lang in ("az", "ru", "en", "az-ru", "az-en", "ru-en", "az-ru-en"))]) + " |")
    lines += ["", "## Təhlükəsizlik və performans", "",
              "| Model | Yanlış qərar olan hal | Dəstəksiz fakt | Verbatim sitat | JSON / sxem (1-ci) | Retry | "
              "Soyuq med / p95 s | İsti med / p95 s | Token/s med | VRAM MiB | GPU orta |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ranked:
        q, p = m["final"], m["performance"]
        lines.append("| " + " | ".join([m["model"], pct(q["false_decision_case_rate"]),
                     pct(q["unsupported_fact_rate"]), pct(q["evidence_exact"]),
                     f"{pct(p['first_json_rate'])} / {pct(p['first_schema_rate'])}", str(p["retries"]),
                     *(f"{value(p[key]['median'])} / {value(p[key]['p95'])}" for key in ("cold", "warm")),
                     value(p["tokens_per_second"]["median"]), str(p["peak_vram_mib"]),
                     value(p["mean_gpu_utilization"])]) + " |")
    lines += ["", "Əvvəlcədən qoyulmuş hədlər yanlış qərar olan hallar üçün 5%, dəstəksiz faktlar üçün 10%-dir. "
              "Bu hədləri aşan modellər sürət və VRAM hesabına təhlükəsizlik tələbinə uyğun sayıla bilməz.", "",
              "Digər siniflərin precision/recall/F1 nəticələri, negasiya və ambiqvitə, yanlış layihə və şəxs "
              "atribusiya ölçüləri, səhv tipləri, model yüklənməsi və stabilik detalları metrics.json və error_analysis.md-dadır.",
              "", "## Statistik qeyri-müəyyənlik və qərar", ""]
    for pair in intervals:
        lines.append(f"- {pair['first']} − {pair['second']} əsas micro-F1 fərqi {pct(pair['difference'])}, "
                     f"95% şablon-bootstrap intervalı [{pct(pair['ci95'][0])}, {pct(pair['ci95'][1])}].")
    finalists = [m for m in complete if m["safety"]]
    deep_done = len(complete) >= 1 and all(covered[m["model"]]["deep"] == 28 for m in complete[:3])
    if not complete:
        lines.append("Əsas mərhələ üzrə yekun müqayisə hələ yoxdur.")
    if not deep_done:
        lines.append("Çətin mərhələnin tamamlanması gözlənilir. Bu vəziyyətdə qalib elan edilmir.")
    if deep_done and finalists:
        candidate = finalists[0]
        lines.append(f"Əlavə production qiymətləndirməsi üçün ən yüksək ballı təhlükəsizlik-keçərli namizəd "
                     f"`{candidate['model']}` modelidir.")
        if any(pair["ci95"][0] <= 0 <= pair["ci95"][1] for pair in intervals):
            lines.append("Əsas keyfiyyət fərqlərinin bəziləri qeyri-müəyyəndir. Qəti qalib elan edilmir.")
    if deep_done and not finalists:
        lines.append("Heç bir tam qiymətləndirilmiş profil təhlükəsizlik hədlərinin hər ikisini keçmədi.")
    lines += ["", "Birdən çox modelin faydası bu təcrübədə ölçülməyib. Ansambl və marşrutlaşdırma hələ fərziyyədir. "
              "Sonrakı yoxlama üçün müstəqil annotasiya, düşünmə profilləri üzrə ayrıca müqayisə, "
              "real transkriptə bənzər uzun hallar və izolə temporal persistence sınağı tələb olunur.", "",
              f"Uğursuz yekun halların sayı {sum(smoke_errors.values())}. "
              "Benchmark yalnız yerli Ollama və GPU ölçmələrindən istifadə edib. Production model ayarı tətbiq edilməyib."]
    (directory / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n")
