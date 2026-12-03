"""Deterministic synthetic sources with labels assigned by the fixture author."""
from datetime import date, timedelta

LANGUAGES = {
    "az": ("az",), "ru": ("ru",), "en": ("en",),
    "az-ru": ("az", "ru"), "az-en": ("az", "en"),
    "ru-en": ("ru", "en"), "az-ru-en": ("az", "ru", "en"),
}
# Each entry has equivalent AZ, RU and EN wording. Names and values are synthetic.
PHRASES = {
    "fact": ("{p} layihəsinin büdcəsi {n} AZN-dir.", "Бюджет проекта {p} составляет {n} AZN.",
             "The {p} project budget is {n} AZN."),
    "decision": ("{p} layihəsi üçün {x} seçməyə qərar verdik.", "Для проекта {p} решили выбрать {x}.",
                 "We decided to select {x} for project {p}."),
    "proposal": ("{p} layihəsi üçün {x} təklif edirəm.", "Для проекта {p} предлагаю {x}.",
                 "I propose {x} for project {p}."),
    "action": ("{a}, {x} sənədini sabah göndər.", "{a}, отправь документ {x} завтра.",
               "{a}, send the {x} document tomorrow."),
    "commitment": ("{a} {x} sənədini sabah göndərəcəyinə söz verdi.",
                   "{a} обещал отправить документ {x} завтра.",
                   "{a} promised to send the {x} document tomorrow."),
    "uncertain": ("{p} layihəsinin büdcəsi bəlkə {n} AZN-dir. Bu, təsdiqlənməyib.",
                  "Возможно, бюджет проекта {p} — {n} AZN. Это не подтверждено.",
                  "The {p} project budget may be {n} AZN. It is unconfirmed."),
    "negated": ("{x} seçimi barədə qərar vermədik.", "Мы не принимали решения выбрать {x}.",
                "We did not decide to select {x}."),
    "question": ("{x} sənədini kim göndərəcək?", "Кто отправит документ {x}?", "Who will send the {x} document?"),
    "noise": ("hə, başa düşdüm, sağ ol!", "угу, ясно, спасибо!", "got it, thanks!"),
    "organization": ("{o} şirkətinin təklifi {x}-dir.", "{o} предложила {x}.", "{o} proposed {x}."),
    "past": ("{d} tarixində {p} layihəsinin büdcəsi {n} AZN idi.",
             "На {d} бюджет проекта {p} составлял {n} AZN.",
             "On {d}, the {p} project budget was {n} AZN."),
    "ambiguous": ("{x} sənədini gələn ay göndər.", "Отправь документ {x} в следующем месяце.",
                  "Send the {x} document next month."),
    "noisy": ("{a} ee {x} senedini sabah gonder.", "{a} э ну документ {x} отправь завтра.",
              "{a} uh send the {x} doc tomorrow."),
}
TOMORROW = dict(zip(("az", "ru", "en"), ("sabah", "завтра", "tomorrow")))
MONTH = dict(zip(("az", "ru", "en"), ("gələn ay", "в следующем месяце", "next month")))
SCENARIOS = (
    ("fact", "decision"), ("proposal", "negated"), ("action", "commitment"),
    ("uncertain", "fact"), ("question", "noise"), ("organization", "decision"),
    ("past", "fact"), ("ambiguous", "proposal"), ("noisy", "question"),
    ("action", "action"), ("proposal", "decision"), ("negated", "uncertain"),
    ("organization", "action"), ("noise", "noise"),
)
SMOKE = ["main-az-00", "main-ru-01", "main-en-02", "main-az-ru-03", "main-az-en-04",
         "main-ru-en-05", "main-az-ru-en-06", "main-az-07", "main-ru-08", "main-en-09"]


def generate():
    """Return paired sources and keyed gold records, independent of model output."""
    cases, keys = [], []
    for group, languages in LANGUAGES.items():
        for index in range(30):
            deep = index >= 28
            scenario = SCENARIOS[index % len(SCENARIOS)] if not deep else (
                ("past", "uncertain", "fact", "negated") if index == 28 else
                ("noisy", "proposal", "ambiguous", "decision", "question")
            )
            scenario = scenario if len(languages) < 3 or len(scenario) >= 3 else (*scenario, "noise")
            case_id = f"{'deep' if deep else 'main'}-{group}-{index:02}"
            sent = date(2026, 4, 1) + timedelta(days=index)
            gold = {"id": case_id, "items": [], "entities": [], "negated_decision": False,
                    "ambiguous": False}
            lines = []
            if deep or index in (16, 23):
                lines.extend(PHRASES["noise"][("az", "ru", "en").index(languages[k % len(languages)])]
                             for k in range(120 if deep else 24))
            categories = {"fact": "facts", "past": "facts", "decision": "decisions",
                          "proposal": "proposals", "organization": "proposals",
                          "commitment": "commitments", "uncertain": "uncertain",
                          "action": "action_items", "ambiguous": "action_items", "noisy": "action_items"}
            for part, kind in enumerate(scenario):
                lang = languages[part % len(languages)]
                li = ("az", "ru", "en").index(lang)
                p = ("Lumen", "Nacre", "Vectra", "Silex")[(index + (0 if kind == "past" or "past" in scenario else part)) % 4]
                x = ("Orbito", "Tandem", "Modulo", "Vanta")[(index + part) % 4]
                if kind == "negated" and "proposal" in scenario:
                    x = ("Orbito", "Tandem", "Modulo", "Vanta")[index % 4]
                a = ("Ayla", "Timur", "Elina", "Sabir")[(index + part) % 4]
                o = ("Novarel", "Arcovia", "Kintaro")[index % 3]
                n = 4300 + index * 170 + part * 290
                d = (sent - timedelta(days=7)).isoformat()
                evidence = PHRASES[kind][li].format(p=p, x=x, a=a, o=o, n=n, d=d)
                lines.append(evidence)
                if kind in ("action", "commitment", "noisy"):
                    gold["entities"].append(["people", a])
                if kind == "organization":
                    gold["entities"].append(["organizations", o])
                if kind == "negated":
                    gold["negated_decision"] = True
                if kind in ("ambiguous", "question"):
                    gold["ambiguous"] = True
                if kind in categories:
                    anchors = [p, str(n)] if kind in ("fact", "past", "uncertain") else [x]
                    attributes = {}
                    if kind in ("fact", "past"):
                        attributes["entity_name"] = p
                    if kind in ("action", "noisy"):
                        attributes["assignee"] = a
                    if kind == "commitment":
                        attributes["committer"] = a
                    if kind in ("action", "noisy", "commitment", "ambiguous"):
                        iso = None if kind == "ambiguous" else (sent + timedelta(days=1)).isoformat()
                        attributes["due_iso"] = iso
                        gold["items"].append({"category": "dates", "anchors": [MONTH[lang] if iso is None else TOMORROW[lang]],
                                              "attributes": {"iso": iso}, "evidence": evidence, "lang": lang})
                    if kind == "past":
                        gold["items"].append({"category": "dates", "anchors": [d], "attributes": {"iso": d},
                                              "evidence": evidence, "lang": lang})
                    gold["items"].append({"category": categories[kind], "anchors": anchors,
                                          "attributes": attributes, "evidence": evidence, "lang": lang})
            unique = {}
            for item in gold["items"]:
                key = (item["category"], tuple(item["anchors"]), tuple(item["attributes"].items()))
                if item["category"] == "dates" and key in unique:
                    unique[key]["evidence_alternatives"].append(item["evidence"])
                    continue
                item["evidence_alternatives"] = [item["evidence"]]
                unique[key] = item
            gold["items"] = list(unique.values())
            gold["entities"] = sorted({tuple(entity) for entity in gold["entities"]})
            cases.append({"id": case_id, "lang": group, "sent_at": sent.isoformat(),
                          "stage": "deep" if deep else "main", "scenario": list(scenario),
                          "text": "\n".join(lines)})
            keys.append(gold)
    return cases, keys
