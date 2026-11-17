"""FROZEN benchmark dataset (24 messages: AZ 10, EN 4, RU 4, AZ/EN 3, AZ/RU 3).

Authored BEFORE any model was run; must not be edited after seeing results (see the
SHA256 recorded in docs/LLM_BENCHMARK.md). All messages are synthetic.

Gold format
- people/orgs/locations: list of key-groups; each group = alternatives (stems, casefolded)
  of ONE entity.
- dates: {"keys": [...], "iso": "YYYY-MM-DD" | None}; None = genuinely ambiguous (model must
  output null, not guess).
- actions/decisions/proposals/uncertain/facts: {"m": [[alt, alt], [alt]]} — an item matches a
  gold item if for EVERY inner list at least one alternative occurs in the item text.
  Actions may carry "due": ISO date.
- Categories: decision = firmly agreed/decided; proposal = suggested, not agreed;
  uncertain = possible/maybe/unconfirmed; fact = stated information.
"""
from datetime import date, timedelta

D = date.fromisoformat


def iso(d: date) -> str:
    return d.isoformat()


def nxt(base: date, weekday: int) -> str:
    """Next occurrence of weekday (Mon=0) strictly after base."""
    return iso(base + timedelta(days=(weekday - base.weekday() - 1) % 7 + 1))


B = D("2026-11-17")  # Tuesday
T = iso(B)
TOMORROW = iso(B + timedelta(days=1))
YESTERDAY = iso(B - timedelta(days=1))
DAY_AFTER = iso(B + timedelta(days=2))
FRI, MON, THU, WED = nxt(B, 4), nxt(B, 0), nxt(B, 3), nxt(B, 2)

MESSAGES = [
    # ---------------- Azerbaijani ----------------
    dict(id="az01", lang="az", sent_at=T, text=(
        "Salam Elçin, sabah saat 15:00-da Delta Group ilə müqavilənin şərtlərini müzakirə "
        "edəcəyik. Zəhmət olmasa qiymət təklifinin yenilənmiş versiyasını bu axşama qədər mənə göndər."),
        gold=dict(people=[["elçin"]], orgs=[["delta group"]], locations=[],
                  dates=[dict(keys=["sabah"], iso=TOMORROW), dict(keys=["axşam"], iso=T)],
                  actions=[dict(m=[["qiymət"], ["göndər"]], due=T)],
                  decisions=[], proposals=[], uncertain=[],
                  facts=[dict(m=[["15:00", "15"], ["müqavil"]])])),
    dict(id="az02", lang="az", sent_at=T, text=(
        "Rəşadla danışdıq, qərara gəldik ki, layihəni noyabrın 25-dək təhvil verək. "
        "Kamran test hissəsinə cavabdeh olacaq."),
        gold=dict(people=[["rəşad"], ["kamran"]], orgs=[], locations=[],
                  dates=[dict(keys=["25"], iso="2026-11-25")], actions=[],
                  decisions=[dict(m=[["təhvil"], ["25"]])], proposals=[], uncertain=[],
                  facts=[dict(m=[["kamran"], ["test"]])])),
    dict(id="az03", lang="az", sent_at=T, text=(
        "Nərgiz təklif etdi ki, bəlkə görüşü cümə günü keçirək, amma hələ qərar vermədik. "
        "Mən Aysellə də yoxlamalıyam."),
        gold=dict(people=[["nərgiz"], ["aysel"]], orgs=[], locations=[],
                  dates=[dict(keys=["cümə"], iso=FRI)],
                  actions=[dict(m=[["aysel"], ["yoxla"]])],
                  decisions=[], proposals=[dict(m=[["görüş"], ["cümə"]])], uncertain=[], facts=[])),
    dict(id="az04", lang="az", sent_at=T, text=(
        "Müştəri deyir ki, ödənişi ola bilsin gələn ay edəcək, amma dəqiq tarix demədi. "
        "Qiymət 12 000 manatdır."),
        gold=dict(people=[], orgs=[], locations=[],
                  dates=[dict(keys=["gələn ay"], iso=None)], actions=[], decisions=[], proposals=[],
                  uncertain=[dict(m=[["ödəniş"], ["gələn ay", "ay"]])],
                  facts=[dict(m=[["12 000", "12000", "12 000"]])])),
    dict(id="az05", lang="az", sent_at=T, text=(
        "Leyla xanım söz verdi ki, cümə günü hesabatı göndərəcək. Mən isə Kapital Bankla "
        "əlaqə saxlayıb kredit şərtlərini dəqiqləşdirməliyəm."),
        gold=dict(people=[["leyla"]], orgs=[["kapital bank"]], locations=[],
                  dates=[dict(keys=["cümə"], iso=FRI)],
                  actions=[dict(m=[["hesabat"], ["göndər"]], due=FRI),
                           dict(m=[["kapital", "bank"], ["kredit", "əlaqə"]])],
                  decisions=[], proposals=[], uncertain=[], facts=[])),
    dict(id="az06", lang="az", sent_at=T, text=(
        "Dünən Bakıda Rəşadla görüşdük. Müqaviləni imzalamağa razılaşdıq, imza tarixi 1 dekabr olacaq."),
        gold=dict(people=[["rəşad"]], orgs=[], locations=[["bakı"]],
                  dates=[dict(keys=["dünən"], iso=YESTERDAY), dict(keys=["1 dekabr"], iso="2026-12-01")],
                  actions=[], decisions=[dict(m=[["müqavil"], ["imza"]])], proposals=[], uncertain=[], facts=[])),
    dict(id="az07", lang="az", sent_at=T, text=(
        "Salam, nə vaxt görüşə bilərik? Layihənin büdcəsi barədə də fikrini bilmək istəyirəm."),
        gold=dict(people=[], orgs=[], locations=[], dates=[], actions=[], decisions=[],
                  proposals=[], uncertain=[], facts=[])),
    dict(id="az08", lang="az", sent_at=T, text=(
        "Birigün Sumqayıtda Azercell ofisində təqdimat olacaq, Elçin də iştirak edəcək."),
        gold=dict(people=[["elçin"]], orgs=[["azercell"]], locations=[["sumqayıt"]],
                  dates=[dict(keys=["birigün", "biri gün"], iso=DAY_AFTER)], actions=[],
                  decisions=[], proposals=[], uncertain=[],
                  facts=[dict(m=[["təqdimat"], ["azercell", "sumqayıt"]])])),
    dict(id="az09", lang="az", sent_at=T, text=(
        "Gələn həftə üçün planlaşdırılan görüş ləğv olundu. Nərgiz yeni tarixi sonra bildirəcək."),
        gold=dict(people=[["nərgiz"]], orgs=[], locations=[],
                  dates=[dict(keys=["gələn həftə"], iso=None)],
                  actions=[dict(m=[["nərgiz"], ["tarix"]])], decisions=[], proposals=[], uncertain=[],
                  facts=[dict(m=[["görüş"], ["ləğv"]])])),
    dict(id="az10", lang="az", sent_at=T, text=(
        "Salam. Qərar verdik ki, Delta Group-a 10% endirim edək. Aysel sənədləri hazırlasın, "
        "24 noyabra qədər. Ola bilər ki, onlar əlavə şərt də istəsinlər."),
        gold=dict(people=[["aysel"]], orgs=[["delta group"]], locations=[],
                  dates=[dict(keys=["24 noyabr"], iso="2026-11-24")],
                  actions=[dict(m=[["aysel", "sənəd"], ["hazırla"]], due="2026-11-24")],
                  decisions=[dict(m=[["10"], ["endirim"]])], proposals=[],
                  uncertain=[dict(m=[["əlavə"], ["şərt"]])], facts=[])),
    # ---------------- English ----------------
    dict(id="en01", lang="en", sent_at=T, text=(
        "Hi Sarah, let's meet this Thursday at 10am to review the Q4 budget. "
        "Please send me the draft by Monday."),
        gold=dict(people=[["sarah"]], orgs=[], locations=[],
                  dates=[dict(keys=["thursday"], iso=THU), dict(keys=["monday"], iso=MON)],
                  actions=[dict(m=[["draft"], ["send"]], due=MON)], decisions=[],
                  proposals=[dict(m=[["meet"], ["thursday", "budget"]])], uncertain=[], facts=[])),
    dict(id="en02", lang="en", sent_at=T, text=(
        "We decided to go with Vendor Alpha instead of Vendor Beta. Tom will sign the contract tomorrow."),
        gold=dict(people=[["tom"]], orgs=[["vendor alpha"], ["vendor beta"]], locations=[],
                  dates=[dict(keys=["tomorrow"], iso=TOMORROW)],
                  actions=[dict(m=[["tom"], ["sign"]], due=TOMORROW)],
                  decisions=[dict(m=[["alpha"]])], proposals=[], uncertain=[], facts=[])),
    dict(id="en03", lang="en", sent_at=T, text=(
        "I think maybe we could postpone the launch to January, but nothing is confirmed yet. "
        "The server costs are 3,400 USD per month."),
        gold=dict(people=[], orgs=[], locations=[],
                  dates=[dict(keys=["january"], iso=None)], actions=[], decisions=[], proposals=[],
                  uncertain=[dict(m=[["postpone", "launch"], ["january"]])],
                  facts=[dict(m=[["3,400", "3400"]])])),
    dict(id="en04", lang="en", sent_at=T, text=(
        "Reminder: the invoice from Orion Ltd was paid on 12 November. "
        "Anna asked whether we can reduce the delivery time."),
        gold=dict(people=[["anna"]], orgs=[["orion"]], locations=[],
                  dates=[dict(keys=["12 november"], iso="2026-11-12")], actions=[], decisions=[],
                  proposals=[], uncertain=[], facts=[dict(m=[["invoice"], ["paid"]])])),
    # ---------------- Russian ----------------
    dict(id="ru01", lang="ru", sent_at=T, text=(
        "Привет, Дмитрий! Завтра в 11:00 встреча с Газпромом по договору. "
        "Подготовь, пожалуйста, презентацию до вечера."),
        gold=dict(people=[["дмитри"]], orgs=[["газпром"]], locations=[],
                  dates=[dict(keys=["завтра"], iso=TOMORROW), dict(keys=["вечер"], iso=T)],
                  actions=[dict(m=[["презентац"], ["подготов"]], due=T)], decisions=[], proposals=[],
                  uncertain=[], facts=[dict(m=[["11:00", "11"], ["встреч"]])])),
    dict(id="ru02", lang="ru", sent_at=T, text=(
        "Мы договорились, что платёж будет в пятницу. Ольга отправит счёт сегодня."),
        gold=dict(people=[["ольг"]], orgs=[], locations=[],
                  dates=[dict(keys=["пятниц"], iso=FRI), dict(keys=["сегодня"], iso=T)],
                  actions=[dict(m=[["ольг", "счёт", "счет"], ["отправ"]], due=T)],
                  decisions=[dict(m=[["платёж", "платеж"], ["пятниц"]])], proposals=[], uncertain=[], facts=[])),
    dict(id="ru03", lang="ru", sent_at=T, text=(
        "Возможно, мы перенесём встречу на следующую неделю, но Игорь пока не подтвердил. "
        "Бюджет проекта — 25 000 евро."),
        gold=dict(people=[["игор"]], orgs=[], locations=[],
                  dates=[dict(keys=["следующую неделю", "следующая неделя"], iso=None)],
                  actions=[], decisions=[], proposals=[],
                  uncertain=[dict(m=[["перен"], ["встреч"]])],
                  facts=[dict(m=[["25 000", "25000"]])])),
    dict(id="ru04", lang="ru", sent_at=T, text=(
        "Вчера в Москве подписали акт с компанией Вектор. Следующий платёж по графику 5 декабря."),
        gold=dict(people=[], orgs=[["вектор"]], locations=[["москв"]],
                  dates=[dict(keys=["вчера"], iso=YESTERDAY), dict(keys=["5 декабря"], iso="2026-12-05")],
                  actions=[], decisions=[], proposals=[], uncertain=[],
                  facts=[dict(m=[["акт"], ["подпис"]]), dict(m=[["платёж", "платеж"], ["5 декабря", "декабр"]])])),
    # ---------------- Mixed AZ/EN ----------------
    dict(id="mx01", lang="az-en", sent_at=T, text=(
        "Salam Elçin, sabah standup-dan sonra client call var, please prepare the demo deck. "
        "Deadline is Friday."),
        gold=dict(people=[["elçin"]], orgs=[], locations=[],
                  dates=[dict(keys=["sabah"], iso=TOMORROW), dict(keys=["friday"], iso=FRI)],
                  actions=[dict(m=[["demo", "deck"], ["prepare", "hazırla"]], due=FRI)],
                  decisions=[], proposals=[], uncertain=[],
                  facts=[dict(m=[["client call", "call"], ["sabah", "standup"]])])),
    dict(id="mx02", lang="az-en", sent_at=T, text=(
        "Nərgiz said the budget is 8 000 manat for Q1. Contract-ı Rəşad imzalayacaq 30 noyabrda."),
        gold=dict(people=[["nərgiz"], ["rəşad"]], orgs=[], locations=[],
                  dates=[dict(keys=["30 noyabr"], iso="2026-11-30")],
                  actions=[dict(m=[["rəşad"], ["imza", "sign"]], due="2026-11-30")],
                  decisions=[], proposals=[], uncertain=[],
                  facts=[dict(m=[["8 000", "8000"]])])),
    dict(id="mx03", lang="az-en", sent_at=T, text=(
        "Maybe biz meeting-i çərşənbə günü edək? Kamran hələ confirm etməyib."),
        gold=dict(people=[["kamran"]], orgs=[], locations=[],
                  dates=[dict(keys=["çərşənbə"], iso=WED)], actions=[], decisions=[],
                  proposals=[dict(m=[["meeting", "görüş"], ["çərşənbə"]])], uncertain=[], facts=[])),
    # ---------------- Mixed AZ/RU ----------------
    dict(id="mr01", lang="az-ru", sent_at=T, text=(
        "Salam Aysel, завтра в 14:00 встреча с Каспий Банком, hazırlıq üçün qiymət cədvəlini göndər."),
        gold=dict(people=[["aysel"]], orgs=[["каспий"]], locations=[],
                  dates=[dict(keys=["завтра"], iso=TOMORROW)],
                  actions=[dict(m=[["qiymət", "цен", "прайс"], ["göndər", "отправ"]])],
                  decisions=[], proposals=[], uncertain=[],
                  facts=[dict(m=[["14:00", "14"], ["встреч"]])])),
    dict(id="mr02", lang="az-ru", sent_at=T, text=(
        "Rəşad сказал, что договор подписан вчера, ödəniş isə 2 dekabrda olacaq."),
        gold=dict(people=[["rəşad"]], orgs=[], locations=[],
                  dates=[dict(keys=["вчера"], iso=YESTERDAY), dict(keys=["2 dekabr"], iso="2026-12-02")],
                  actions=[], decisions=[], proposals=[], uncertain=[],
                  facts=[dict(m=[["договор"], ["подпис"]]), dict(m=[["ödəniş", "платеж", "платёж"], ["dekabr", "декабр"]])])),
    dict(id="mr03", lang="az-ru", sent_at=T, text=(
        "Мы решили, что презентацию проведёт Leyla, Sumqayıtda, cümə günü."),
        gold=dict(people=[["leyla"]], orgs=[], locations=[["sumqayıt"]],
                  dates=[dict(keys=["cümə"], iso=FRI)], actions=[],
                  decisions=[dict(m=[["презентац"], ["leyla"]])], proposals=[], uncertain=[], facts=[])),
]

assert len(MESSAGES) == 24 and len({m["id"] for m in MESSAGES}) == 24
