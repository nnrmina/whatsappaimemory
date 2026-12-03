"""Conservative entity-name grounding for temporal memory experiments.

This is a candidate implementation, not production code.
"""

import re
import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("İ", "i").casefold()
    return re.sub(r"[^\w]+", " ", text).strip()


def _matches_token(entity_token: str, source_token: str) -> bool:
    """Match an exact token or a small set of known Azerbaijani inflections."""

    if entity_token == source_token:
        return True

    # The noun "layihə" occurs in several inflected forms.
    project_forms = {
        "layihə": {
            "layihə",
            "layihəsi",
            "layihəsinin",
            "layihəsinə",
            "layihəni",
            "layihədə",
            "layihədən",
        },
        "layihəsi": {
            "layihəsi",
            "layihəsinin",
            "layihəsinə",
            "layihəsini",
            "layihəsində",
            "layihəsindən",
        },
    }

    return source_token in project_forms.get(entity_token, set())


def is_strict_entity_grounded(entity: str, source_text: str) -> bool:
    """Require an ordered, contiguous match of all entity-name tokens."""

    entity_tokens = normalize(entity).split()
    source_tokens = normalize(source_text).split()

    if not entity_tokens or not source_tokens:
        return False

    n = len(entity_tokens)

    for start in range(len(source_tokens) - n + 1):
        window = source_tokens[start:start + n]

        if all(
            _matches_token(et, st)
            for et, st in zip(entity_tokens, window)
        ):
            return True

    return False


if __name__ == "__main__":
    cases = [
        (
            "Kamera layihəsi",
            "Kamera layihəsinin büdcəsi 20 min manatdır.",
            True,
        ),
        (
            "WhatsApp layihəsi",
            "WhatsApp layihəsinin büdcəsi 35 min manatdır.",
            True,
        ),
        (
            "Kamera layihəsi",
            "WhatsApp layihəsinin büdcəsi 35 min manatdır.",
            False,
        ),
        (
            "Kamera layihəsi",
            "Layihənin büdcəsi 20 min manatdır.",
            False,
        ),
        (
            "Kamera layihəsi",
            "Kamera layihəsinə baxacağıq.",
            True,
        ),
        (
            "Kamera layihəsi",
            "Kameralar layihəsinin büdcəsi 20 min manatdır.",
            False,
        ),
    ]

    passed = 0

    print("========== STRICT ENTITY GROUNDING V1 ==========")

    for index, (entity, message, expected) in enumerate(cases, 1):
        actual = is_strict_entity_grounded(entity, message)
        ok = actual == expected

        passed += int(ok)

        print(
            f"TEST {index}: {'PASS' if ok else 'FAIL'} "
            f"| expected={expected} | actual={actual}"
        )

    print("\n========== SUMMARY ==========")
    print(f"Passed: {passed}/{len(cases)}")

    assert passed == len(cases), "Strict grounding regression failed"

    print("RESULT: PASS")
    print("No application files or database records modified.")
