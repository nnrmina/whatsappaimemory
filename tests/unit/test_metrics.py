from scripts.benchmark_asr import cer, edit_distance, wer


def test_edit_distance():
    assert edit_distance(list("kitten"), list("sitting")) == 3


def test_wer_cer():
    assert wer("a b c d", "a x c d") == 0.25
    assert wer("Salam, dünya!", "salam dünya") == 0.0  # eval-only normalization
    assert cer("abcd", "abxd") == 0.25
