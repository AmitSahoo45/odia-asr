from odia_asr.normalize import normalize


def test_danda_and_punctuation_become_spaces():
    assert normalize("ସେ ଘରକୁ ଫେରିଲା ।") == "ସେ ଘରକୁ ଫେରିଲା"
    assert normalize("କ, ଖ? ଗ! ଘ; ଙ: ଚ.") == "କ ଖ ଗ ଘ ଙ ଚ"


def test_precomposed_nukta_letters_become_letter_plus_nukta():
    assert normalize("ଡ଼") == "ଡ଼"  # RRA (U+0B5C) -> DDA + nukta
    assert normalize("ଢ଼") == "ଢ଼"  # RHA (U+0B5D) -> DDHA + nukta
    assert normalize("ଉଡ଼ିଗଲା") == normalize("ଉଡ଼ିଗଲା")


def test_invisible_format_characters_are_dropped():
    assert normalize("ସ‌ହରକୁ") == "ସହରକୁ"  # zero-width non-joiner
    assert normalize("କ୍‍ଷ") == "କ୍ଷ"  # zero-width joiner
    assert normalize("﻿କଥା​") == "କଥା"  # byte-order mark, zero-width space


def test_combining_marks_are_kept():
    conjunct = "କ୍ଷି"  # ka, virama, ssa, vowel sign i
    assert normalize(conjunct) == conjunct
    candrabindu = "ମୁଁ"  # ma, vowel sign u, candrabindu
    assert normalize(candrabindu) == candrabindu
    assert normalize("ରାମଃ") == "ରାମଃ"  # visarga


def test_odia_digits_become_ascii():
    assert normalize("୧୨୩ ଟଙ୍କା") == "123 ଟଙ୍କା"
    assert normalize("୦୯") == "09"


def test_apostrophes_hyphens_quotes_and_pipes_become_spaces():
    assert normalize("ମା'ଝିଅ") == "ମା ଝିଅ"
    assert normalize("ଧୀରେ-ଧୀରେ") == "ଧୀରେ ଧୀରେ"
    assert normalize("“ସେ” ‘କହିଲା’ – ହଁ!") == "ସେ କହିଲା ହଁ"
    assert normalize("ଏହା | ସେହା ॥") == "ଏହା ସେହା"


def test_latin_letters_are_case_folded():
    assert normalize("ମୁଁ Office ଯାଉଛି.") == "ମୁଁ office ଯାଉଛି"


def test_whitespace_is_collapsed():
    assert normalize("  କ   ଖ\tଗ\nଘ ଙ ") == "କ ଖ ଗ ଘ ଙ"


def test_empty_and_punctuation_only_texts_become_empty():
    assert normalize("") == ""
    assert normalize(" । , ? ") == ""


def test_normalising_twice_changes_nothing():
    samples = ["ଉଡ଼ିଗଲା, “ହଁ” ।", "ସ‌ହରକୁ Office ୧୨", "ମା'ଝିଅ - ଧୀରେ"]
    for s in samples:
        assert normalize(normalize(s)) == normalize(s)
