from lab_ai.textutil import norm, redact, tokenize


def test_norm_strips_counters_case_and_spaces():
    assert norm("  Inbox (3) ") == "inbox"
    assert norm("Network  &   Internet") == "network & internet"


def test_tokenize_drops_stopwords():
    assert tokenize("How do I change the DNS?") == ["change", "dns"]


def test_redact_removes_personal_data():
    out = redact("mail budi@kampus.ac.id C:\\Users\\budi> nim 2101234567")
    assert "budi@kampus.ac.id" not in out
    assert "C:\\Users\\<user>" in out
    assert "2101234567" not in out
    assert "8.8.8.8" == redact("8.8.8.8")  # short numbers are kept
