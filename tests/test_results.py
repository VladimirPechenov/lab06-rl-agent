from lab06.audit import audit


def test_published_evidence():
    """Сверяет опубликованные показатели без архива весов из Release."""
    audit()
