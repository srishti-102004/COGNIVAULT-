import pytest

from cognivault.core.compare import Unit, compare_documents, compare_units, comparison_to_markdown, split_units
from cognivault.core.errors import CognivaultError
from cognivault.core.models import Section

from .conftest import make_pdf, make_txt


def U(*texts, page=None):
    return [Unit(text=t, page=page) for t in texts]


def kinds(c):
    return sorted(ch.kind for ch in c.changes)


def test_identical_documents_have_no_changes():
    a = U("The system stores data locally.", "Backups run every night.")
    c = compare_units(a, list(a))
    assert c.changes == [] and c.n_unchanged == 2 and c.similarity == 1.0


def test_added_and_removed_sentences():
    a = U("The office opens at nine.", "Parking is free for staff.")
    b = U("The office opens at nine.", "Visitors must sign in at reception.")
    c = compare_units(a, b, "old", "new")
    assert kinds(c) == ["added", "removed"]
    assert c.of_kind("removed")[0].a.text.startswith("Parking")
    assert c.of_kind("added")[0].b.text.startswith("Visitors")


def test_changed_number_is_flagged_as_potential_contradiction():
    a = U("Refunds are allowed within 14 days of purchase.")
    b = U("Refunds are allowed within 30 days of purchase.")
    c = compare_units(a, b)
    assert kinds(c) == ["contradiction"]
    assert "14" in c.changes[0].reason and "30" in c.changes[0].reason
    assert c.changes[0].similarity >= 0.5


def test_negation_flip_is_flagged():
    a = U("Employees are allowed to work remotely on Fridays.")
    b = U("Employees are not allowed to work remotely on Fridays.")
    c = compare_units(a, b)
    assert kinds(c) == ["contradiction"] and "negated" in c.changes[0].reason


def test_wording_change_without_conflict_is_just_changed():
    a = U("The server restarts automatically after an update.")
    b = U("The server restarts automatically once an update finishes.")
    c = compare_units(a, b)
    assert kinds(c) == ["changed"]


def test_double_negation_is_not_flagged():
    a = U("Staff may not enter the lab without a badge.")
    b = U("Staff may not enter the lab without a valid badge.")
    assert "contradiction" not in kinds(compare_units(a, b))


def test_unrelated_sentences_are_not_paired():
    c = compare_units(U("Bananas grow in warm climates."), U("The compiler optimises tight loops aggressively."))
    assert kinds(c) == ["added", "removed"]


def test_pairing_is_one_to_one_and_order_independent():
    a = U("Prices rose by 5 percent in March.", "Prices rose by 7 percent in April.")
    b = U("Prices rose by 7 percent in April.", "Prices rose by 9 percent in March.")
    c = compare_units(a, b)
    assert c.n_unchanged == 1 and kinds(c) == ["contradiction"]


def test_thousands_separator_and_decimals_not_misread():
    a = U("The fee is 1,000 dollars per year.")
    b = U("The fee is 1000 dollars per year.")
    assert compare_units(a, b).of_kind("contradiction") == []


def test_source_locations_are_preserved():
    a = [Unit(text="The pump runs for 10 minutes each cycle.", page=3, section="Operation")]
    b = [Unit(text="The pump runs for 20 minutes each cycle.", page=5, section="Operation")]
    ch = compare_units(a, b).changes[0]
    assert ch.a.loc == "page 3, Operation" and ch.b.loc == "page 5, Operation"


def test_split_units_drops_fragments_and_keeps_pages():
    units = split_units([Section(text="Short. This is a proper sentence here. Ok.\nAnother full sentence follows now.", page=2)])
    assert [u.text for u in units] == ["This is a proper sentence here.", "Another full sentence follows now."]
    assert all(u.page == 2 for u in units)


def test_large_documents_are_fast_and_bounded():
    import time

    a = [Unit(text=f"Sentence number {i} talks about topic {i % 50} in detail.") for i in range(3000)]
    b = [Unit(text=f"Sentence number {i} talks about topic {(i + 1) % 50} in detail.") for i in range(3000)]
    t0 = time.perf_counter()
    c = compare_units(a, b)
    assert time.perf_counter() - t0 < 15
    assert c.n_a == 3000 and not c.truncated


def test_compare_documents_end_to_end_with_pdf_pages(vault, ws):
    vault.import_file(ws.id, "v1.pdf", make_pdf(["Intro paragraph about the policy here.", "Refunds are allowed within 14 days of purchase."]))
    vault.import_file(ws.id, "v2.pdf", make_pdf(["Intro paragraph about the policy here.", "Refunds are allowed within 30 days of purchase.", "A brand new clause appears in this version."]))
    d = {x.filename: x for x in vault.list_documents(ws.id)}
    c = compare_documents(d["v1.pdf"], d["v2.pdf"])
    assert c.n_unchanged == 1
    contra = c.of_kind("contradiction")
    assert len(contra) == 1 and contra[0].a.page == 2 and contra[0].b.page == 2
    assert [x.b.text for x in c.of_kind("added")] == ["A brand new clause appears in this version."]
    md = comparison_to_markdown(c)
    assert "Potential contradictions (1)" in md and "page 2" in md and "candidates for human review" in md


def test_compare_same_document_or_missing_file_is_a_clear_error(vault, ws):
    vault.import_file(ws.id, "a.txt", make_txt("A sentence with enough words in it."))
    vault.import_file(ws.id, "b.txt", make_txt("Another sentence with enough words in it."))
    a, b = vault.list_documents(ws.id)
    with pytest.raises(CognivaultError, match="two different"):
        compare_documents(a, a)
    from pathlib import Path
    Path(a.stored_path).unlink()
    with pytest.raises(CognivaultError, match="missing"):
        compare_documents(a, b)
