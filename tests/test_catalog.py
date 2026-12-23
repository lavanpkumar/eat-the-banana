"""FR-02 / FR-07: catalog search, alias rules, staleness."""

from __future__ import annotations

import pytest

from api.catalog import (
    SEED_CATALOG,
    AliasRuleViolation,
    CatalogEntry,
    catalog_version,
    search,
    validate_aliases,
)


def entries() -> list[CatalogEntry]:
    return [
        CatalogEntry("banana", "Banana", ["kela"], True, "SPOILAGE"),
        CatalogEntry("bell_pepper", "Bell pepper", ["capsicum"], False, None),
        CatalogEntry("eggplant", "Aubergine", ["eggplant", "brinjal"], False, None),
        CatalogEntry("mango", "Mango", ["aam"], False, None),
    ]


def test_prefix_ranks_above_substring():
    results = search(entries(), "ban")
    assert results[0].id == "banana"


def test_alias_finds_canonical_entry():
    """FR-02: typing an alias surfaces the canonical entry."""
    for query, expected in [("kela", "banana"), ("capsicum", "bell_pepper"), ("brinjal", "eggplant")]:
        results = search(entries(), query)
        assert results and results[0].id == expected, query


def test_display_name_differs_from_alias_and_both_work():
    """`eggplant` is the alias; `Aubergine` is the display name."""
    assert search(entries(), "auberg")[0].id == "eggplant"
    assert search(entries(), "eggpl")[0].id == "eggplant"


def test_empty_query_returns_everything():
    assert len(search(entries(), "  ")) == len(entries())


def test_no_match_returns_empty_list_for_the_ui_to_render_a_state():
    """FR-02: an explicit 'we don't support that yet' state, not a blank list —
    the API returns nothing, the client owns the copy."""
    assert search(entries(), "zzzz") == []


def test_supported_entries_rank_first_within_a_tier():
    tied = [
        CatalogEntry("mango", "Mango", [], False, None),
        CatalogEntry("mandarin", "Mandarin", [], True, "SPOILAGE"),
    ]
    assert search(tied, "man")[0].id == "mandarin"


def test_plantain_may_not_be_an_alias_of_banana():
    """R-12: aliases are synonyms, never near-neighbours. A plantain is not a
    banana as far as this model is concerned, and aliasing it routes an
    out-of-distribution image into a classifier that must answer."""
    with pytest.raises(AliasRuleViolation, match="near-neighbours"):
        validate_aliases("banana", ["kela", "plantain"])


def test_seed_catalog_obeys_the_alias_rule():
    for entry in SEED_CATALOG:
        validate_aliases(entry["id"], entry["aliases"])


def test_catalog_version_changes_with_content():
    before = catalog_version(entries())
    changed = entries()
    changed[1].supported = True
    assert catalog_version(changed) != before
    assert catalog_version(entries()) == before
