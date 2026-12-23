"""Produce catalog (FR-07) and search ranking (FR-02).

Catalog authoring rule (§3.4, R-12): **aliases are synonyms for the same
physical produce, never near-neighbours.** `kela` is a banana. A plantain is
not — aliasing it would route an out-of-distribution image straight into a
two-class classifier that has to answer. The seed list below obeys that rule and
`validate_aliases` enforces it against a denylist of known near-neighbours.

The catalog is served from the backend, not compiled into the client, so
registering a model makes a produce type supported without an app release (P4).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

# Near-neighbours that must never appear as an alias of the mapped produce type.
FORBIDDEN_ALIASES: dict[str, set[str]] = {
    "banana": {"plantain", "plantains", "cooking banana", "matoke"},
    "lime": {"lemon"},
    "lemon": {"lime"},
    "clementine": {"orange"},
}

SEED_CATALOG: list[dict] = [
    {"id": "banana", "display": "Banana", "aliases": ["kela", "nanas", "banane"]},
    {"id": "apple", "display": "Apple", "aliases": ["seb"]},
    {"id": "avocado", "display": "Avocado", "aliases": ["alligator pear"]},
    {"id": "bell_pepper", "display": "Bell pepper", "aliases": ["capsicum", "sweet pepper"]},
    {"id": "eggplant", "display": "Aubergine", "aliases": ["eggplant", "brinjal", "baingan"]},
    {"id": "mango", "display": "Mango", "aliases": ["aam"]},
    {"id": "orange", "display": "Orange", "aliases": ["santra"]},
    {"id": "potato", "display": "Potato", "aliases": ["aloo", "spud"]},
    {"id": "strawberry", "display": "Strawberry", "aliases": []},
    {"id": "tomato", "display": "Tomato", "aliases": ["tamatar"]},
]


class AliasRuleViolation(ValueError):
    pass


def validate_aliases(produce_id: str, aliases: list[str]) -> None:
    forbidden = FORBIDDEN_ALIASES.get(produce_id, set())
    offending = sorted({a for a in aliases if a.lower() in forbidden})
    if offending:
        raise AliasRuleViolation(
            f"{produce_id}: {offending} are near-neighbours, not synonyms. "
            "Aliases must name the same physical produce (§3.4, R-12)."
        )


@dataclass
class CatalogEntry:
    id: str
    display: str
    aliases: list[str]
    supported: bool
    question: str | None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "display": self.display,
            "aliases": self.aliases,
            "supported": self.supported,
            "question": self.question,
        }


def build_catalog(rows: list[dict], registry) -> list[CatalogEntry]:
    """Merge stored produce types with what the registry can actually serve.

    `supported` is derived, never stored: it is true only when a model for that
    produce has cleared the M2 gate (P5).
    """
    entries: list[CatalogEntry] = []
    for row in rows:
        manifest = registry.latest_for_produce(row["id"])
        supported = row["id"] in registry.supported_produce_ids()
        entries.append(
            CatalogEntry(
                id=row["id"],
                display=row["display"],
                aliases=row["aliases"],
                supported=supported,
                question=manifest.question.value if (manifest and supported) else None,
            )
        )
    return entries


def catalog_version(entries: list[CatalogEntry]) -> str:
    """Cheap staleness check for FR-07 (ETag)."""
    payload = json.dumps([e.as_dict() for e in entries], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def search(entries: list[CatalogEntry], query: str) -> list[CatalogEntry]:
    """Rank by prefix match, then substring match, then alias match (FR-02)."""
    q = query.strip().lower()
    if not q:
        return entries

    ranked: list[tuple[int, str, CatalogEntry]] = []
    for entry in entries:
        display = entry.display.lower()
        aliases = [a.lower() for a in entry.aliases] + [entry.id.lower().replace("_", " ")]
        if display.startswith(q):
            rank = 0
        elif q in display:
            rank = 1
        elif any(a.startswith(q) for a in aliases):
            rank = 2
        elif any(q in a for a in aliases):
            rank = 3
        else:
            continue
        ranked.append((rank, display, entry))

    ranked.sort(key=lambda item: (item[0], not item[2].supported, item[1]))
    return [entry for _, _, entry in ranked]
