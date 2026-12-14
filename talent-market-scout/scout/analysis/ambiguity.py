"""What makes a hiring request too vague to search.

Kept out of the model so the same rule runs in three places: the offline intake,
the re-check after a clarification round, and the tests. The model may find more
ambiguity than this; it may never find less, because the graph uses this to decide
whether the request is searchable at all.
"""
from __future__ import annotations

import re

from ..models import Ambiguity

BROAD_ROLES = {
    "engineer", "developer", "analyst", "manager", "designer", "consultant", "scientist",
    "architect", "specialist", "administrator", "executive", "associate", "programmer",
}

# Sub-country and supra-country granularities are ambiguous ("Texas" could be the
# whole state or one metro). A country on its own is a normal search granularity,
# so "Data Analyst, India" is not treated as ambiguous.
BARE_REGIONS = {
    "texas", "tx", "california", "ca", "florida", "new york", "new jersey", "illinois",
    "washington", "colorado", "georgia", "massachusetts", "pennsylvania", "ohio",
    "europe", "emea", "apac", "latam", "asia", "middle east", "north america",
}


def is_broad_role(role: str) -> bool:
    words = [w for w in re.split(r"[^a-z]+", (role or "").lower()) if w]
    if not words:
        return True
    if len(words) == 1 and words[0] in BROAD_ROLES:
        return True
    return all(w in BROAD_ROLES for w in words)


def detect(role: str, location: str, *, limit: int = 3) -> list[Ambiguity]:
    ambiguities: list[Ambiguity] = []
    if is_broad_role(role):
        ambiguities.append(
            Ambiguity(
                field="role",
                reason=f"'{role}' is a role family covering several disciplines",
                blocking=True,
            )
        )
    if not (location or "").strip():
        ambiguities.append(Ambiguity(field="location", reason="no location was given", blocking=True))
    elif location.strip().lower() in BARE_REGIONS:
        ambiguities.append(
            Ambiguity(
                field="location",
                reason=f"'{location}' is a whole region, not a single market",
                blocking=False,
            )
        )
    return ambiguities[:limit]
