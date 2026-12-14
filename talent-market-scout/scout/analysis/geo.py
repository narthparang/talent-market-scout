"""Just enough geography to match postings to a requested market.

Job feeds put an *eligibility* string where you expect a location: "US Only",
"Worldwide", "UK Only", "Bengaluru". A Texas request should match a US-remote
posting (a Texas candidate can take it) but not a UK-only one. That is what this
module decides, with a small explicit map rather than a guess.
"""
from __future__ import annotations

import re

US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut",
    "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa",
    "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan",
    "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada",
    "new hampshire", "new jersey", "new mexico", "new york", "north carolina",
    "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania", "rhode island",
    "south carolina", "south dakota", "tennessee", "texas", "utah", "vermont",
    "virginia", "washington", "west virginia", "wisconsin", "wyoming",
}

US_CITIES = {
    "austin", "dallas", "houston", "san antonio", "fort worth", "new york", "nyc",
    "boston", "seattle", "san francisco", "chicago", "atlanta", "denver", "los angeles",
    "miami", "phoenix", "philadelphia", "richmond",
}

INDIA_CITIES = {
    "bangalore", "bengaluru", "hyderabad", "pune", "mumbai", "delhi", "new delhi",
    "chennai", "noida", "gurgaon", "gurugram", "kolkata", "ahmedabad",
}

COUNTRY_OF_PLACE = {
    **{state: "US" for state in US_STATES},
    **{city: "US" for city in US_CITIES},
    **{city: "IN" for city in INDIA_CITIES},
    "india": "IN", "usa": "US", "us": "US", "united states": "US", "america": "US",
    "uk": "GB", "united kingdom": "GB", "england": "GB", "london": "GB",
    "canada": "CA", "toronto": "CA", "vancouver": "CA",
    "germany": "DE", "berlin": "DE", "munich": "DE",
    "france": "FR", "paris": "FR", "netherlands": "NL", "amsterdam": "NL",
    "spain": "ES", "madrid": "ES", "ireland": "IE", "dublin": "IE",
    "australia": "AU", "sydney": "AU", "melbourne": "AU",
    "singapore": "SG", "uae": "AE", "dubai": "AE", "malaysia": "MY",
    "kuala lumpur": "MY", "poland": "PL", "portugal": "PT", "italy": "IT",
    "europe": "EU", "emea": "EU", "apac": "APAC", "asia": "APAC", "latam": "LATAM",
}

COUNTRY_ALIASES = {
    "US": {"us", "usa", "united states", "america", "u.s.", "us only", "united states of america"},
    "GB": {"uk", "united kingdom", "england", "gb", "uk only", "great britain"},
    "IN": {"india", "in", "bharat"},
    "CA": {"canada", "canadian"},
    "DE": {"germany", "deutschland"},
    "EU": {"europe", "emea", "eu"},
    "AU": {"australia", "aus"},
}

REMOTE_WORDS = ("remote", "worldwide", "anywhere", "global", "distributed")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def country_of(location: str) -> str | None:
    """Country for a requested location ("Texas" -> "US", "Bangalore" -> "IN")."""
    text = _clean(location)
    if not text:
        return None
    for place, country in sorted(COUNTRY_OF_PLACE.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"(?<![a-z]){re.escape(place)}(?![a-z])", text):
            return country
    return None


def posting_country(location: str) -> str | None:
    """Country an eligibility string restricts to ("US Only" -> "US")."""
    text = _clean(location)
    if not text:
        return None
    for country, aliases in COUNTRY_ALIASES.items():
        for alias in aliases:
            if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", text):
                return country
    return country_of(text)


def is_remote_anywhere(location: str) -> bool:
    text = _clean(location)
    return any(word in text for word in REMOTE_WORDS)
