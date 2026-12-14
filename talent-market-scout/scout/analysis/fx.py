"""Currency conversion.

The brief reports pay in one currency. Rates come from a dated snapshot file
(data/fx-rates.json) refreshed from a public reference source, and every
conversion is disclosed in the run notes, because a converted salary is an
approximation, not a fact from the posting.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class FxTable:
    base: str
    date: str
    source: str
    rates: dict[str, float]

    def rate(self, src: str, dst: str) -> float | None:
        src, dst = (src or self.base).upper(), (dst or self.base).upper()
        if src == dst:
            return 1.0
        src_rate = self.rates.get(src)
        dst_rate = self.rates.get(dst)
        if not src_rate or not dst_rate:
            return None
        return dst_rate / src_rate

    def convert(self, amount: float, src: str, dst: str) -> float | None:
        rate = self.rate(src, dst)
        return None if rate is None else amount * rate

    def note(self, pairs: list[str], target: str) -> str:
        converted = ", ".join(sorted(set(pairs)))
        return (
            f"converted to {target.upper()} using the {self.source} snapshot dated {self.date}"
            + (f" ({converted})" if converted else "")
        )


EMPTY = FxTable(base="USD", date="unknown", source="none", rates={"USD": 1.0})


def load_fx(path: str | Path) -> FxTable:
    try:
        raw = json.loads(Path(path).read_text())
        return FxTable(
            base=raw.get("base", "USD"),
            date=raw.get("date", "unknown"),
            source=raw.get("source", "snapshot"),
            rates={k.upper(): float(v) for k, v in raw["rates"].items()},
        )
    except Exception:
        return EMPTY
