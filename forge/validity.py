"""Deterministic expiry check. A small model can be handed today's date and the expiry date and
still compare them wrongly, so the comparison is repeated in code. It reads English dates written
as "13 November 2026" or "2026-11-13" after words such as "until"; other formats are not checked."""
from __future__ import annotations

import datetime as dt
import re

MONTHS = ("january february march april may june july august september october november december").split()
DATE = r"(\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:" + "|".join(MONTHS) + r")\s+\d{4})"
EXPIRY = re.compile(r"\b(?:until|valid till|valid through|expires? on|expiry date:?)\s+" + DATE, re.I)
SAYS_EXPIRED = re.compile(r"\bexpired\b|\bno longer valid\b|\bnot (?:still |currently )?valid\b|\binvalid\b", re.I)
SAYS_VALID = re.compile(r"\bstill valid\b|\bis (?:currently )?valid\b(?!\s+(?:until|till|through))", re.I)


def _parse(text: str) -> dt.date | None:
    try:
        if "-" in text:
            return dt.date.fromisoformat(text)
        day, month, year = text.split()
        return dt.date(int(year), MONTHS.index(month.lower()) + 1, int(day))
    except ValueError:
        return None


def contradiction(answer: str, cited_texts: list[str], today: dt.date) -> str | None:
    """An error message if the verdict contradicts the cited expiry date. Stays silent when the
    cited passages hold no expiry date, or dates on both sides of today (cannot tell which applies)."""
    dates = {d for text in cited_texts for m in EXPIRY.finditer(" ".join(text.split()))
             if (d := _parse(m.group(1)))}
    if not dates:
        return None
    all_past, all_current = all(d < today for d in dates), all(d >= today for d in dates)
    claims_expired = bool(SAYS_EXPIRED.search(answer))
    claims_valid = not claims_expired and bool(SAYS_VALID.search(answer))
    shown = ", ".join(sorted(d.isoformat() for d in dates))
    if all_past and claims_valid:
        return (f"wrong date comparison: the cited expiry date {shown} is BEFORE today ({today}), "
                "so it has expired. Say it has expired and give both dates")
    if all_current and claims_expired:
        return (f"wrong date comparison: the cited expiry date {shown} is not before today ({today}), "
                "so it is still valid. Say it is still valid and give both dates")
    return None
