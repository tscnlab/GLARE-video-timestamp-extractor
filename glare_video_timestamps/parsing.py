"""Parse clock/datetime displays while retaining the observed decimal digits."""

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal


CLOCK_PATTERN = re.compile(r"(?P<hour>\d{1,2}):(?P<minute>\d{2}):(?P<second>\d{2})(?:[.,](?P<fraction>\d{1,6}))?")
DATE_PATTERN = re.compile(r"(?P<year>\d{4})[-/](?P<month>\d{2})[-/](?P<day>\d{2})[ T]+(?P<clock>.+)")


@dataclass(frozen=True)
class ParsedTimestamp:
    """A validated displayed reading, with its original temporal precision."""

    timestamp: str
    kind: str
    fraction_digits: int
    precision_s: str
    clock_seconds: str
    date_value: str | None = None

    @property
    def ordering_seconds(self):
        """Return exact Decimal seconds for QC ordering, preserving fractions."""
        day = date.fromisoformat(self.date_value).toordinal() if self.date_value else 0
        return Decimal(day * 86400) + Decimal(self.clock_seconds)


def normalize_text(value):
    """Normalize whitespace and common OCR glyph confusions without adding digits."""
    text = str(value).strip().upper().replace("：", ":").replace("，", ",").replace("．", ".")
    text = text.translate(str.maketrans({"O": "0", "I": "1", "L": "1", "S": "5"}))
    return re.sub(r"\s+", " ", text)


def parse_timestamp(value, timestamp_format="auto"):
    """Return normalized text and a parsed reading, or ``None`` for invalid text.

    Supported formats are HH:MM:SS, HH:MM:SS with 1–6 decimal digits, and
    YYYY-MM-DD (or YYYY/MM/DD) followed by the same clock. Decimal dots and
    commas are accepted. Dates are naive wall dates: no timezone is inferred.
    The fractional part is never padded, interpolated, or reduced.
    """
    if timestamp_format not in {"auto", "clock", "datetime"}:
        raise ValueError("timestamp_format must be auto, clock or datetime")
    normalized = normalize_text(value)
    date_match = DATE_PATTERN.fullmatch(normalized)
    date_value = None
    clock_text = normalized
    if date_match:
        if timestamp_format == "clock":
            return normalized, None
        try:
            date_value = date(int(date_match["year"]), int(date_match["month"]), int(date_match["day"])).isoformat()
        except ValueError:
            return normalized, None
        clock_text = date_match["clock"]
    elif timestamp_format == "datetime":
        return normalized, None
    # Spaces around clock separators are OCR typography, not missing digits.
    clock_text = clock_text.replace(" ", "")
    match = CLOCK_PATTERN.fullmatch(clock_text)
    if match is None:
        return normalized, None
    hour, minute, second = (int(match[name]) for name in ("hour", "minute", "second"))
    if hour > 23 or minute > 59 or second > 59:
        return normalized, None
    fraction = match["fraction"] or ""
    digits = len(fraction)
    suffix = f".{fraction}" if fraction else ""
    canonical = f"{hour:02d}:{minute:02d}:{second:02d}{suffix}"
    if date_value:
        canonical = f"{date_value}T{canonical}"
    whole_seconds = hour * 3600 + minute * 60 + second
    clock_seconds = f"{whole_seconds}{suffix}"
    precision = "1" if not digits else "0." + "0" * (digits - 1) + "1"
    return normalized, ParsedTimestamp(
        canonical, "datetime" if date_value else "clock", digits, precision,
        clock_seconds, date_value,
    )
