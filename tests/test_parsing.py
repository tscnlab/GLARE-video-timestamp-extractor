"""Protect the distinction between observed display precision and inferred time."""

import unittest
from decimal import Decimal

from glare_video_timestamps.parsing import parse_timestamp


class ParsingTests(unittest.TestCase):
    """Validate whole-second, fractional and dated clock formats."""

    def test_whole_seconds_do_not_gain_fractional_digits(self):
        """A low-resolution display remains exactly low resolution."""
        _, value = parse_timestamp("14:49:31")
        self.assertEqual(value.timestamp, "14:49:31")
        self.assertEqual(value.fraction_digits, 0)
        self.assertEqual(value.precision_s, "1")
        self.assertEqual(value.clock_seconds, "53371")

    def test_fraction_digits_and_trailing_zeros_are_preserved(self):
        """Fractional text is not rounded, padded or converted through floats."""
        for suffix in ("6", "69", "698", "6980", "69800", "698000"):
            _, value = parse_timestamp(f"10:33:28.{suffix}")
            self.assertEqual(value.timestamp, f"10:33:28.{suffix}")
            self.assertEqual(value.clock_seconds, f"38008.{suffix}")
            self.assertEqual(value.fraction_digits, len(suffix))
        _, comma = parse_timestamp("10:33:28,698")
        self.assertEqual(comma.timestamp, "10:33:28.698")
        self.assertEqual(comma.precision_s, "0.001")

    def test_valid_dates_are_retained_without_timezone(self):
        """Calendar validation rejects impossible dates without inventing context."""
        for text in ("2026-08-18 10:33:28.698", "2026/08/18T10:33:28,698"):
            _, value = parse_timestamp(text)
            self.assertEqual(value.timestamp, "2026-08-18T10:33:28.698")
            self.assertEqual(value.kind, "datetime")
            self.assertEqual(value.ordering_seconds % Decimal(86400), Decimal("38008.698"))
        self.assertIsNone(parse_timestamp("2025-02-29 10:33:28")[1])

    def test_invalid_partial_and_timezone_strings_are_not_salvaged(self):
        """A parser cannot rescue a plausible-looking substring by adding digits."""
        for text in ("10:33", "25:01:02", "12:61:02", "12:59:60", "10:33:28.",
                     "10:33:28.1234567", "x10:33:28", "10:33:28Z", ""):
            self.assertIsNone(parse_timestamp(text)[1], text)

    def test_common_ocr_glyphs_and_explicit_format(self):
        """Typographic normalization is auditable and format restrictions apply."""
        normalized, value = parse_timestamp("1O : 33 : 28.698")
        self.assertEqual(normalized, "10 : 33 : 28.698")
        self.assertEqual(value.timestamp, "10:33:28.698")
        self.assertIsNone(parse_timestamp("10:33:28", "datetime")[1])
        self.assertIsNone(parse_timestamp("2026-08-18 10:33:28", "clock")[1])


if __name__ == "__main__":
    unittest.main()
