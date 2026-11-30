
import math
import unittest

import pandas as pd

from analysis import (
    calculate_rsi,
    calculate_graham_value,
    analyze_sentiment,
    calculate_technical,
    check_defensive_criteria,
)


class TestAnalysis(unittest.TestCase):

    def test_graham_value(self):
        info = {
            "trailingEps": 20,
            "bookValue": 100,
        }

        result = calculate_graham_value(info)

        expected = math.sqrt(22.5 * 20 * 100)

        self.assertAlmostEqual(result, expected, places=2)

    def test_invalid_graham_value(self):
        info = {
            "trailingEps": -5,
            "bookValue": 100,
        }

        self.assertIsNone(calculate_graham_value(info))

    def test_rsi_range(self):
        prices = pd.Series(
            [100 + i for i in range(40)],
            dtype=float,
        )

        result = calculate_rsi(prices)

        self.assertTrue(
            0 <= result.dropna().iloc[-1] <= 100
        )

    def test_missing_debt_is_rejected(self):
        info = {
            "returnOnEquity": 0.20,
            "dividendYield": 0.02,
            "trailingPE": 15,
            "priceToBook": 2,
            "currentRatio": 2,
        }

        passed, details = check_defensive_criteria(
            info,
            "ITC.NS",
        )

        self.assertFalse(passed)
        self.assertIn("Debt", details["reason"])

    def test_bank_uses_separate_screen(self):
        info = {
            "returnOnEquity": 0.16,
            "returnOnAssets": 0.015,
            "dividendYield": 0.02,
            "priceToBook": 1.5,
        }

        passed, details = check_defensive_criteria(
            info,
            "HDFCBANK.NS",
        )

        self.assertTrue(passed)
        self.assertTrue(details["is_financial"])

    def test_negative_news(self):
        result = analyze_sentiment([
            "Company faces fraud investigation"
        ])

        self.assertLess(result["score"], 0)

    def test_positive_news(self):
        result = analyze_sentiment([
            "Company reports record profit and earnings beat"
        ])

        self.assertGreater(result["score"], 0)

    def test_technical_calculation(self):
        prices = pd.Series(
            [100 + i * 0.5 for i in range(250)],
            dtype=float,
        )

        history = pd.DataFrame({
            "Close": prices,
            "Open": prices,
            "High": prices + 1,
            "Low": prices - 1,
            "Volume": [100000] * 250,
        })

        result = calculate_technical(history)

        self.assertTrue(result["available"])
        self.assertIn(
            result["trend"],
            [
                "BULLISH",
                "BEARISH",
                "RECOVERING",
                "WEAK / SIDEWAYS",
            ],
        )

    def test_rsi_handles_constant_prices(self):
        prices = pd.Series([100.0] * 40)

        result = calculate_rsi(prices)

        self.assertTrue(
            pd.isna(result.iloc[-1])
            or 0 <= result.iloc[-1] <= 100
        )


if __name__ == "__main__":
    unittest.main()
