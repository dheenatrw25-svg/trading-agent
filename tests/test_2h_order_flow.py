import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src import data_engine


class TwoHourOrderFlowTests(unittest.TestCase):
    def test_order_book_imbalance_uses_only_levels_inside_price_radius(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "bids": [["99", "2"], ["98", "1"], ["97.99", "100"]],
            "asks": [["101", "1"], ["102", "1"], ["102.01", "100"]],
        }

        with patch.object(data_engine.requests, "get", return_value=response):
            context = data_engine.fetch_order_book_imbalance(100.0)

        self.assertEqual(context["bid_volume_within_radius_btc"], 3.0)
        self.assertEqual(context["ask_volume_within_radius_btc"], 2.0)
        self.assertEqual(context["bid_ask_imbalance_ratio"], 1.5)
        self.assertEqual(context["nearest_liquidity_magnet"], "BELOW")
        self.assertEqual(context["order_book_radius_pct"], 2.0)

    def test_trap_sweeps_compare_latest_candle_with_previous_four_hours(self):
        previous = [
            {"High": 100.0, "Low": 90.0, "Close": 95.0}
            for _ in range(16)
        ]
        bull_sweep = pd.DataFrame(
            previous + [{"High": 101.0, "Low": 94.0, "Close": 99.0}]
        )
        bear_sweep = pd.DataFrame(
            previous + [{"High": 99.0, "Low": 89.0, "Close": 91.0}]
        )

        self.assertEqual(
            data_engine._calculate_trap_sweeps(bull_sweep),
            {"bull_trap_sweep": True, "bear_trap_sweep": False},
        )
        self.assertEqual(
            data_engine._calculate_trap_sweeps(bear_sweep),
            {"bull_trap_sweep": False, "bear_trap_sweep": True},
        )


if __name__ == "__main__":
    unittest.main()
