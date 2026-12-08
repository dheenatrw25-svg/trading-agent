import json
import datetime
import email.utils
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from src import market_predictor


class MarketPredictorHttpTests(unittest.TestCase):
    @staticmethod
    def forecast_context():
        return {
            "derivatives_data": {
                "open_interest": 1000.0,
                "current_funding_rate": 0.0001,
                "open_interest_change_pct": 0.3,
                "open_interest_trend": "rising",
                "taker_pressure_status": "Aggressive Bid Lifting (Bullish CVD)",
                "taker_buy_volume_btc": 12.0,
                "taker_sell_volume_btc": 9.0,
                "net_taker_volume_btc": 3.0,
                "oi_change_15m_pct": 0.2,
                "oi_change_1h_pct": 1.7,
                "taker_buy_sell_ratio_15m": 1.1,
                "taker_buy_sell_ratio_1h": 1.05,
                "taker_aggression_flag": "NEUTRAL",
                "bid_ask_imbalance_ratio": 1.5,
                "nearest_liquidity_magnet": "BELOW",
                "bull_trap_sweep": False,
                "bear_trap_sweep": True,
                "derivatives_data_notes": [],
            },
            "macro_context": {
                "dxy_latest_close": 103.2,
                "dxy_daily_change_pct": -0.15,
            },
            "order_book": {
                "largest_buy_wall": {
                    "price_usd": 99.0,
                    "notional_usd": 1_500_000.0,
                },
                "largest_sell_wall": {
                    "price_usd": 101.0,
                    "notional_usd": 1_200_000.0,
                },
            },
            "volume_profile": {
                "poc_price": 100.0,
                "value_area_high": 102.0,
                "value_area_low": 98.0,
            },
        }

    def setUp(self):
        self.playbook_patcher = patch(
            "src.pro_strategist.load_playbook",
            return_value="TEST MASTER PLAYBOOK",
        )
        self.lessons_patcher = patch(
            "src.evaluator.retrieve_past_lessons",
            return_value="2H HISTORICAL LESSONS",
        )
        self.playbook_patcher.start()
        self.lessons_patcher.start()
        self.addCleanup(self.playbook_patcher.stop)
        self.addCleanup(self.lessons_patcher.stop)

    def test_binance_spot_price_is_used_only_when_quote_is_fresh(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"symbol": "BTCUSDT", "price": "65000.25"}
        response.headers = {
            "Date": email.utils.format_datetime(
                datetime.datetime.now(datetime.timezone.utc),
                usegmt=True,
            )
        }

        with patch.object(market_predictor.requests, "get", return_value=response) as get:
            price, quoted_at = market_predictor.fetch_binance_spot_price()

        get.assert_called_once_with(
            market_predictor.BINANCE_SPOT_URL,
            params={"symbol": "BTCUSDT"},
            timeout=market_predictor.MARKET_DATA_TIMEOUT_SECONDS,
        )
        self.assertEqual(price, 65000.25)
        self.assertLessEqual(
            abs(
                (
                    datetime.datetime.now(datetime.timezone.utc) - quoted_at
                ).total_seconds()
            ),
            market_predictor.BINANCE_PRICE_MAX_AGE_SECONDS,
        )

    def test_binance_spot_price_rejects_stale_or_unverifiable_quotes(self):
        stale_response = Mock()
        stale_response.raise_for_status.return_value = None
        stale_response.json.return_value = {"price": "65000.25"}
        stale_response.headers = {
            "Date": email.utils.format_datetime(
                datetime.datetime.now(datetime.timezone.utc)
                - datetime.timedelta(seconds=market_predictor.BINANCE_PRICE_MAX_AGE_SECONDS + 10),
                usegmt=True,
            )
        }
        with (
            patch.object(market_predictor.requests, "get", return_value=stale_response),
            self.assertRaisesRegex(RuntimeError, "stale or future-dated"),
        ):
            market_predictor.fetch_binance_spot_price()

        stale_response.headers = {}
        with (
            patch.object(market_predictor.requests, "get", return_value=stale_response),
            self.assertRaisesRegex(RuntimeError, "no Date header"),
        ):
            market_predictor.fetch_binance_spot_price()

    def test_run_predictor_uses_live_binance_quote_as_forecast_baseline(self):
        execution_timestamp = datetime.datetime(
            2026, 1, 1, 12, 0, tzinfo=datetime.timezone.utc
        )
        metrics = {
            "current_price": 99.0,
            "source_candle_timestamp": "2026-01-01T11:45:00+00:00",
        }
        forecast = {
            "predicted_direction": "BULLISH",
            "confidence_score": 7,
            "expected_high_next_2h": 110.0,
            "expected_low_next_2h": 90.0,
            "projected_price_in_2h": 105.0,
            "predicted_scenario": "BTC may rise over the next two hours.",
        }
        micro_candles = object()
        feeds = self.forecast_context()
        with (
            patch.object(
                market_predictor,
                "generate_dual_chart",
                return_value=(object(), micro_candles, "chart.png"),
            ),
            patch.object(market_predictor, "calculate_metrics", return_value=metrics),
            patch.object(
                market_predictor,
                "fetch_binance_spot_price",
                return_value=(100.123456, execution_timestamp),
            ),
            patch.object(
                market_predictor.data_engine,
                "fetch_2h_order_flow_context",
                return_value=feeds["derivatives_data"],
            ) as order_flow,
            patch.object(
                market_predictor.data_engine,
                "fetch_macro_context",
                return_value=feeds["macro_context"],
            ) as macro,
            patch.object(
                market_predictor.data_engine,
                "fetch_order_book_walls",
                return_value=feeds["order_book"],
            ) as order_book,
            patch.object(
                market_predictor.chart_engine,
                "calculate_volume_profile",
                return_value=feeds["volume_profile"],
            ) as volume_profile,
            patch.object(
                market_predictor,
                "predict_next_2_hours",
                return_value=forecast,
            ) as predict,
            patch.object(market_predictor, "log_prediction", return_value={"saved": True}) as log,
        ):
            result = market_predictor.run_predictor()

        self.assertEqual(result, {"saved": True})
        order_flow.assert_called_once_with(micro_candles, 100.123456)
        macro.assert_called_once_with()
        order_book.assert_called_once_with()
        volume_profile.assert_called_once_with(micro_candles)
        self.assertEqual(predict.call_args.args[3], feeds["derivatives_data"])
        self.assertEqual(predict.call_args.args[4], feeds["macro_context"])
        self.assertEqual(predict.call_args.args[5], feeds["order_book"])
        self.assertEqual(predict.call_args.args[6], feeds["volume_profile"])
        self.assertIn("historical_lessons", predict.call_args.kwargs["prompt_payload"])
        self.assertEqual(metrics["current_price"], 100.123456)
        self.assertEqual(metrics["btc_price_at_prediction"], 100.123456)
        self.assertEqual(metrics["execution_timestamp"], execution_timestamp.isoformat())
        self.assertEqual(log.call_args.kwargs["issued_at"], execution_timestamp)

    def test_dry_run_returns_all_required_context_without_forecasting_or_logging(self):
        feeds = self.forecast_context()
        metrics = {
            "current_price": 100.0,
            "macro_trend": "BULLISH",
            "rsi_15m": 55.0,
            "atr_15m": 2.0,
            "recent_swing_high": 103.0,
            "recent_swing_low": 97.0,
            "source_candle_timestamp": "2026-01-01T11:45:00+00:00",
        }
        candles = Mock()
        candles.tail.return_value = candles
        with (
            patch.object(market_predictor, "download_clean_df", return_value=candles),
            patch.object(market_predictor, "calculate_metrics", return_value=metrics),
            patch.object(
                market_predictor,
                "fetch_binance_spot_price",
                return_value=(
                    100.0,
                    datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.timezone.utc),
                ),
            ),
            patch.object(
                market_predictor.data_engine,
                "fetch_macro_context",
                return_value=feeds["macro_context"],
            ),
            patch.object(
                market_predictor.data_engine,
                "fetch_2h_order_flow_context",
                return_value=feeds["derivatives_data"],
            ),
            patch.object(
                market_predictor.data_engine,
                "fetch_order_book_walls",
                return_value=feeds["order_book"],
            ),
            patch.object(
                market_predictor.chart_engine,
                "calculate_volume_profile",
                return_value=feeds["volume_profile"],
            ),
            patch.object(market_predictor, "predict_next_2_hours") as predict,
            patch.object(market_predictor, "log_prediction") as log,
        ):
            result = market_predictor.run_predictor(dry_run=True)

        payload = result["prompt_payload"]
        context = payload["supporting_context"]
        self.assertEqual(context["macro"]["dxy_daily_change_pct"], -0.15)
        self.assertEqual(context["derivatives"]["current_funding_rate"], 0.0001)
        self.assertEqual(context["derivatives"]["open_interest"], 1000.0)
        self.assertEqual(
            context["derivatives"]["taker_pressure_status"],
            "Aggressive Bid Lifting (Bullish CVD)",
        )
        self.assertEqual(context["order_book"]["largest_buy_wall"]["notional_usd"], 1_500_000.0)
        self.assertEqual(context["volume_profile"]["poc_price"], 100.0)
        self.assertEqual(payload["historical_lessons"], "2H HISTORICAL LESSONS")
        self.assertNotIn(None, context["derivatives"].values())
        predict.assert_not_called()
        log.assert_not_called()

    def test_gemini_request_uses_the_shared_client_factory(self):
        prediction = {
            "predicted_direction": "BULLISH",
            "confidence_score": 7,
            "expected_high_next_2h": 110.0,
            "expected_low_next_2h": 90.0,
            "projected_price_in_2h": 105.0,
            "predicted_scenario": "BTC may rise over the next two hours.",
        }
        client = Mock()
        client.models.generate_content.return_value = Mock(
            text=json.dumps(prediction)
        )

        with (
            patch.object(
                market_predictor.gemini_utils,
                "create_client",
                return_value=client,
            ) as factory,
            patch.object(Image, "open", return_value=object()),
        ):
            result = market_predictor.predict_next_2_hours(
                "forecast.png",
                {"current_price": 100.0},
                "BTC-USD",
                **self.forecast_context(),
            )

        factory.assert_called_once_with()
        self.assertEqual(result["predicted_direction"], "BULLISH")

    def test_two_hour_prompt_includes_master_playbook_and_two_hour_lessons(self):
        prediction = {
            "predicted_direction": "BULLISH",
            "confidence_score": 7,
            "expected_high_next_2h": 110.0,
            "expected_low_next_2h": 90.0,
            "projected_price_in_2h": 105.0,
            "predicted_scenario": "BTC may rise over the next two hours.",
        }
        client = Mock()
        client.models.generate_content.return_value = Mock(text=json.dumps(prediction))
        feeds = self.forecast_context()
        with (
            patch.object(market_predictor.gemini_utils, "create_client", return_value=client),
            patch.object(Image, "open", return_value=object()),
            patch(
                "src.pro_strategist.load_playbook",
                return_value="EVOLVED MASTER RULES",
            ),
            patch(
                "src.evaluator.retrieve_past_lessons",
                return_value="2H LOSS LESSONS",
            ) as lessons,
        ):
            market_predictor.predict_next_2_hours(
                "forecast.png",
                {
                    "current_price": 100.0,
                    "macro_trend": "BULLISH",
                    "rsi_15m": 55.0,
                    "atr_15m": 2.0,
                    "recent_swing_high": 103.0,
                    "recent_swing_low": 97.0,
                },
                "BTC-USD",
                **feeds,
            )

        self.assertEqual(lessons.call_args.kwargs["forecast_horizon_hours"], 2)
        lesson_context = json.loads(lessons.call_args.args[0])
        self.assertEqual(lesson_context["macro"]["dxy_daily_change_pct"], -0.15)
        self.assertEqual(lesson_context["volume_profile"]["poc_price"], 100.0)
        contents = client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("EVOLVED MASTER RULES", contents[0])
        self.assertIn("2H LOSS LESSONS", contents[1])
        self.assertIn("[ORDER FLOW & DERIVATIVES CONTEXT]", contents[3])
        self.assertIn('"oi_change_1h_pct": 1.7', contents[3])
        self.assertIn('"taker_buy_sell_ratio_15m": 1.1', contents[3])
        self.assertIn('"bid_ask_imbalance_ratio": 1.5', contents[3])
        self.assertIn('"dxy_daily_change_pct": -0.15', contents[3])
        self.assertIn('"largest_buy_wall"', contents[3])
        self.assertIn('"poc_price": 100.0', contents[3])

    def test_gemini_busy_response_retries_with_exponential_backoff(self):
        prediction = {
            "predicted_direction": "BULLISH",
            "confidence_score": 7,
            "expected_high_next_2h": 110.0,
            "expected_low_next_2h": 90.0,
            "projected_price_in_2h": 105.0,
            "predicted_scenario": "BTC may rise over the next two hours.",
        }
        client = Mock()
        client.models.generate_content.side_effect = [
            RuntimeError("504 DEADLINE_EXCEEDED"),
            Mock(text=json.dumps(prediction)),
        ]

        with (
            patch.object(market_predictor.gemini_utils, "create_client", return_value=client),
            patch.object(Image, "open", return_value=object()),
            patch.object(market_predictor.gemini_utils.time, "sleep") as sleep,
            patch("builtins.print") as print_call,
        ):
            result = market_predictor.predict_next_2_hours(
                "forecast.png",
                {"current_price": 100.0},
                "BTC-USD",
                **self.forecast_context(),
            )

        self.assertEqual(result["predicted_direction"], "BULLISH")
        self.assertEqual(client.models.generate_content.call_count, 2)
        sleep.assert_called_once_with(5)
        self.assertEqual(
            [call.args[0] for call in print_call.call_args_list],
            [
                "[API] Gemini request attempt 1/3 failed: "
                "type=RuntimeError, message=504 DEADLINE_EXCEEDED; "
                "retrying in 5 seconds."
            ],
        )

    def test_retryable_errors_stop_after_three_attempts(self):
        client = Mock()
        client.models.generate_content.side_effect = [
            RuntimeError("HTTP 503 unavailable"),
            RuntimeError("HTTP 429 too many requests"),
            RuntimeError("HTTP 504 deadline exceeded"),
        ]

        with (
            patch.object(market_predictor.gemini_utils, "create_client", return_value=client),
            patch.object(Image, "open", return_value=object()),
            patch.object(market_predictor.gemini_utils.time, "sleep") as sleep,
            self.assertRaisesRegex(
                RuntimeError,
                "Gemini API request failed: type=RuntimeError, .*"
                "message=HTTP 504 deadline exceeded",
            ),
        ):
            market_predictor.predict_next_2_hours(
                "forecast.png",
                {"current_price": 100.0},
                "BTC-USD",
                **self.forecast_context(),
            )

        self.assertEqual(client.models.generate_content.call_count, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [5, 10],
        )

    def test_invalid_json_and_empty_gemini_response_are_rejected(self):
        for response, error in (
            (Mock(text="{invalid"), "not a valid JSON forecast"),
            (Mock(text=""), "response was empty"),
        ):
            with self.subTest(error=error):
                client = Mock()
                client.models.generate_content.return_value = response
                with (
                    patch.object(
                        market_predictor.gemini_utils,
                        "create_client",
                        return_value=client,
                    ),
                    patch.object(Image, "open", return_value=object()),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    market_predictor.predict_next_2_hours(
                        "forecast.png",
                        {"current_price": 100.0},
                        "BTC-USD",
                        **self.forecast_context(),
                    )

    def test_http_statuses_and_connection_timeouts_are_retryable(self):
        for status_code in (429, 502, 503, 504):
            error = RuntimeError("transient API error")
            error.code = status_code
            with self.subTest(status_code=status_code):
                self.assertTrue(market_predictor.gemini_utils._is_retryable(error))

        self.assertTrue(
            market_predictor.gemini_utils._is_retryable(
                TimeoutError("connection timed out")
            )
        )

    def test_permanent_gemini_error_is_not_retried_and_is_diagnosed(self):
        client = Mock()
        client.models.generate_content.side_effect = RuntimeError(
            "invalid API key: sensitive-value"
        )

        with (
            patch.object(market_predictor.gemini_utils, "create_client", return_value=client),
            patch.object(Image, "open", return_value=object()),
            patch.object(market_predictor.gemini_utils.time, "sleep") as sleep,
            patch("builtins.print") as print_call,
            self.assertRaisesRegex(
                RuntimeError,
                "Gemini API request failed: type=RuntimeError, .*"
                "message=invalid API key: sensitive-value",
            ),
        ):
            market_predictor.predict_next_2_hours(
                "forecast.png",
                {"current_price": 100.0},
                "BTC-USD",
                **self.forecast_context(),
            )

        client.models.generate_content.assert_called_once()
        sleep.assert_not_called()
        print_call.assert_called_once_with(
            "[API] Gemini request failed on attempt 1/3: "
            "type=RuntimeError, message=invalid API key: sensitive-value"
        )

    def test_market_data_download_has_an_explicit_timeout(self):
        with (
            patch.object(
                market_predictor.yf,
                "download",
                return_value=market_predictor.pd.DataFrame(),
            ) as download,
            self.assertRaisesRegex(RuntimeError, "No 15m candle data"),
        ):
            market_predictor.download_clean_df("BTC-USD", "15m", "3d")

        self.assertEqual(
            download.call_args.kwargs["timeout"],
            market_predictor.MARKET_DATA_TIMEOUT_SECONDS,
        )

    def test_gemini_connection_timeout_is_retried_then_reported_safely(self):
        client = Mock()
        client.models.generate_content.side_effect = [
            TimeoutError("read timed out"),
            TimeoutError("connection timeout"),
            TimeoutError("read timed out"),
        ]

        with (
            patch.object(market_predictor.gemini_utils, "create_client", return_value=client),
            patch.object(Image, "open", return_value=object()),
            patch.object(market_predictor.gemini_utils.time, "sleep") as sleep,
            self.assertRaisesRegex(
                RuntimeError,
                "Gemini API request failed: type=TimeoutError, .*"
                "message=read timed out",
            ),
        ):
            market_predictor.predict_next_2_hours(
                "forecast.png",
                {"current_price": 100.0},
                "BTC-USD",
                **self.forecast_context(),
            )
        self.assertEqual(client.models.generate_content.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [5, 10])


if __name__ == "__main__":
    unittest.main()
