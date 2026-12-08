import json
import datetime
import email.utils
import math
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import mplfinance as mpf
from PIL import Image
from google.genai import types
from . import chart_engine, data_engine, gemini_utils
from .paths import ASSETS_DIR
from .prediction_logs import (
    BTC_FORECAST_FIELDS,
    BTC_FORECAST_FILE,
    append_record,
    append_forecast_result,
    forecast_expiration_timestamp,
    initialize_btc_forecast_log,
    to_utc_iso,
    utc_now,
)

LOG_FILE = BTC_FORECAST_FILE
FORECAST_HORIZON_HOURS = 2
MARKET_DATA_TIMEOUT_SECONDS = 15
BINANCE_SPOT_URL = "https://api.binance.com/api/v3/ticker/price"
BINANCE_PRICE_MAX_AGE_SECONDS = 5
MAX_EXPECTED_RANGE_WIDTH = 450.0
MAX_DIRECTIONAL_ANCHOR_BUFFER = 50.0
ALLOWED_DIRECTIONS = {"BULLISH", "BEARISH"}
REQUIRED_PREDICTION_FIELDS = {
    "predicted_direction",
    "confidence_score",
    "expected_high_next_2h",
    "expected_low_next_2h",
    "projected_price_in_2h",
    "predicted_scenario",
}


def fetch_binance_spot_price() -> tuple[float, datetime.datetime]:
    """Fetch BTC spot price and verify the Binance response is fresh."""
    try:
        response = requests.get(
            BINANCE_SPOT_URL,
            params={"symbol": "BTCUSDT"},
            timeout=MARKET_DATA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Binance spot-price request failed: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("Binance returned invalid spot-price JSON.") from exc

    if not isinstance(payload, dict):
        raise RuntimeError("Binance spot-price response has an invalid shape.")
    try:
        price = float(payload["price"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Binance spot-price response is missing a valid price.") from exc
    if not math.isfinite(price) or price <= 0:
        raise RuntimeError("Binance returned a non-positive or non-finite spot price.")

    response_date = response.headers.get("Date")
    if not response_date:
        raise RuntimeError(
            "Binance spot-price response has no Date header; freshness cannot be verified."
        )
    try:
        quoted_at = email.utils.parsedate_to_datetime(response_date)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Binance spot-price response has an invalid Date header.") from exc
    if quoted_at.tzinfo is None:
        quoted_at = quoted_at.replace(tzinfo=datetime.timezone.utc)
    quoted_at = quoted_at.astimezone(datetime.timezone.utc)

    age_seconds = (
        datetime.datetime.now(datetime.timezone.utc) - quoted_at
    ).total_seconds()
    if age_seconds < -1 or age_seconds > BINANCE_PRICE_MAX_AGE_SECONDS:
        raise RuntimeError(
            "Binance spot-price response is stale or future-dated "
            f"(server Date age {age_seconds:.1f}s)."
        )
    return price, quoted_at


def clamp_prediction_range(
    direction: str,
    current_price: float,
    range_low: float,
    range_high: float,
    max_width: float = MAX_EXPECTED_RANGE_WIDTH,
) -> tuple[float, float]:
    """Limit the 2H range width and anchor it to the forecast direction."""
    values = (current_price, range_low, range_high, max_width)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in values
    ):
        raise ValueError("Forecast range values must be finite numbers.")
    if current_price <= 0 or range_low <= 0 or range_high <= 0 or max_width <= 0:
        raise ValueError("Forecast range values and maximum width must be positive.")
    if range_low > range_high:
        raise ValueError("Forecast range low price exceeds its high price.")

    direction = (direction or "").strip().upper()
    if direction == "BEARISH":
        range_high = max(
            current_price,
            min(range_high, current_price + MAX_DIRECTIONAL_ANCHOR_BUFFER),
        )
        range_low = min(range_low, current_price)
        range_low = max(range_low, range_high - max_width, 0.01)
    elif direction == "BULLISH":
        range_low = max(
            min(range_low, current_price),
            current_price - MAX_DIRECTIONAL_ANCHOR_BUFFER,
        )
        range_high = max(range_high, current_price)
        range_high = min(range_high, range_low + max_width)
    else:
        width = min(range_high - range_low, max_width)
        range_low = current_price - width / 2
        range_high = current_price + width / 2
        if range_low <= 0:
            range_low = 0.01
            range_high = min(current_price * 2 - 0.01, range_low + max_width)

    return round(range_low, 2), round(range_high, 2)


def validate_prediction(prediction: object, metrics: dict | None = None) -> dict:
    if not isinstance(prediction, dict):
        raise ValueError("Gemini forecast must be a JSON object.")
    missing = REQUIRED_PREDICTION_FIELDS.difference(prediction)
    if missing:
        raise ValueError(
            "Gemini forecast is missing required fields: "
            + ", ".join(sorted(missing))
        )

    direction = prediction["predicted_direction"]
    if not isinstance(direction, str) or direction.strip().upper() not in ALLOWED_DIRECTIONS:
        raise ValueError("Gemini forecast has an unsupported predicted_direction.")
    confidence = prediction["confidence_score"]
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 1 <= confidence <= 10
    ):
        raise ValueError("Gemini confidence_score must be a finite number from 1 to 10.")

    prices = {}
    for field in (
        "expected_high_next_2h",
        "expected_low_next_2h",
        "projected_price_in_2h",
    ):
        value = prediction[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Gemini forecast field {field} must be a positive number.")
        prices[field] = float(value)
    if prices["expected_low_next_2h"] > prices["expected_high_next_2h"]:
        raise ValueError("Gemini forecast low price exceeds its high price.")
    if not isinstance(prediction["predicted_scenario"], str) or not prediction[
        "predicted_scenario"
    ].strip():
        raise ValueError("Gemini predicted_scenario must be a non-empty string.")
    validated = dict(prediction)
    validated["predicted_direction"] = direction.strip().upper()
    if metrics is not None:
        current_price = metrics.get("current_price")
        if (
            isinstance(current_price, bool)
            or not isinstance(current_price, (int, float))
            or not math.isfinite(current_price)
            or current_price <= 0
        ):
            raise ValueError("Current BTC price must be finite and positive.")

        clamp_direction = (
            "SIDEWAYS"
            if str(validated.get("action", "")).strip().upper() == "WAIT"
            else validated["predicted_direction"]
        )
        (
            validated["expected_low_next_2h"],
            validated["expected_high_next_2h"],
        ) = clamp_prediction_range(
            clamp_direction,
            float(current_price),
            prices["expected_low_next_2h"],
            prices["expected_high_next_2h"],
        )
    return validated

# ==========================================
# 1. CHART GENERATOR (The Eyes)
# ==========================================
def download_clean_df(ticker: str, interval: str, period: str) -> pd.DataFrame:
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        timeout=MARKET_DATA_TIMEOUT_SECONDS,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise RuntimeError(f"No {interval} candle data returned for {ticker}.")

    timestamps = pd.to_datetime(df.index, utc=True, errors="coerce")
    confirmed = timestamps.notna() & (
        timestamps + pd.Timedelta(interval) <= pd.Timestamp.now(tz="UTC")
    )
    df = df.loc[confirmed].copy()
    df.index = timestamps[confirmed]
    df = df.loc[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    ohlcv = df[["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=float)
    valid_rows = (
        np.isfinite(ohlcv).all(axis=1)
        & (ohlcv[:, :4] > 0).all(axis=1)
        & (ohlcv[:, 1] >= ohlcv[:, 2])
        & (ohlcv[:, 4] >= 0)
    )
    df = df.loc[valid_rows]
    if df.empty:
        raise RuntimeError(f"No complete {interval} candles returned for {ticker}.")
    return df

def generate_dual_chart(
    ticker: str = "BTC-USD",
    output_path: str | Path = ASSETS_DIR / "prediction_chart.png",
):
    # Macro Trend (1-Hour candles) and Micro Structure (15-Minute candles)
    df_macro = download_clean_df(ticker, interval="1h", period="10d")
    df_micro = download_clean_df(ticker, interval="15m", period="3d")

    slice_macro = df_macro.tail(50).copy()
    slice_micro = df_micro.tail(60).copy()
    if len(slice_macro) < 50 or len(slice_micro) < 50:
        raise RuntimeError(
            "At least 50 complete hourly and 15-minute candles are required "
            "to generate the forecast charts."
        )

    custom_style = mpf.make_mpf_style(
        base_mpf_style='nightclouds',
        rc={'font.size': 7}
    )

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="forecast-", dir=ASSETS_DIR) as temp_dir:
        macro_path = Path(temp_dir) / "macro.png"
        micro_path = Path(temp_dir) / "micro.png"
        mpf.plot(
            slice_macro, type="candle", volume=True, mav=(20, 50),
            style=custom_style, title=f"{ticker} - Macro Trend (1H)",
            savefig=str(macro_path),
        )
        mpf.plot(
            slice_micro, type="candle", volume=True, mav=(20, 50),
            style=custom_style, title=f"{ticker} - Short-Term Structure (15m)",
            savefig=str(micro_path),
        )

        with Image.open(macro_path) as img_top, Image.open(micro_path) as img_bottom:
            width = max(img_top.width, img_bottom.width)
            height = img_top.height + img_bottom.height
            combined = Image.new("RGB", (width, height))
            combined.paste(img_top, (0, 0))
            combined.paste(img_bottom, (0, img_top.height))
            combined.save(output_file)

    return slice_macro, slice_micro, str(output_file)

# ==========================================
# 2. MATHEMATICAL INDICATORS (The Calculator)
# ==========================================
def calculate_metrics(df_micro: pd.DataFrame, df_macro: pd.DataFrame) -> dict:
    required = {"Close", "High", "Low"}
    if not required.issubset(df_micro.columns) or "Close" not in df_macro.columns:
        raise ValueError("Forecast candle data is missing required OHLC columns.")
    if len(df_micro) < 24 or df_macro.empty:
        raise ValueError("Insufficient confirmed candle data to calculate metrics.")

    close = df_micro['Close']
    high = df_micro['High']
    low = df_micro['Low']

    # 14-period RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))

    # 14-period ATR (Volatility)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    # Macro 50 EMA Trend
    ema50_macro = df_macro['Close'].ewm(span=50, adjust=False).mean()
    current_price = float(close.iloc[-1])
    if not math.isfinite(current_price) or current_price <= 0:
        raise ValueError("Latest confirmed BTC price must be finite and positive.")
    macro_bias = "BULLISH" if current_price > float(ema50_macro.iloc[-1]) else "BEARISH"

    return {
        "current_price": round(current_price, 2),
        "macro_trend": macro_bias,
        "rsi_15m": round(float(rsi.iloc[-1]), 2),
        "atr_15m": round(float(atr.iloc[-1]), 2),
        "recent_swing_high": round(float(high.tail(24).max()), 2),
        "recent_swing_low": round(float(low.tail(24).min()), 2),
        "source_candle_timestamp": (
            pd.Timestamp(df_micro.index[-1]) + pd.Timedelta(minutes=15)
        ).isoformat(),
    }

# ==========================================
# 3. AI MARKET FORECASTER (The Brain)
# ==========================================
def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _without_none_values(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: _without_none_values(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, list):
        return [_without_none_values(item) for item in value if item is not None]
    return value


def _validate_2h_market_feeds(
    macro_context: dict,
    derivatives_data: dict,
    order_book: dict,
    volume_profile: dict,
) -> None:
    required_numbers = (
        (macro_context, "dxy_latest_close", "DXY latest close"),
        (macro_context, "dxy_daily_change_pct", "DXY daily change"),
        (derivatives_data, "open_interest", "current open interest"),
        (derivatives_data, "current_funding_rate", "current funding rate"),
        (derivatives_data, "open_interest_change_pct", "open-interest change"),
        (derivatives_data, "taker_buy_volume_btc", "taker buy volume"),
        (derivatives_data, "taker_sell_volume_btc", "taker sell volume"),
        (derivatives_data, "net_taker_volume_btc", "net taker volume"),
        (volume_profile, "poc_price", "volume-profile point of control"),
        (volume_profile, "value_area_high", "volume-profile value-area high"),
        (volume_profile, "value_area_low", "volume-profile value-area low"),
    )
    missing = [
        label
        for context, key, label in required_numbers
        if not _is_finite_number(context.get(key))
    ]

    if derivatives_data.get("open_interest_trend") not in {
        "rising",
        "falling",
        "stagnant",
    }:
        missing.append("historical open-interest trend")
    if derivatives_data.get("taker_pressure_status") in {
        None,
        "Unavailable",
        "UNAVAILABLE",
    }:
        missing.append("taker pressure status")

    for wall_name in ("largest_buy_wall", "largest_sell_wall"):
        wall = order_book.get(wall_name)
        if not isinstance(wall, dict) or not all(
            _is_finite_number(wall.get(key))
            for key in ("price_usd", "notional_usd")
        ):
            missing.append(wall_name.replace("_", " "))

    if missing:
        raise ValueError(
            "2-hour forecast market context is incomplete; missing real values for: "
            + ", ".join(missing)
        )


def build_2h_prompt_payload(
    metrics: dict,
    derivatives_data: dict,
    ticker: str,
    playbook: str,
    *,
    macro_context: dict,
    order_book: dict,
    volume_profile: dict,
) -> dict:
    _validate_2h_market_feeds(
        macro_context,
        derivatives_data,
        order_book,
        volume_profile,
    )

    model_derivatives = _without_none_values(derivatives_data)
    dxy_change = macro_context["dxy_daily_change_pct"]
    prompt_payload = {
        "current_price": metrics["current_price"],
        "technical_indicators": {
            "ema_trend": metrics.get("macro_trend"),
            "rsi_15m": metrics.get("rsi_15m"),
            "atr_15m": metrics.get("atr_15m"),
            "recent_swing_high": metrics.get("recent_swing_high"),
            "recent_swing_low": metrics.get("recent_swing_low"),
            "dxy_macro_trend": f"{dxy_change:+.2f}%",
        },
        "institutional_order_flow": {
            "derivatives": model_derivatives,
            "order_book_walls": order_book,
        },
    }
    supporting_context = {
        "price_action": metrics,
        "macro": macro_context,
        "derivatives": model_derivatives,
        "order_book": order_book,
        "volume_profile": volume_profile,
    }

    from .evaluator import retrieve_past_lessons

    regime_context = json.dumps(
        supporting_context,
        sort_keys=True,
        allow_nan=False,
    )
    past_lessons = retrieve_past_lessons(
        regime_context,
        forecast_horizon_hours=2,
    )
    if not isinstance(past_lessons, str) or not past_lessons.strip():
        raise ValueError("Matching 2-hour historical lessons could not be loaded.")

    order_flow_context = (
        "[ORDER FLOW & DERIVATIVES CONTEXT]\n"
        + json.dumps(
            prompt_payload["institutional_order_flow"],
            indent=2,
            allow_nan=False,
        )
    )
    supporting_data = (
        "[SUPPORTING MARKET DETAILS]\n"
        + json.dumps(supporting_context, indent=2, allow_nan=False)
    )
    return {
        "master_playbook": playbook,
        "market_payload": prompt_payload,
        "supporting_context": supporting_context,
        "historical_lessons": past_lessons,
        "order_flow_context": order_flow_context,
        "user_prompt": f"""
    Asset: {ticker}
    Exact Market Payload:
    {json.dumps(prompt_payload, indent=2, allow_nan=False)}
    {order_flow_context}
    {supporting_data}
    Examine the dual chart image and all supplied market data. Assess DXY, funding,
    open interest, order-book walls, taker buying/selling pressure, and volume profile
    alongside price action. Follow the master playbook and matching 2-hour lessons.
    Forecast whether the BTC close at the exact expiration timestamp will be above or
    below the prediction-time price.
    """,
    }


def predict_next_2_hours(
    image_path: str,
    metrics: dict,
    ticker: str,
    derivatives_data: dict,
    macro_context: dict,
    order_book: dict,
    volume_profile: dict,
    prompt_payload: dict | None = None,
) -> dict:
    client = gemini_utils.create_client()
    chart_image = Image.open(image_path)

    from .pro_strategist import load_playbook

    if prompt_payload is None:
        prompt_payload = build_2h_prompt_payload(
            metrics,
            derivatives_data,
            ticker,
            load_playbook(),
            macro_context=macro_context,
            order_book=order_book,
            volume_profile=volume_profile,
        )
    system_prompt = """
    You are an expert market analyst specializing in short-term price action forecasting.
    Do NOT recommend buying or selling. Make a binary directional forecast for BTC at
    the exact 2-hour expiration: BULLISH means the expiration close will be above the
    price at prediction; BEARISH means it will be below. Do not use intraperiod highs,
    lows, or target touches to determine the outcome.

    Analyze:
    1. Top Chart (1H Macro Trend) vs Bottom Chart (15m Micro Structure).
    2. Key support and resistance zones (recent swing highs and lows).
    3. Momentum and volatility using the provided RSI and ATR numbers.
    4. DXY, funding, open interest, order-book walls, taker pressure, and volume profile.
       Treat walls as a timestamped snapshot and taker pressure as a short-term flow
       proxy; do not infer missing values or treat either as guaranteed price support.

    Expected 2H range constraints:
    - The total range width (high minus low) MUST NOT exceed $450.
    - For BEARISH forecasts, anchor the range high at or above current_price,
      but no more than $50 above it. Extend the rest of the range downward
      toward projected_price_in_2h; the range must not straddle current_price.
    - For BULLISH forecasts, anchor the range low at or below current_price,
      but no more than $50 below it. Extend the rest of the range upward
      toward projected_price_in_2h; the range must not straddle current_price.
    Use the 2-hour-specific rules from the master playbook, in addition to its global
    rules. Ignore all 4-hour-specific rules. Historical 2-hour lessons are binding:
    do not repeat a failed setup pattern without addressing the recorded failure.
    These are hard constraints; do not return a wider or oppositely anchored range.

    Respond ONLY in valid JSON matching this exact structure:
    {
        "predicted_direction": "BULLISH" | "BEARISH",
        "confidence_score": 1-10,
        "expected_high_next_2h": float,
        "expected_low_next_2h": float,
        "projected_price_in_2h": float,
        "predicted_scenario": "Clear 2-3 sentence explanation of how price will move over the next 2 hours."
    }
    """

    user_prompt = prompt_payload["user_prompt"]

    response = gemini_utils.generate_content_with_retry(
        client,
        model=gemini_utils.GEMINI_MODEL,
        contents=[
            f"2-hour master playbook:\n{prompt_payload['master_playbook']}",
            f"Relevant 2-hour historical lessons:\n{prompt_payload['historical_lessons']}",
            chart_image,
            user_prompt,
        ],
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
        ),
    )
    text = gemini_utils.response_text(response, "2-hour forecast")

    try:
        return validate_prediction(json.loads(text), metrics)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Gemini response was not a valid JSON forecast.") from exc

# ==========================================
# 4. LOGGING & EXECUTION
# ==========================================
def log_prediction(
    ticker: str,
    metrics: dict,
    prediction: dict,
    log_file: Path = LOG_FILE,
    issued_at: datetime.datetime | None = None,
) -> dict:
    prediction = validate_prediction(prediction, metrics)
    issue_time = issued_at or utc_now()
    if issue_time.tzinfo is None:
        raise ValueError("Forecast issue timestamp must include a timezone.")
    issue_timestamp = to_utc_iso(issue_time)
    source_timestamp = pd.Timestamp(metrics["source_candle_timestamp"])
    if source_timestamp.tzinfo is None:
        raise ValueError("Source candle timestamp must include a timezone.")
    source_timestamp = source_timestamp.tz_convert("UTC")
    if source_timestamp > pd.Timestamp(issue_time):
        raise ValueError("Source candle timestamp is later than the forecast issue time.")
    starting_price = metrics.get("btc_price_at_prediction", metrics["current_price"])
    if (
        isinstance(starting_price, bool)
        or not isinstance(starting_price, (int, float))
        or not math.isfinite(starting_price)
        or starting_price <= 0
    ):
        raise ValueError("Starting BTC price must be finite and positive.")
    if not isinstance(ticker, str) or ticker.strip().upper() != "BTC-USD":
        raise ValueError("The 2-hour forecast log accepts only the BTC-USD ticker.")

    target_time = forecast_expiration_timestamp(
        issue_time, FORECAST_HORIZON_HOURS
    )
    record = {
        "forecast_id": str(uuid.uuid4()),
        "forecast_issue_timestamp": issue_timestamp,
        "ticker": ticker.strip().upper(),
        "starting_btc_price": starting_price,
        "source_candle_timestamp": source_timestamp.isoformat(),
        "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
        "intended_evaluation_timestamp": to_utc_iso(target_time),
        "predicted_direction": prediction.get("predicted_direction"),
        "expected_high": prediction.get("expected_high_next_2h"),
        "expected_low": prediction.get("expected_low_next_2h"),
        "projected_price": prediction.get("projected_price_in_2h"),
        "confidence_score": prediction.get("confidence_score"),
        "scenario": prediction.get("predicted_scenario"),
        "evaluation_status": "PENDING",
        "actual_btc_close": "",
        "actual_close_timestamp": "",
        "actual_high": "",
        "actual_low": "",
        "direction_correct": "",
        "final_close_in_predicted_range": "",
        "full_period_range_inside_predicted_range": "",
        "projected_price_absolute_error": "",
        "projected_price_percentage_error": "",
        "evaluated_at_utc": "",
        "evaluation_note": "",
        "legacy_source_file": "",
        "legacy_source_row": "",
    }

    initialize_btc_forecast_log(log_file)
    append_record(log_file, BTC_FORECAST_FIELDS, record)
    append_forecast_result(record, FORECAST_HORIZON_HOURS)
    return record


def run_predictor(ticker: str = "BTC-USD", dry_run: bool = False) -> dict:
    action = "Preparing 2H prompt data" if dry_run else "Generating charts"
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 1. {action} for {ticker}...")
    if dry_run:
        df_macro = download_clean_df(ticker, interval="1h", period="10d").tail(50)
        df_micro = download_clean_df(ticker, interval="15m", period="3d").tail(60)
        chart_path = None
    else:
        df_macro, df_micro, chart_path = generate_dual_chart(ticker)

    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 2. Calculating market metrics...")
    metrics = calculate_metrics(df_micro, df_macro)
    live_price, execution_timestamp = fetch_binance_spot_price()
    metrics["current_price"] = live_price
    metrics["btc_price_at_prediction"] = live_price
    metrics["execution_timestamp"] = execution_timestamp.isoformat()

    macro_context = data_engine.fetch_macro_context()
    derivatives_data = data_engine.fetch_2h_order_flow_context(df_micro, live_price)
    order_book = data_engine.fetch_order_book_walls()
    volume_profile = chart_engine.calculate_volume_profile(df_micro)
    metrics.update(
        {
            "bull_trap_sweep": derivatives_data["bull_trap_sweep"],
            "bear_trap_sweep": derivatives_data["bear_trap_sweep"],
        }
    )

    from .pro_strategist import load_playbook

    prompt_payload = build_2h_prompt_payload(
        metrics,
        derivatives_data,
        ticker,
        load_playbook(),
        macro_context=macro_context,
        order_book=order_book,
        volume_profile=volume_profile,
    )
    if dry_run:
        print("[PROMPT] 2H dry-run payload:")
        print(
            json.dumps(
                {
                    "market_payload": prompt_payload["market_payload"],
                    "supporting_context": prompt_payload["supporting_context"],
                    "historical_lessons": prompt_payload["historical_lessons"],
                    "master_playbook": prompt_payload["master_playbook"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        return {
            "dry_run": True,
            "metrics": metrics,
            "prompt_payload": prompt_payload,
        }

    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] 3. Asking Gemini for 2-hour prediction...")
    prediction = predict_next_2_hours(
        chart_path,
        metrics,
        ticker,
        derivatives_data,
        macro_context,
        order_book,
        volume_profile,
        prompt_payload=prompt_payload,
    )
    prediction = validate_prediction(prediction, metrics)

    print("\n================ 2-HOUR MARKET FORECAST ================")
    print(f"Asset:               {ticker}")
    print(f"Current Price:       ${metrics['current_price']}")
    print(f"Predicted Direction: {prediction['predicted_direction']} (Confidence: {prediction['confidence_score']}/10)")
    print(f"Expected 2H Range:   ${prediction['expected_low_next_2h']} to${prediction['expected_high_next_2h']}")
    print(f"Target Price (2H):   ${prediction['projected_price_in_2h']}")
    print(f"Scenario:            {prediction['predicted_scenario']}")
    print("========================================================\n")

    record = log_prediction(
        ticker,
        metrics,
        prediction,
        issued_at=execution_timestamp,
    )
    print(f"Saved forecast to {LOG_FILE}")
    return record

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1:] != ["--dry-run"]:
        raise SystemExit("Usage: python -m src.market_predictor [--dry-run]")
    run_predictor("BTC-USD", dry_run=sys.argv[1:] == ["--dry-run"])
