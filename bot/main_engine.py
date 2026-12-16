# ============================================================
# bot/main_engine.py
# MASTER ORCHESTRATOR — GITHUB ACTIONS COMPATIBLE
# ✅ FIXED: v3 API for all candle endpoints (matches original)
# ✅ FIXED: 5-min candles fetched directly — no aggregation
# ✅ FIXED: 18-day history fetch → 250+ bars from day one
# ✅ FIXED: Merge history + intraday, only completed bars
# ✅ FIXED: Outlier check abs(move_pct) > 0.05 → SKIP
# ✅ FIXED: sample_count=3, verbose=False (matches original)
# ✅ Signal check every 60 seconds
# ============================================================
import os
import sys
import math
import time
import json
import argparse
import requests
import numpy as np
import pandas as pd
from datetime import datetime, date, timedelta
from urllib.parse import quote
import pytz

from huggingface_hub import snapshot_download

from bot.config import (
    IST,
    TOTAL_CAPITAL,
    KRONOS_MODEL_ID,
    KRONOS_TOKENIZER_ID,
    KRONOS_COMMIT_HASH,
    KRONOS_MIN_CONTEXT,
    KRONOS_CONTEXT_BARS,
    KRONOS_FORECAST_BARS,
    KRONOS_SAMPLES,
    KRONOS_TEMPERATURE,
    KRONOS_TOP_P,
    KRONOS_SIGNAL_THRESHOLD,
    KRONOS_FORECAST_MAX_AGE,
    UPSTOX_BASE_URL,
    UPSTOX_V3_URL,
    UPSTOX_ACCESS_TOKEN,
    NIFTY_SPOT_KEY,
    INDEX_LOT_SIZE,
    NIFTY_STRIKE_STEP,
    SIGNAL_INTERVAL_SECONDS,
    TRADE_START_TIME,
    TRADE_END_TIME,
    SQUARE_OFF_TIME,
    MARKET_OPEN,
    PAPER_MODE,
    validate_config
)
from bot.paper_trader    import PaperTrader
from bot.live_trader     import LiveTrader
from bot.telegram_alerts import (
    alert_bot_started,
    get_ist_time,
    format_ist
)

# ============================================================
# KRONOS-MINI ENGINE
# ============================================================
class KronosEngine:
    """
    Kronos-mini wrapper using shiyu-coder/Kronos native classes.

    Loading sequence:
      1. sys.path.insert → cloned kronos_src/
      2. from model import Kronos, KronosTokenizer, KronosPredictor
      3. snapshot_download model weights from HuggingFace
      4. KronosTokenizer.from_pretrained(KRONOS_TOKENIZER_ID)
      5. Kronos.from_pretrained(local_model_dir)
      6. KronosPredictor(model, tokenizer, device="cpu",
                         max_context=KRONOS_CONTEXT_BARS)

    Forecast:
      - Builds pandas DataFrame from OHLCV candles
      - Calls predictor.predict(df, x_timestamp, y_timestamp, ...)
      - sample_count=3, verbose=False (matches original exactly)
      - Outlier check: abs(move_pct) > 0.05 → SKIP (matches original)
      - Signal threshold: ±0.20%
      - Returns STRONG_BULLISH / STRONG_BEARISH / NEUTRAL / SKIP

    If model fails at ANY point → SKIP (never fake a signal)
    """

    def __init__(self):
        print("[KRONOS] Loading Kronos-mini (4.1M params)...")
        print(f"[KRONOS] Model  : {KRONOS_MODEL_ID}")
        print(f"[KRONOS] Tokenizer: {KRONOS_TOKENIZER_ID}")
        print(f"[KRONOS] Commit : {KRONOS_COMMIT_HASH[:12]}...")
        self.predictor = None
        self.available = False

        try:
            # ── Step 1: Add cloned Kronos source to sys.path ──
            kronos_src = os.environ.get("KRONOS_SRC", "")
            if not kronos_src or not os.path.isdir(kronos_src):
                print(
                    f"[KRONOS] ❌ KRONOS_SRC not set or missing: "
                    f"'{kronos_src}'"
                )
                print(
                    "[KRONOS] ❌ Workflow must clone "
                    "shiyu-coder/Kronos into kronos_src/"
                )
                return
            sys.path.insert(0, kronos_src)
            print(f"[KRONOS] ✅ Added to sys.path: {kronos_src}")

            # ── Step 2: Import Kronos native classes ──────────
            from model import Kronos, KronosTokenizer, KronosPredictor
            print(
                "[KRONOS] ✅ Imported Kronos, "
                "KronosTokenizer, KronosPredictor"
            )

            # ── Step 3: Download model weights ────────────────
            print("[KRONOS] Downloading / loading from cache...")
            local_model_dir = snapshot_download(
                repo_id  = KRONOS_MODEL_ID,
                revision = KRONOS_COMMIT_HASH
            )
            print(f"[KRONOS] ✅ Weights at: {local_model_dir}")

            # ── Step 4: Peek config.json for debug ────────────
            cfg_path = os.path.join(local_model_dir, "config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path) as f:
                    cfg_dict = json.load(f)
                print(
                    f"[KRONOS] Config keys: "
                    f"{list(cfg_dict.keys())[:8]}..."
                )

            # ── Step 5: Load tokenizer ────────────────────────
            print("[KRONOS] Loading KronosTokenizer...")
            tokenizer = KronosTokenizer.from_pretrained(
                KRONOS_TOKENIZER_ID
            )
            print("[KRONOS] ✅ KronosTokenizer loaded")

            # ── Step 6: Load model ────────────────────────────
            print("[KRONOS] Loading Kronos model...")
            model = Kronos.from_pretrained(local_model_dir)
            print("[KRONOS] ✅ Kronos model loaded")

            # ── Step 7: Create predictor ──────────────────────
            self.predictor = KronosPredictor(
                model,
                tokenizer,
                device      = "cpu",
                max_context = KRONOS_CONTEXT_BARS
            )
            self.available = True
            print("[KRONOS] ✅ KronosPredictor ready (CPU)")
            print("[KRONOS] ✅ Kronos-mini loaded successfully")

        except Exception as e:
            print(f"[KRONOS] ❌ Failed to load: {e}")
            import traceback
            traceback.print_exc()
            self.available = False

    def forecast(self, candles: list) -> dict:
        """
        Run Kronos-mini on completed 5-min NIFTY candles.

        Args:
            candles: list of [timestamp, open, high, low, close, volume]
                     oldest first — only completed bars.

        Uses last KRONOS_CONTEXT_BARS (256) candles.
        Needs minimum KRONOS_MIN_CONTEXT (120) candles.
        Forecasts KRONOS_FORECAST_BARS (3) bars = 15 min ahead.
        sample_count=3, verbose=False — matches original exactly.
        Outlier: abs(move_pct) > 0.05 → SKIP (matches original).

        Returns:
        {
          "signal"    : "STRONG_BULLISH"|"STRONG_BEARISH"|
                        "NEUTRAL"|"SKIP",
          "move_pct"  : float,
          "predicted" : float,
          "last_price": float
        }
        """
        if not self.available or self.predictor is None:
            print("[KRONOS] ❌ Predictor not available — SKIP")
            return self._skip(0.0)

        if len(candles) < KRONOS_MIN_CONTEXT:
            print(
                f"[KRONOS] ❌ Only {len(candles)} candles — "
                f"need {KRONOS_MIN_CONTEXT} minimum. SKIP."
            )
            return self._skip(0.0)

        context    = candles[-KRONOS_CONTEXT_BARS:]
        last_close = context[-1][4]

        try:
            timestamps = []
            opens      = []
            highs      = []
            lows       = []
            closes     = []
            volumes    = []

            for c in context:
                timestamps.append(pd.Timestamp(c[0]))
                opens.append(float(c[1]))
                highs.append(float(c[2]))
                lows.append(float(c[3]))
                closes.append(float(c[4]))
                volumes.append(float(c[5]) if len(c) > 5 else 0.0)

            x_df = pd.DataFrame({
                "open"  : opens,
                "high"  : highs,
                "low"   : lows,
                "close" : closes,
                "volume": volumes,
            })
            x_timestamp = pd.Series(timestamps)

            last_ts      = timestamps[-1]
            y_timestamps = [
                last_ts + pd.Timedelta(minutes=5 * i)
                for i in range(1, KRONOS_FORECAST_BARS + 1)
            ]
            y_timestamp = pd.Series(y_timestamps)

            print(
                f"[KRONOS] Running forecast | "
                f"Context: {len(context)} bars | "
                f"Last close: ₹{last_close:,.2f} | "
                f"Horizon: {KRONOS_FORECAST_BARS} bars"
            )

            pred_df = self.predictor.predict(
                df           = x_df,
                x_timestamp  = x_timestamp,
                y_timestamp  = y_timestamp,
                pred_len     = KRONOS_FORECAST_BARS,
                T            = KRONOS_TEMPERATURE,
                top_p        = KRONOS_TOP_P,
                sample_count = KRONOS_SAMPLES,
                verbose      = False,
            )
            print(f"[KRONOS] Prediction output:\n{pred_df}")

            predicted_close = float(pred_df["close"].iloc[-1])

            # ── Outlier check (matches original exactly) ──────
            move_pct = (predicted_close - last_close) / last_close
            if not math.isfinite(move_pct) or abs(move_pct) > 0.05:
                print(
                    f"[KRONOS] ⚠️ Outlier detected: "
                    f"move_pct={move_pct:+.4%} — SKIP"
                )
                return self._skip(last_close)

            # ── Signal mapping ────────────────────────────────
            if move_pct >= KRONOS_SIGNAL_THRESHOLD:
                signal = "STRONG_BULLISH"
            elif move_pct <= -KRONOS_SIGNAL_THRESHOLD:
                signal = "STRONG_BEARISH"
            else:
                signal = "NEUTRAL"

            print(
                f"[KRONOS] Forecast: {move_pct:+.4%} | "
                f"Signal: {signal} | "
                f"Last: ₹{last_close:,.2f} | "
                f"Predicted: ₹{predicted_close:,.2f}"
            )
            return {
                "signal"    : signal,
                "move_pct"  : move_pct,
                "predicted" : predicted_close,
                "last_price": last_close,
            }

        except Exception as e:
            print(f"[KRONOS] ❌ Forecast error: {e}")
            import traceback
            traceback.print_exc()
            self.available = False
            return self._skip(last_close)

    def _skip(self, last_price: float) -> dict:
        return {
            "signal"    : "SKIP",
            "move_pct"  : 0.0,
            "predicted" : 0.0,
            "last_price": last_price,
        }


# ============================================================
# UPSTOX DATA FEED
# ============================================================
class UpstoxDataFeed:
    """
    Fetches NIFTY data from Upstox API.

    Candle fetch (matches original nifty_options_bot.py exactly):
      ✅ v3 endpoint for ALL candle requests
      ✅ 5-min candles fetched directly — zero aggregation
      ✅ 18-day history fetch → ~250 completed bars
      ✅ Intraday fetch → today's bars
      ✅ Merge both → deduplicate by timestamp
      ✅ Only keep bars where bar_end_time <= now (completed)
      ✅ Sort oldest→newest, take last 256
      ✅ Minimum 120 bars required before Kronos fires

    Spot / Option LTP:
      ✅ v2 market-quote/ltp (unchanged, confirmed working)
      ✅ KeyError fix: next(iter(data["data"].values()))
    """

    def __init__(self, access_token: str):
        self.access_token       = access_token
        self.headers            = {
            "Authorization": f"Bearer {access_token}",
            "Accept"       : "application/json",
        }
        self._candle_cache      = []
        self._last_candle_fetch = None

    def get_nifty_candles(self) -> list:
        """
        Fetch NIFTY 5-min candles.

        Step 1 — History (v3):
          GET /v3/historical-candle/{key}/minutes/5/{yesterday}/{18d_ago}
          Returns ~250 completed bars from prior trading days.

        Step 2 — Intraday (v3):
          GET /v3/historical-candle/intraday/{key}/minutes/5
          Returns today's completed 5-min bars.

        Step 3 — Merge:
          Deduplicate by timestamp.
          Discard any bar whose bar_end_time > now (incomplete).
          Sort oldest→newest. Take last 256.

        ✅ Cache: 55 seconds — avoids flooding API
        ✅ Returns full OHLCV list oldest → newest
        """
        now = datetime.now(IST)

        if (
            self._last_candle_fetch and
            (now - self._last_candle_fetch).total_seconds() < 55
        ):
            return self._candle_cache

        encoded_key = quote(NIFTY_SPOT_KEY, safe="")
        today       = now.date()
        yesterday   = today - timedelta(days=1)
        start_date  = today - timedelta(days=18)

        # ── Step 1: Historical candles (last 18 days) ─────────
        history_url = (
            f"{UPSTOX_V3_URL}/historical-candle/"
            f"{encoded_key}/minutes/5/"
            f"{yesterday.strftime('%Y-%m-%d')}/"
            f"{start_date.strftime('%Y-%m-%d')}"
        )
        history_bars = []
        try:
            resp = requests.get(
                history_url, headers=self.headers, timeout=10
            )
            if resp.status_code == 200:
                history_bars = resp.json()["data"]["candles"]
                print(
                    f"[DATA] ✅ Historical 5min: "
                    f"{len(history_bars)} bars "
                    f"({start_date} → {yesterday})"
                )
            else:
                print(
                    f"[DATA] ❌ History fetch: "
                    f"HTTP {resp.status_code} | "
                    f"{resp.text[:200]}"
                )
        except Exception as e:
            print(f"[DATA] ❌ History fetch error: {e}")

        # ── Step 2: Intraday candles (today) ──────────────────
        intraday_url = (
            f"{UPSTOX_V3_URL}/historical-candle/"
            f"intraday/{encoded_key}/minutes/5"
        )
        intraday_bars = []
        try:
            resp = requests.get(
                intraday_url, headers=self.headers, timeout=10
            )
            if resp.status_code == 200:
                intraday_bars = resp.json()["data"]["candles"]
                print(
                    f"[DATA] ✅ Intraday 5min: "
                    f"{len(intraday_bars)} bars today"
                )
            else:
                print(
                    f"[DATA] ❌ Intraday fetch: "
                    f"HTTP {resp.status_code} | "
                    f"{resp.text[:200]}"
                )
        except Exception as e:
            print(f"[DATA] ❌ Intraday fetch error: {e}")

        # ── Step 3: Merge — only completed bars ───────────────
        # Upstox returns newest-first → merge both lists
        all_bars = history_bars + intraday_bars

        if not all_bars:
            print("[DATA] ❌ No candle data received")
            return self._candle_cache

        # Deduplicate by timestamp.
        # Keep bar only if bar_end_time (bar_ts + 5min) <= now.
        merged = {}
        for b in all_bars:
            ts_str = b[0]
            try:
                bar_ts     = pd.Timestamp(ts_str).tz_localize(IST) \
                             if pd.Timestamp(ts_str).tzinfo is None \
                             else pd.Timestamp(ts_str).astimezone(IST)
                bar_end    = bar_ts + timedelta(minutes=5)
                now_aware  = now if now.tzinfo else \
                             IST.localize(now)
                if bar_end <= now_aware:
                    merged[ts_str] = b
            except Exception:
                merged[ts_str] = b   # keep on parse error

        # Sort oldest → newest, take last 256
        sorted_bars = [
            merged[k]
            for k in sorted(merged.keys())
        ]
        candles = sorted_bars[-KRONOS_CONTEXT_BARS:]

        self._candle_cache      = candles
        self._last_candle_fetch = now

        if candles:
            latest = candles[-1]
            kronos_ready = (
                "✅ KRONOS CAN FIRE"
                if len(candles) >= KRONOS_MIN_CONTEXT
                else f"⚠️ Need {KRONOS_MIN_CONTEXT - len(candles)} more bars"
            )
            print(
                f"[DATA] ✅ {len(candles)} x5min candles "
                f"(merged history+intraday) | "
                f"Latest close: ₹{float(latest[4]):,.2f} | "
                f"{kronos_ready}"
            )
        else:
            print("[DATA] ⚠️ Zero completed candles after merge")

        return candles

    def get_nifty_spot(self) -> float:
        """
        Current NIFTY spot LTP via v2 market-quote/ltp.
        ✅ Fix: use first value from response dict (key separator varies)
        """
        url    = f"{UPSTOX_BASE_URL}/market-quote/ltp"
        params = {"instrument_key": NIFTY_SPOT_KEY}
        try:
            resp = requests.get(
                url, headers=self.headers,
                params=params, timeout=5
            )
            if resp.status_code == 200:
                data       = resp.json()
                first_item = next(iter(data["data"].values()))
                return float(first_item["last_price"])
        except Exception as e:
            print(f"[DATA] ❌ Spot error: {e}")
        return 0.0

    def get_option_ltp(
        self,
        strike   : int,
        direction: str,
        expiry   : str
    ) -> float:
        """
        Get LTP for specific NIFTY option.
        Upstox format: NFO_OPT|NIFTY{YYMMDD}{STRIKE}{CE/PE}
        """
        try:
            exp_dt   = datetime.strptime(expiry, "%d-%b-%Y")
            exp_code = exp_dt.strftime("%y%m%d")
        except Exception:
            exp_code = expiry.replace("-", "")

        inst_key = f"NFO_OPT|NIFTY{exp_code}{strike}{direction}"
        url      = f"{UPSTOX_BASE_URL}/market-quote/ltp"
        params   = {"instrument_key": inst_key}
        try:
            resp = requests.get(
                url, headers=self.headers,
                params=params, timeout=5
            )
            if resp.status_code == 200:
                data       = resp.json()
                first_item = next(iter(data["data"].values()))
                ltp        = float(first_item["last_price"])
                print(
                    f"[DATA] Option LTP: "
                    f"{strike} {direction} = ₹{ltp:.2f}"
                )
                return ltp
            else:
                print(
                    f"[DATA] ❌ Option LTP: "
                    f"HTTP {resp.status_code}"
                )
        except Exception as e:
            print(f"[DATA] ❌ Option LTP error: {e}")
        return 0.0

    def get_nearest_tuesday_expiry(self) -> str:
        """
        NIFTY weekly options expire every Tuesday.
        Returns nearest upcoming Tuesday as "DD-Mon-YYYY".
        If today IS Tuesday → use today.
        """
        today      = date.today()
        weekday    = today.weekday()   # Monday=0, Tuesday=1
        days_ahead = (1 - weekday) % 7
        expiry     = today if days_ahead == 0 else (
            today + timedelta(days=days_ahead)
        )
        expiry_str = expiry.strftime("%d-%b-%Y")
        print(f"[DATA] ✅ Nearest expiry: {expiry_str}")
        return expiry_str


# ============================================================
# MAIN ENGINE
# ============================================================
class MainEngine:
    """
    Master orchestrator.
    ✅ Runs signal check + price monitor every 60 seconds.
    Ties Kronos → Data → Risk → Paper/Live → Telegram → Log
    """

    def __init__(self, cli_live_flag: bool = False):
        print("\n" + "=" * 55)
        print("  🤖 KRONOS-MINI NIFTY OPTIONS BUYING BOT")
        print(f"  Started: {format_ist()}")
        print("=" * 55 + "\n")

        try:
            validate_config()
        except ValueError as e:
            print(f"\n❌ CONFIG ERROR:\n{e}")
            sys.exit(1)

        self.kronos       = KronosEngine()
        self.data_feed    = UpstoxDataFeed(
            access_token=UPSTOX_ACCESS_TOKEN
        )
        self.paper_trader = PaperTrader()
        self.live_trader  = LiveTrader()

        if not PAPER_MODE and cli_live_flag:
            is_live = self.live_trader.check_all_gates(cli_live_flag)
            if not is_live:
                print(
                    "[MAIN] ⚠️ Live gates failed — "
                    "defaulting to PAPER mode"
                )
        else:
            print("[MAIN] 📄 Running in PAPER MODE (default)")

        self.expiry_str = (
            self.data_feed.get_nearest_tuesday_expiry()
        )

        self.nifty_open            = 0.0
        self.last_signal_direction = None
        self.last_signal_time      = None

        alert_bot_started(
            capital    = TOTAL_CAPITAL,
            paper_mode = PAPER_MODE
        )
        print(
            f"\n[MAIN] ✅ Bot ready | "
            f"Expiry: {self.expiry_str} | "
            f"Signal every: {SIGNAL_INTERVAL_SECONDS}s"
        )

    def _get_direction(self, signal: str):
        if signal == "STRONG_BULLISH":
            return "CE"
        if signal == "STRONG_BEARISH":
            return "PE"
        return None

    def _is_trading_time(self) -> bool:
        now_time = datetime.now(IST).time()
        return TRADE_START_TIME <= now_time <= TRADE_END_TIME

    def _is_square_off_time(self) -> bool:
        now_time = datetime.now(IST).time()
        return now_time >= SQUARE_OFF_TIME

    def _wait_for_market(self):
        """Wait until market opens at 9:15 AM IST"""
        while True:
            now      = datetime.now(IST)
            now_time = now.time()
            if now_time >= MARKET_OPEN:
                print("[MAIN] ✅ Market open — bot active")
                return
            market_dt = datetime.combine(
                now.date(), MARKET_OPEN
            ).replace(tzinfo=IST)
            wait_secs = (market_dt - now).total_seconds()
            if wait_secs > 0:
                print(
                    f"[MAIN] ⏳ Waiting for market open "
                    f"({int(wait_secs/60)}m "
                    f"{int(wait_secs%60)}s)"
                )
                time.sleep(min(60, wait_secs))
            else:
                return

    def _run_one_cycle(self) -> bool:
        """
        MAIN 60-SECOND CYCLE:
        1. Check if 3:15 PM → square off → end session
        2. If open position → monitor SL/T1/T2/trail
        3. If no position → Kronos forecast → enter trade
        Returns True if session should end.
        """
        now     = datetime.now(IST)
        now_str = now.strftime("%I:%M:%S %p IST")

        # ── 3:15 PM SQUARE-OFF ────────────────────────────────
        if self._is_square_off_time():
            pos = self.paper_trader.risk_manager.open_position
            if pos and pos.is_open:
                print(f"[MAIN] ⏰ 3:15 PM — Auto square-off")
                spot    = self.data_feed.get_nifty_spot()
                premium = self.data_feed.get_option_ltp(
                    pos.strike, pos.direction, self.expiry_str
                )
                exit_px = premium if premium > 0 else pos.entry_price
                self.paper_trader.on_price_update(
                    current_premium = exit_px,
                    spot_price      = spot
                )
            return True

        # ── PRICE MONITOR (open position) ─────────────────────
        pos = self.paper_trader.risk_manager.open_position
        if pos and pos.is_open:
            current_premium = self.data_feed.get_option_ltp(
                pos.strike, pos.direction, self.expiry_str
            )
            spot = self.data_feed.get_nifty_spot()
            if current_premium > 0 and spot > 0:
                self.paper_trader.on_price_update(
                    current_premium = current_premium,
                    spot_price      = spot
                )
            else:
                print("[MAIN] ⚠️ Price fetch failed — holding")
            return False

        # ── SIGNAL CHECK (no open position) ───────────────────
        if not self._is_trading_time():
            print(f"[MAIN] ⏰ {now_str} — Outside signal hours")
            return False

        # Fetch merged history + intraday 5-min candles
        candles = self.data_feed.get_nifty_candles()
        if not candles:
            print("[MAIN] ❌ No candle data — skipping cycle")
            return False

        # Track market open price
        if self.nifty_open == 0.0:
            self.nifty_open = candles[0][4]

        # Run Kronos forecast
        result   = self.kronos.forecast(candles)
        signal   = result["signal"]
        move_pct = result["move_pct"]

        if signal in ("SKIP", "NEUTRAL"):
            print(
                f"[MAIN] ⏰ {now_str} | "
                f"Signal: {signal} | "
                f"Move: {move_pct:+.4%} | No trade"
            )
            return False

        # Get spot price
        spot = self.data_feed.get_nifty_spot()
        if spot == 0.0:
            print("[MAIN] ❌ Spot fetch failed — skip")
            return False

        # ATM strike — nearest 50
        atm_strike = (
            round(spot / NIFTY_STRIKE_STEP) * NIFTY_STRIKE_STEP
        )
        direction = self._get_direction(signal)
        if not direction:
            return False

        # ── DUPLICATE SIGNAL CHECK ────────────────────────────
        if (
            self.last_signal_direction == direction and
            self.last_signal_time and
            (now - self.last_signal_time).total_seconds() < 300
        ):
            print(
                f"[MAIN] ⏳ Duplicate {direction} — "
                f"5 min cooldown active"
            )
            return False

        # Get option LTP
        premium = self.data_feed.get_option_ltp(
            atm_strike, direction, self.expiry_str
        )
        if premium == 0.0:
            print("[MAIN] ❌ Option LTP unavailable — skip")
            return False

        print(
            f"\n[MAIN] 📡 {now_str} | "
            f"{signal} | "
            f"{atm_strike} {direction} | "
            f"₹{premium:.2f} | "
            f"Spot ₹{spot:,.2f}"
        )

        self.last_signal_direction = direction
        self.last_signal_time      = now

        if PAPER_MODE:
            self.paper_trader.on_kronos_signal(
                signal        = signal,
                forecast_move = move_pct,
                atm_strike    = atm_strike,
                direction     = direction,
                premium_ltp   = premium,
                spot_price    = spot,
                expiry_str    = self.expiry_str
            )
        else:
            self.live_trader.on_kronos_signal(
                signal        = signal,
                forecast_move = move_pct,
                atm_strike    = atm_strike,
                direction     = direction,
                premium_ltp   = premium,
                spot_price    = spot,
                expiry_str    = self.expiry_str
            )
        return False

    def run(self):
        """
        MAIN LOOP:
        - Wait for market open (9:15 AM IST)
        - Run one cycle every 60 seconds
        - Send EOD summary at 3:20 PM IST
        - Exit cleanly
        """
        from datetime import time as dtime
        print("[MAIN] 🚀 Main loop starting...")
        self._wait_for_market()

        eod_sent = False
        while True:
            now      = datetime.now(IST)
            now_time = now.time()

            # ── EOD — After 3:20 PM ───────────────────────────
            eod_time = dtime(15, 20)
            if now_time >= eod_time and not eod_sent:
                print("[MAIN] 📊 Sending EOD Summary...")
                nifty_close = self.data_feed.get_nifty_spot()
                is_tuesday  = now.weekday() == 1
                self.paper_trader.send_eod_summary(
                    nifty_open  = self.nifty_open,
                    nifty_close = nifty_close,
                    is_expiry   = is_tuesday
                )
                eod_sent = True
                print("[MAIN] ✅ EOD done. Shutting down.")
                break

            # ── MAIN 60-SECOND CYCLE ──────────────────────────
            try:
                session_ended = self._run_one_cycle()
                if session_ended:
                    print(
                        "[MAIN] 3:15 PM reached — "
                        "waiting for EOD summary..."
                    )
            except Exception as e:
                print(f"[MAIN] ❌ Cycle error: {e}")

            print(
                f"[MAIN] ⏳ Next cycle in "
                f"{SIGNAL_INTERVAL_SECONDS}s | "
                f"{format_ist()}"
            )
            time.sleep(SIGNAL_INTERVAL_SECONDS)

        print("[MAIN] 👋 Bot session complete")
        sys.exit(0)


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Kronos-mini Nifty Options Buying Bot"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable live trading (all 4 safety gates required)"
    )
    args   = parser.parse_args()
    engine = MainEngine(cli_live_flag=args.live)
    engine.run()
