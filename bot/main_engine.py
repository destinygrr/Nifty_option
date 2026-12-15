# ============================================================
# bot/main_engine.py
# MASTER ORCHESTRATOR — GITHUB ACTIONS COMPATIBLE
# ✅ FIXED: Uses shiyu-coder/Kronos native classes (not transformers)
# ✅ FIXED: All imports use bot. prefix
# ✅ FIXED: URL-encode instrument key (HTTP 400 fix)
# ✅ FIXED: Intraday endpoint — no date in URL
# ✅ FIXED: Spot price KeyError — use first item from response
# ✅ FIXED: 5minute interval rejected (UDAPI1076) →
#           fetch 1minute + aggregate 5→1 into 5-min OHLCV bars
# ✅ Signal check every 60 seconds
# ============================================================
import os
import sys
import time
import json
import argparse
import requests
import numpy as np
import pandas as pd
from datetime import datetime, date, timedelta
from urllib.parse import quote
import pytz
# ── Kronos-mini via shiyu-coder/Kronos source classes ────────
# NOTE: We do NOT import transformers AutoModel/AutoTokenizer.
# Kronos has its own Kronos, KronosTokenizer, KronosPredictor
# classes inside the cloned repo. They are imported at runtime
# inside KronosEngine.__init__ after sys.path.insert.
from huggingface_hub import snapshot_download
# ── Bot package imports (bot. prefix required for GitHub Actions)
from bot.config import (
    IST,
    TOTAL_CAPITAL,
    KRONOS_MODEL_ID,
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
      4. KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k")
      5. Kronos.from_pretrained(local_model_dir)
      6. KronosPredictor(model, tokenizer, max_context=2048)
    Forecast:
      - Builds a pandas DataFrame of OHLC from Upstox candles
      - Calls predictor.predict(df, x_timestamp, y_timestamp, ...)
      - Returns predicted close 3 bars (15 min) ahead
      - Signal: STRONG_BULLISH / STRONG_BEARISH / NEUTRAL / SKIP
    If model fails at ANY point → SKIP (never fake a signal)
    """
    def __init__(self):
        print("[KRONOS] Loading Kronos-mini (4.1M params)...")
        print(f"[KRONOS] Model: {KRONOS_MODEL_ID}")
        print(f"[KRONOS] Commit: {KRONOS_COMMIT_HASH[:12]}...")
        self.predictor = None
        self.available = False
        try:
            # ── Step 1: Add cloned Kronos source to sys.path ─
            kronos_src = os.environ.get("KRONOS_SRC", "")
            if not kronos_src or not os.path.isdir(kronos_src):
                print(
                    f"[KRONOS] ❌ KRONOS_SRC not set or missing: "
                    f"'{kronos_src}'"
                )
                print(
                    "[KRONOS] ❌ The workflow must clone "
                    "shiyu-coder/Kronos into kronos_src/"
                )
                return
            sys.path.insert(0, kronos_src)
            print(f"[KRONOS] ✅ Added to sys.path: {kronos_src}")
            # ── Step 2: Import Kronos native classes ──────────
            from model import Kronos, KronosTokenizer, KronosPredictor
            print("[KRONOS] ✅ Imported Kronos, KronosTokenizer, KronosPredictor")
            # ── Step 3: Download model weights from HuggingFace
            print("[KRONOS] Downloading model weights...")
            local_model_dir = snapshot_download(
                repo_id  = KRONOS_MODEL_ID,
                revision = KRONOS_COMMIT_HASH
            )
            print(f"[KRONOS] ✅ Weights at: {local_model_dir}")
            # ── Step 4: Peek at config.json for debug info ────
            cfg_path = os.path.join(local_model_dir, "config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path) as f:
                    cfg_dict = json.load(f)
                print(
                    f"[KRONOS] Config keys: "
                    f"{list(cfg_dict.keys())[:8]}..."
                )
            # ── Step 5: Load tokenizer ────────────────────────
            # Kronos-mini requires Kronos-Tokenizer-2k (2048 ctx)
            print("[KRONOS] Loading KronosTokenizer...")
            tokenizer = KronosTokenizer.from_pretrained(
                "NeoQuasar/Kronos-Tokenizer-2k"
            )
            print("[KRONOS] ✅ KronosTokenizer loaded")
            # ── Step 6: Load model ────────────────────────────
            print("[KRONOS] Loading Kronos model...")
            model = Kronos.from_pretrained(local_model_dir)
            print("[KRONOS] ✅ Kronos model loaded")
            # ── Step 7: Create predictor ──────────────────────
            # Kronos-mini max_context = 2048
            # GitHub Actions = CPU only, so device="cpu"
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
                     from Upstox, oldest first.
        Uses last KRONOS_CONTEXT_BARS (256) candles.
        Needs minimum KRONOS_MIN_CONTEXT (120) candles.
        Forecasts KRONOS_FORECAST_BARS (3) bars = 15 minutes ahead.
        Returns:
        {
          "signal"    : "STRONG_BULLISH"|"STRONG_BEARISH"|
                        "NEUTRAL"|"SKIP",
          "move_pct"  : float,
          "predicted" : float,
          "last_price": float
        }
        """
        # ── Kronos not loaded ─────────────────────────────────
        if not self.available or self.predictor is None:
            print("[KRONOS] ❌ Predictor not available — SKIP")
            return self._skip(0.0)
        # ── Minimum bars check ────────────────────────────────
        if len(candles) < KRONOS_MIN_CONTEXT:
            print(
                f"[KRONOS] ❌ Only {len(candles)} candles — "
                f"need {KRONOS_MIN_CONTEXT} minimum. SKIP."
            )
            return self._skip(0.0)
        # ── Use last N completed candles ──────────────────────
        context = candles[-KRONOS_CONTEXT_BARS:]
        last_close = context[-1][4]  # close price
        try:
            # ── Build input DataFrame (OHLC required) ─────────
            # Kronos expects: df with columns [open, high, low, close]
            # Volume/amount are optional.
            # Upstox candle format: [timestamp, O, H, L, C, vol]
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
                "open"   : opens,
                "high"   : highs,
                "low"    : lows,
                "close"  : closes,
                "volume" : volumes,
            })
            x_timestamp = pd.Series(timestamps)
            # ── Build y_timestamp for forecast horizon ────────
            # 3 bars ahead × 5 min = 15 minutes
            last_ts = timestamps[-1]
            y_timestamps = []
            for i in range(1, KRONOS_FORECAST_BARS + 1):
                y_timestamps.append(
                    last_ts + pd.Timedelta(minutes=5 * i)
                )
            y_timestamp = pd.Series(y_timestamps)
            print(
                f"[KRONOS] Running forecast | "
                f"Context: {len(context)} bars | "
                f"Last close: ₹{last_close:,.2f} | "
                f"Horizon: {KRONOS_FORECAST_BARS} bars"
            )
            # ── Run prediction ────────────────────────────────
            pred_df = self.predictor.predict(
                df           = x_df,
                x_timestamp  = x_timestamp,
                y_timestamp  = y_timestamp,
                pred_len     = KRONOS_FORECAST_BARS,
                T            = KRONOS_TEMPERATURE,
                top_p        = KRONOS_TOP_P,
                sample_count = KRONOS_SAMPLES,
            )
            print(f"[KRONOS] Prediction output:\n{pred_df}")
            # ── Extract predicted close at last forecast bar ──
            # pred_df has columns: open, high, low, close, ...
            # We want the 'close' of the last row (bar 3 = +15 min)
            predicted_close = float(pred_df["close"].iloc[-1])
            move_pct = (predicted_close - last_close) / last_close
            # ── Signal mapping ────────────────────────────────
            if move_pct >= KRONOS_SIGNAL_THRESHOLD:       # +0.20%
                signal = "STRONG_BULLISH"
            elif move_pct <= -KRONOS_SIGNAL_THRESHOLD:    # -0.20%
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
                "signal"     : signal,
                "move_pct"   : move_pct,
                "predicted"  : predicted_close,
                "last_price" : last_close
            }
        except Exception as e:
            print(f"[KRONOS] ❌ Forecast error: {e}")
            import traceback
            traceback.print_exc()
            # CRITICAL: On failure → SKIP, never fake signal
            self.available = False
            return self._skip(last_close)

    def _skip(self, last_price: float) -> dict:
        """Return a SKIP result"""
        return {
            "signal"     : "SKIP",
            "move_pct"   : 0.0,
            "predicted"  : 0.0,
            "last_price" : last_price
        }


# ============================================================
# UPSTOX DATA FEED
# ============================================================
class UpstoxDataFeed:
    """
    Fetches NIFTY data from Upstox API.
    Read-only — no order placement here.
    Now returns FULL candle data (not just closes) for Kronos.
    """
    def __init__(self, access_token: str):
        self.access_token       = access_token
        self.headers            = {
            "Authorization" : f"Bearer {access_token}",
            "Accept"        : "application/json"
        }
        self._candle_cache      = []
        self._last_candle_fetch = None

    def get_nifty_candles(self) -> list:
        """
        Fetch NIFTY 5-min candles from Upstox.

        ✅ FIX (UDAPI1076): Upstox intraday endpoint only accepts
           1minute or 30minute. The 5minute interval is rejected
           with HTTP 400. We fetch 1-minute candles and aggregate
           every 5 consecutive bars into one 5-min OHLCV candle
           entirely inside this function. The rest of the bot
           sees clean 5-min candles — nothing else changes.

        Aggregation rule per group of 5 x 1-min bars:
          timestamp = group[0][0]   ← open of first bar
          open      = group[0][1]
          high      = max(c[2] for c in group)
          low       = min(c[3] for c in group)
          close     = group[4][4]   ← close of last bar
          volume    = sum(c[5] for c in group)

        Only COMPLETE groups of 5 are kept.
        Incomplete trailing group (e.g. current in-progress
        bar) is intentionally discarded so Kronos always
        receives only fully-closed candles.

        ✅ FIX: URL-encode instrument key
                NSE_INDEX|Nifty 50 → NSE_INDEX%7CNifty%2050
        ✅ Cache: 55 seconds (avoid flooding API)
        ✅ Returns full OHLCV list oldest → newest
        """
        now = datetime.now(IST)

        # ── Return fresh cache if still valid ─────────────────
        if (
            self._last_candle_fetch and
            (now - self._last_candle_fetch).seconds < 55
        ):
            return self._candle_cache

        # ── URL-encode instrument key ──────────────────────────
        # NSE_INDEX|Nifty 50  →  NSE_INDEX%7CNifty%2050
        encoded_key = quote(NIFTY_SPOT_KEY, safe="")

        # ── Endpoint: 1minute intraday (only valid interval) ──
        # ❌ /5minute  →  HTTP 400  UDAPI1076
        # ✅ /1minute  →  HTTP 200  (we aggregate below)
        url = (
            f"{UPSTOX_BASE_URL}/historical-candle/"
            f"intraday/{encoded_key}/1minute"
        )

        try:
            resp = requests.get(url, headers=self.headers, timeout=10)

            if resp.status_code != 200:
                print(
                    f"[DATA] ❌ 1min candles: "
                    f"HTTP {resp.status_code} | "
                    f"{resp.text[:200]}"
                )
                return self._candle_cache  # return last cache on error

            raw_candles = resp.json()["data"]["candles"]
            # Upstox returns newest-first → reverse to oldest-first
            raw_candles = list(reversed(raw_candles))
            n_raw = len(raw_candles)

            if n_raw == 0:
                print("[DATA] ⚠️ Empty 1min candle data from Upstox")
                return self._candle_cache

            # ── Aggregate 5 x 1-min bars → 1 x 5-min bar ─────
            # Only keep COMPLETE groups of exactly 5 bars.
            # Discard any trailing incomplete group so Kronos
            # always gets fully-closed candles.
            five_min_candles = []
            n_complete_groups = n_raw // 5  # integer division

            for g in range(n_complete_groups):
                start = g * 5
                group = raw_candles[start : start + 5]  # 5 bars

                agg_timestamp = group[0][0]                        # open ts of first bar
                agg_open      = float(group[0][1])                 # open of first bar
                agg_high      = max(float(c[2]) for c in group)    # max high
                agg_low       = min(float(c[3]) for c in group)    # min low
                agg_close     = float(group[4][4])                 # close of last bar
                agg_volume    = sum(
                    float(c[5]) if len(c) > 5 else 0.0
                    for c in group
                )

                five_min_candles.append([
                    agg_timestamp,
                    agg_open,
                    agg_high,
                    agg_low,
                    agg_close,
                    agg_volume,
                ])

            # ── Cache and log ──────────────────────────────────
            self._candle_cache      = five_min_candles
            self._last_candle_fetch = now

            if five_min_candles:
                latest = five_min_candles[-1]
                print(
                    f"[DATA] ✅ {len(five_min_candles)} x5min candles "
                    f"(from {n_raw} x1min) | "
                    f"Latest close: ₹{latest[4]:,.2f}"
                )
            else:
                # Edge case: fewer than 5 raw candles (pre-market)
                print(
                    f"[DATA] ⚠️ Only {n_raw} x1min bars — "
                    f"need ≥5 for first 5-min candle"
                )

            return five_min_candles

        except Exception as e:
            print(f"[DATA] ❌ Candle fetch/aggregation error: {e}")
            import traceback
            traceback.print_exc()

        return self._candle_cache  # return last cache on any exception

    def get_nifty_spot(self) -> float:
        """
        Current NIFTY spot LTP.
        ✅ FIX: Upstox response key uses colon separator
        Request : NSE_INDEX|Nifty 50
        Response: NSE_INDEX:Nifty 50
        Solution: grab first item from data dict directly
        """
        url    = f"{UPSTOX_BASE_URL}/market-quote/ltp"
        params = {"instrument_key": NIFTY_SPOT_KEY}
        try:
            resp = requests.get(
                url, headers=self.headers,
                params=params, timeout=5
            )
            if resp.status_code == 200:
                data = resp.json()
                # ✅ Use first value regardless of key format
                first_item = next(iter(data["data"].values()))
                ltp = float(first_item["last_price"])
                return ltp
        except Exception as e:
            print(f"[DATA] ❌ Spot error: {e}")
        return 0.0

    def get_option_ltp(
        self,
        strike    : int,
        direction : str,
        expiry    : str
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
                data = resp.json()
                # ✅ Use first value regardless of key format
                first_item = next(iter(data["data"].values()))
                ltp = float(first_item["last_price"])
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
        # ── Validate all GitHub Secrets first ─────────────────
        try:
            validate_config()
        except ValueError as e:
            print(f"\n❌ CONFIG ERROR:\n{e}")
            sys.exit(1)
        # ── Initialize components ─────────────────────────────
        self.kronos       = KronosEngine()
        self.data_feed    = UpstoxDataFeed(
            access_token  = UPSTOX_ACCESS_TOKEN
        )
        self.paper_trader = PaperTrader()
        self.live_trader  = LiveTrader()
        # ── Live gate check ───────────────────────────────────
        if not PAPER_MODE and cli_live_flag:
            is_live = self.live_trader.check_all_gates(
                cli_live_flag
            )
            if not is_live:
                print(
                    "[MAIN] ⚠️ Live gates failed — "
                    "defaulting to PAPER mode"
                )
        else:
            print("[MAIN] 📄 Running in PAPER MODE (default)")
        # ── Expiry ────────────────────────────────────────────
        self.expiry_str = (
            self.data_feed.get_nearest_tuesday_expiry()
        )
        # ── State ─────────────────────────────────────────────
        self.nifty_open            = 0.0
        self.last_signal_direction = None
        self.last_signal_time      = None
        # ── Startup alert ─────────────────────────────────────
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
        """Map Kronos signal to CE or PE"""
        if signal == "STRONG_BULLISH":
            return "CE"
        if signal == "STRONG_BEARISH":
            return "PE"
        return None

    def _is_trading_time(self) -> bool:
        """Check if current IST time is within trading window"""
        now_time = datetime.now(IST).time()
        return TRADE_START_TIME <= now_time <= TRADE_END_TIME

    def _is_square_off_time(self) -> bool:
        """Check if 3:15 PM IST or later"""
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
        ✅ MAIN 60-SECOND CYCLE:
        1. Check if 3:15 PM → square off
        2. If open position → monitor SL/T1/T2/trail
        3. If no position → run Kronos + enter trade
        Returns True if session should end (3:15 PM hit)
        """
        now     = datetime.now(IST)
        now_str = now.strftime("%I:%M:%S %p IST")

        # ── SQUARE-OFF CHECK (3:15 PM) ───────────────────────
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
            return True  # End session

        # ── PRICE MONITOR (open position) ────────────────────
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

        # ── SIGNAL CHECK (no open position) ──────────────────
        if not self._is_trading_time():
            print(f"[MAIN] ⏰ {now_str} — Outside signal hours")
            return False

        # Fetch candles — now returns aggregated 5-min OHLCV
        # (1min fetch + aggregation happens inside get_nifty_candles)
        candles = self.data_feed.get_nifty_candles()
        if not candles:
            print("[MAIN] ❌ No candle data — skipping cycle")
            return False

        # Track market open price (close of first 5-min candle)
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
            (now - self.last_signal_time).seconds < 300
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

        # Record for duplicate check
        self.last_signal_direction = direction
        self.last_signal_time      = now

        # Execute trade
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
        ✅ MAIN LOOP:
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

            # ✅ Wait exactly 60 seconds before next cycle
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
