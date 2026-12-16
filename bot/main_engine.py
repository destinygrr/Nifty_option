# ============================================================
# bot/main_engine.py
# MASTER ORCHESTRATOR — GITHUB ACTIONS COMPATIBLE
# ✅ FIXED: Uses shiyu-coder/Kronos native classes (not transformers)
# ✅ FIXED: All imports use bot. prefix
# ✅ FIXED: URL-encode instrument key (HTTP 400 fix)
# ✅ FIXED: Spot price KeyError — use first item from response
# ✅ FIXED: v3 API endpoint (matches original nifty_options_bot.py)
# ✅ FIXED: 5-min candles fetched directly — no 1-min aggregation
# ✅ FIXED: 18-day history + intraday merge (matches original)
# ✅ FIXED: sample_count=3, verbose=False (matches original)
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

# ── v3 base URL (original uses /v3/ for historical candles) ──
UPSTOX_V3_URL = "https://api.upstox.com/v3"


# ============================================================
# KRONOS-MINI ENGINE
# ============================================================
class KronosEngine:
    """
    Kronos-mini wrapper using shiyu-coder/Kronos native classes.
    Loading sequence matches original nifty_options_bot.py:
      1. sys.path.insert → cloned kronos_src/
      2. from model import Kronos, KronosTokenizer, KronosPredictor
      3. snapshot_download model weights from HuggingFace
      4. KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k")
      5. Kronos.from_pretrained(local_model_dir)
      6. KronosPredictor(model, tokenizer, max_context=256)
    Forecast matches original:
      - sample_count=3 (original uses 3, not 5)
      - verbose=False (original passes this)
      - T=1.0, top_p=0.9 (matches original)
      - pred_len=3 (3 bars × 5 min = 15 min ahead)
    Signal: STRONG_BULLISH / STRONG_BEARISH / NEUTRAL / SKIP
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
            # max_context=256 matches original
            # GitHub Actions = CPU only, so device="cpu"
            self.predictor = KronosPredictor(
                model,
                tokenizer,
                device      = "cpu",
                max_context = KRONOS_CONTEXT_BARS   # 256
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

        Matches original nifty_options_bot.py forecast() exactly:
          - Takes last 256 completed 5-min bars
          - Minimum 120 bars required
          - sample_count=3  ← matches original (not 5)
          - verbose=False   ← matches original
          - T=1.0, top_p=0.9
          - pred_len=3 (3 bars = 15 min ahead)
          - Skip threshold: abs(f) < 0.001 in original (0.1%)
            but we use 0.20% per your confirmed override

        Args:
            candles: list of [timestamp, open, high, low, close, volume]
                     oldest first, only completed bars.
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
        # ── Minimum bars check (matches original: 120 minimum) ─
        if len(candles) < KRONOS_MIN_CONTEXT:
            print(
                f"[KRONOS] ❌ Only {len(candles)} candles — "
                f"need {KRONOS_MIN_CONTEXT} minimum. SKIP."
            )
            return self._skip(0.0)
        # ── Use last 256 completed candles (matches original) ──
        context    = candles[-KRONOS_CONTEXT_BARS:]
        last_close = context[-1][4]  # close of last bar
        try:
            # ── Build input DataFrame ─────────────────────────
            # Original: df[['open','high','low','close','volume']]
            # Nifty spot index has no traded volume — preserve
            # zero, never fabricate it (original comment kept).
            timestamps = []
            opens      = []
            highs      = []
            lows       = []
            closes     = []
            volumes    = []
            for c in context:
                # Original uses parse(b[0]).replace(tzinfo=None)
                ts = datetime.fromisoformat(c[0]) if isinstance(c[0], str) else c[0]
                if hasattr(ts, 'tzinfo') and ts.tzinfo is not None:
                    ts = ts.replace(tzinfo=None)
                timestamps.append(pd.Timestamp(ts))
                opens.append(float(c[1]))
                highs.append(float(c[2]))
                lows.append(float(c[3]))
                closes.append(float(c[4]))
                volumes.append(float(c[5]) if len(c) > 5 else 0.0)
            df = pd.DataFrame({
                "open"   : opens,
                "high"   : highs,
                "low"    : lows,
                "close"  : closes,
                "volume" : volumes,
            })
            # ── x_timestamp: naive datetimes (matches original) ─
            x = pd.Series(timestamps)
            # ── y_timestamp: 3 bars × 5 min ahead ────────────
            # Original: y=pd.Series([x.iloc[-1]+timedelta(minutes=5*i) for i in (1,2,3)])
            y = pd.Series([
                x.iloc[-1] + pd.Timedelta(minutes=5 * i)
                for i in (1, 2, 3)
            ])
            print(
                f"[KRONOS] Running forecast | "
                f"Context: {len(context)} bars | "
                f"Last close: ₹{last_close:,.2f} | "
                f"Horizon: 3 bars (15 min)"
            )
            # ── Run prediction — matches original exactly ─────
            # sample_count=3  ← original uses 3
            # verbose=False   ← original passes this
            # T=1.0, top_p=0.9, pred_len=3
            pred = self.predictor.predict(
                df           = df[['open', 'high', 'low', 'close', 'volume']],
                x_timestamp  = x,
                y_timestamp  = y,
                pred_len     = KRONOS_FORECAST_BARS,   # 3
                T            = KRONOS_TEMPERATURE,      # 1.0
                top_p        = KRONOS_TOP_P,            # 0.9
                sample_count = 3,                       # matches original
                verbose      = False,                   # matches original
            )
            print(f"[KRONOS] Prediction output:\n{pred}")
            # ── Extract return (matches original) ─────────────
            # Original: value = float(pred['close'].iloc[-1]) /
            #                   float(df['close'].iloc[-1]) - 1
            predicted_close = float(pred['close'].iloc[-1])
            move_pct = predicted_close / float(df['close'].iloc[-1]) - 1
            # ── Outlier / invalid check (matches original) ────
            # Original: if not math.isfinite(value) or abs(value)>.05:
            #               raise RuntimeError('Kronos invalid/outlier forecast')
            import math
            if not math.isfinite(move_pct) or abs(move_pct) > 0.05:
                print(
                    f"[KRONOS] ❌ Invalid/outlier forecast: "
                    f"{move_pct:+.4%} — SKIP"
                )
                return self._skip(last_close)
            # ── Signal mapping ────────────────────────────────
            # Your confirmed override: threshold = 0.20%
            # (Original uses 0.10% / abs(f)<0.001 for no-signal)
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

    Candle fetching matches original nifty_options_bot.py exactly:
      - Uses /v3/ historical-candle endpoint (not v2)
      - Fetches 5-min candles directly (no 1-min aggregation)
      - History: past 18 calendar days via v3 historical endpoint
      - Intraday: today's bars via v3 intraday endpoint
      - Merges both, deduplicates by timestamp, sorts oldest→newest
      - Filters: only bars where bar_time + 5min <= now (completed)
      - Takes last 256 → passes to Kronos
    """
    def __init__(self, access_token: str):
        self.access_token       = access_token
        self.headers            = {
            "Authorization" : f"Bearer {access_token}",
            "Accept"        : "application/json"
        }
        self._candle_cache      = []
        self._last_candle_fetch = None

    def _parse_ts(self, s):
        """Parse ISO timestamp string to IST-aware datetime."""
        return datetime.fromisoformat(s).astimezone(IST)

    def get_nifty_candles(self) -> list:
        """
        Fetch NIFTY 5-min candles — 18-day history + today intraday.

        Matches original nifty_options_bot.py candles() + forecast():

        STEP 1 — Historical (past 18 calendar days):
          Endpoint: GET /v3/historical-candle/{key}/minutes/5/{end}/{start}
          end   = yesterday (t.date() - 1 day)
          start = 18 days ago (t.date() - 18 days)
          Returns ~252 completed 5-min bars across ~4 trading days
          → This alone gives Kronos enough bars from day one

        STEP 2 — Today's intraday:
          Endpoint: GET /v3/historical-candle/intraday/{key}/minutes/5
          Returns today's 5-min bars so far

        STEP 3 — Merge exactly as original:
          rows = {b[0]:b for b in history+intraday
                  if parse(b[0])+timedelta(minutes=5)<=now}
          bars = [rows[k] for k in sorted(rows)][-256:]

        STEP 4 — Return up to 256 completed bars oldest→newest

        ✅ Cache: 55 seconds
        ✅ v3 API (original uses v3 for all candle endpoints)
        ✅ 5-min candles directly (no 1-min aggregation)
        ✅ URL-encoded instrument key
        """
        now_ist = datetime.now(IST)

        # ── Return fresh cache if still valid ─────────────────
        if (
            self._last_candle_fetch and
            (now_ist - self._last_candle_fetch).seconds < 55
        ):
            return self._candle_cache

        encoded_key = quote(NIFTY_SPOT_KEY, safe="")
        all_bars    = {}  # timestamp → bar (dedup by timestamp)

        # ──────────────────────────────────────────────────────
        # STEP 1: Historical 5-min candles — past 18 calendar days
        # Original:
        #   end   = (t.date() - timedelta(days=1)).isoformat()
        #   start = (t.date() - timedelta(days=18)).isoformat()
        #   path  = f'/v3/historical-candle/{encoded}/minutes/5/{end}/{start}'
        # ──────────────────────────────────────────────────────
        try:
            end_date   = (now_ist.date() - timedelta(days=1)).isoformat()
            start_date = (now_ist.date() - timedelta(days=18)).isoformat()
            hist_url   = (
                f"{UPSTOX_V3_URL}/historical-candle/"
                f"{encoded_key}/minutes/5/{end_date}/{start_date}"
            )
            resp = requests.get(
                hist_url, headers=self.headers, timeout=15
            )
            if resp.status_code == 200:
                body = resp.json()
                if body.get("status") == "success":
                    hist_bars = body["data"]["candles"]
                    for b in hist_bars:
                        all_bars[b[0]] = b
                    print(
                        f"[DATA] ✅ Historical 5min: "
                        f"{len(hist_bars)} bars "
                        f"({start_date} → {end_date})"
                    )
                else:
                    print(
                        f"[DATA] ⚠️ Historical response not success: "
                        f"{body.get('status')}"
                    )
            else:
                print(
                    f"[DATA] ⚠️ Historical fetch: "
                    f"HTTP {resp.status_code} | "
                    f"{resp.text[:150]}"
                )
        except Exception as e:
            print(f"[DATA] ⚠️ Historical fetch error: {e}")

        # ──────────────────────────────────────────────────────
        # STEP 2: Today's intraday 5-min candles
        # Original:
        #   path = f'/v3/historical-candle/intraday/{encoded}/minutes/5'
        # ──────────────────────────────────────────────────────
        try:
            intraday_url = (
                f"{UPSTOX_V3_URL}/historical-candle/"
                f"intraday/{encoded_key}/minutes/5"
            )
            resp = requests.get(
                intraday_url, headers=self.headers, timeout=10
            )
            if resp.status_code == 200:
                body = resp.json()
                if body.get("status") == "success":
                    intraday_bars = body["data"]["candles"]
                    for b in intraday_bars:
                        all_bars[b[0]] = b
                    print(
                        f"[DATA] ✅ Intraday 5min: "
                        f"{len(intraday_bars)} bars today"
                    )
                else:
                    print(
                        f"[DATA] ⚠️ Intraday response not success: "
                        f"{body.get('status')}"
                    )
            else:
                print(
                    f"[DATA] ⚠️ Intraday fetch: "
                    f"HTTP {resp.status_code} | "
                    f"{resp.text[:150]}"
                )
        except Exception as e:
            print(f"[DATA] ⚠️ Intraday fetch error: {e}")

        if not all_bars:
            print("[DATA] ❌ Zero 5-min bars from both sources")
            return self._candle_cache

        # ──────────────────────────────────────────────────────
        # STEP 3: Filter completed bars + sort + take last 256
        # Matches original exactly:
        #   rows = {b[0]:b for b in history+intraday
        #           if parse(b[0])+timedelta(minutes=5)<=t}
        #   bars = [rows[k] for k in sorted(rows)][-256:]
        # ──────────────────────────────────────────────────────
        completed = {}
        for ts_str, b in all_bars.items():
            try:
                bar_time = self._parse_ts(ts_str)
                if bar_time + timedelta(minutes=5) <= now_ist:
                    completed[ts_str] = b
            except Exception:
                pass  # skip unparseable timestamps

        # Sort by timestamp string (ISO strings sort lexicographically)
        # Take last 256 — matches original [-256:]
        sorted_bars = [
            completed[k]
            for k in sorted(completed)
        ][-KRONOS_CONTEXT_BARS:]  # [-256:]

        # ── Cache and log ──────────────────────────────────────
        self._candle_cache      = sorted_bars
        self._last_candle_fetch = now_ist

        if sorted_bars:
            latest    = sorted_bars[-1]
            n         = len(sorted_bars)
            kronos_ok = (
                "✅ KRONOS CAN FIRE"
                if n >= KRONOS_MIN_CONTEXT
                else f"❌ NEED {KRONOS_MIN_CONTEXT - n} MORE BARS"
            )
            print(
                f"[DATA] ✅ {n} x5min candles "
                f"(merged history+intraday) | "
                f"Latest close: ₹{float(latest[4]):,.2f} | "
                f"{kronos_ok}"
            )
        else:
            print("[DATA] ⚠️ No completed 5-min bars after filtering")

        return sorted_bars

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

        # Fetch candles — v3, 18-day history + intraday, 5-min
        candles = self.data_feed.get_nifty_candles()
        if not candles:
            print("[MAIN] ❌ No candle data — skipping cycle")
            return False

        # Track market open price (close of first candle)
        if self.nifty_open == 0.0:
            self.nifty_open = float(candles[0][4])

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
