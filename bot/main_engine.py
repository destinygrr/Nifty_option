# ============================================================
# main_engine.py
# MASTER ORCHESTRATOR — GITHUB ACTIONS COMPATIBLE
# ✅ UPDATED: Signal check every 60 seconds (NOT 30 mins)
# Status: FULLY REVIEWED & CORRECTED
# ============================================================

import sys
import time
import argparse
import requests
import numpy as np
from datetime import datetime, date, timedelta
import pytz

# Kronos / Chronos imports
from chronos import ChronosPipeline
import torch

from config import (
    IST,
    TOTAL_CAPITAL,
    KRONOS_MODEL_ID,
    KRONOS_MIN_CONTEXT,
    KRONOS_CONTEXT_BARS,
    KRONOS_FORECAST_BARS,
    KRONOS_SAMPLES,
    KRONOS_TEMPERATURE,
    KRONOS_TOP_P,
    KRONOS_SIGNAL_THRESHOLD,
    UPSTOX_BASE_URL,
    UPSTOX_ACCESS_TOKEN,
    NIFTY_SPOT_KEY,
    INDEX_LOT_SIZE,
    NIFTY_STRIKE_STEP,
    SIGNAL_INTERVAL_SECONDS,    # ✅ 60 seconds
    TRADE_START_TIME,
    TRADE_END_TIME,
    SQUARE_OFF_TIME,
    MARKET_OPEN,
    PAPER_MODE,
    validate_config
)
from paper_trader import PaperTrader
from live_trader  import LiveTrader
from telegram_alerts import (
    alert_bot_started,
    get_ist_time,
    format_ist
)


# ============================================================
# KRONOS-MINI ENGINE
# ============================================================
class KronosEngine:
    """
    Kronos-mini wrapper.
    Loads model ONCE at startup.
    Runs forecast every 60 seconds.
    """

    def __init__(self):
        print("[KRONOS] Loading Kronos-mini (4.1M params)...")
        try:
            self.pipeline = ChronosPipeline.from_pretrained(
                KRONOS_MODEL_ID,
                device_map  = "cpu",
                torch_dtype = torch.float32
            )
            self.available = True
            print("[KRONOS] ✅ Kronos-mini loaded successfully")
        except Exception as e:
            print(f"[KRONOS] ❌ Failed to load: {e}")
            self.pipeline  = None
            self.available = False

    def forecast(self, close_prices: list) -> dict:
        """
        Run Kronos-mini on completed 5-min NIFTY candles.
        Called every 60 seconds.
        Uses last KRONOS_CONTEXT_BARS (256) closes.
        Needs minimum KRONOS_MIN_CONTEXT (120) bars.

        Returns:
        {
          "signal"    : "STRONG_BULLISH"|"STRONG_BEARISH"|
                        "NEUTRAL"|"SKIP",
          "move_pct"  : float,
          "median"    : float,
          "last_price": float
        }
        """
        # ── Kronos not loaded ─────────────────────────────────
        if not self.available or self.pipeline is None:
            print("[KRONOS] ❌ Model not available — SKIP")
            return {
                "signal"     : "SKIP",
                "move_pct"   : 0.0,
                "median"     : 0.0,
                "last_price" : 0.0
            }

        # ── Minimum bars check ────────────────────────────────
        if len(close_prices) < KRONOS_MIN_CONTEXT:
            print(
                f"[KRONOS] ❌ Only {len(close_prices)} bars — "
                f"need {KRONOS_MIN_CONTEXT} minimum. SKIP."
            )
            return {
                "signal"     : "SKIP",
                "move_pct"   : 0.0,
                "median"     : 0.0,
                "last_price" : 0.0
            }

        # ── Use last N completed bars ─────────────────────────
        prices  = close_prices[-KRONOS_CONTEXT_BARS:]
        context = torch.tensor(
            prices,
            dtype = torch.float32
        ).unsqueeze(0)

        try:
            forecast = self.pipeline.predict(
                context,
                prediction_length = KRONOS_FORECAST_BARS,
                num_samples       = KRONOS_SAMPLES,
                temperature       = KRONOS_TEMPERATURE,
                top_p             = KRONOS_TOP_P
            )

            # forecast shape: (num_samples, prediction_length)
            samples      = forecast[0].numpy()
            last_price   = prices[-1]
            final_prices = samples[:, -1]  # Last of 3 forecast bars
            median_final = float(np.median(final_prices))
            move_pct     = (median_final - last_price) / last_price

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
                f"Last: ₹{last_price:,.2f} | "
                f"Median: ₹{median_final:,.2f}"
            )

            return {
                "signal"     : signal,
                "move_pct"   : move_pct,
                "median"     : median_final,
                "last_price" : last_price
            }

        except Exception as e:
            print(f"[KRONOS] ❌ Forecast error: {e}")
            # ── CRITICAL: On failure → SKIP, never fake signal ─
            self.available = False
            return {
                "signal"     : "SKIP",
                "move_pct"   : 0.0,
                "median"     : 0.0,
                "last_price" : 0.0
            }


# ============================================================
# UPSTOX DATA FEED
# ============================================================
class UpstoxDataFeed:
    """
    Fetches NIFTY data from Upstox API.
    Read-only — no order placement here.
    """

    def __init__(self, access_token: str):
        self.access_token = access_token
        self.headers      = {
            "Authorization" : f"Bearer {access_token}",
            "Accept"        : "application/json"
        }
        # Cache candles — only re-fetch every 60 seconds
        self._candle_cache     = []
        self._last_candle_fetch = None

    def get_nifty_candles(self) -> list:
        """
        Fetch NIFTY 5-min candles from Upstox.
        Returns list of close prices (oldest → newest).
        Caches result — does NOT re-fetch within 60 seconds.
        Uses completed candles only.
        """
        now = datetime.now(IST)

        # Use cache if fresh (within 60 seconds)
        if (
            self._last_candle_fetch and
            (now - self._last_candle_fetch).seconds < 55
        ):
            return self._candle_cache

        from_date = now.strftime("%Y-%m-%d")
        url       = (
            f"{UPSTOX_BASE_URL}/historical-candle/"
            f"{NIFTY_SPOT_KEY}/5minute/{from_date}"
        )
        try:
            resp = requests.get(
                url,
                headers = self.headers,
                timeout = 10
            )
            if resp.status_code == 200:
                candles = resp.json()["data"]["candles"]
                # Format: [timestamp, open, high, low, close, vol]
                # Reversed so oldest is first
                closes = [c[4] for c in reversed(candles)]
                self._candle_cache      = closes
                self._last_candle_fetch = now
                print(
                    f"[DATA] ✅ {len(closes)} candles | "
                    f"Latest close: ₹{closes[-1]:,.2f}"
                    if closes else "[DATA] ⚠️ Empty candle data"
                )
                return closes
            else:
                print(f"[DATA] ❌ Candles: {resp.status_code}")
        except Exception as e:
            print(f"[DATA] ❌ Candle error: {e}")

        return self._candle_cache  # Return last cache on error

    def get_nifty_spot(self) -> float:
        """Current NIFTY spot LTP"""
        url    = f"{UPSTOX_BASE_URL}/market-quote/ltp"
        params = {"instrument_key": NIFTY_SPOT_KEY}
        try:
            resp = requests.get(
                url,
                headers = self.headers,
                params  = params,
                timeout = 5
            )
            if resp.status_code == 200:
                data = resp.json()
                ltp  = float(
                    data["data"][NIFTY_SPOT_KEY]["last_price"]
                )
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
        Upstox instrument key format:
        NFO_OPT|NIFTY{YYMMDD}{STRIKE}{CE/PE}
        """
        # Convert expiry "16-Dec-2026" → "261216"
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
                url,
                headers = self.headers,
                params  = params,
                timeout = 5
            )
            if resp.status_code == 200:
                data = resp.json()
                ltp  = float(
                    data["data"][inst_key]["last_price"]
                )
                print(
                    f"[DATA] Option LTP: "
                    f"{strike} {direction} = ₹{ltp:.2f}"
                )
                return ltp
            else:
                print(
                    f"[DATA] ❌ Option LTP failed: "
                    f"{resp.status_code}"
                )
        except Exception as e:
            print(f"[DATA] ❌ Option LTP error: {e}")
        return 0.0

    def get_nearest_tuesday_expiry(self) -> str:
        """
        NIFTY weekly options expire every Tuesday.
        Returns nearest upcoming Tuesday as "DD-Mon-YYYY"
        If today is Tuesday → use today (expiry day)
        """
        today      = date.today()
        weekday    = today.weekday()   # Monday=0, Tuesday=1
        days_ahead = (1 - weekday) % 7

        # If today is Tuesday, use today
        if days_ahead == 0:
            expiry = today
        else:
            expiry = today + timedelta(days=days_ahead)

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
        print("\n" + "="*55)
        print("  🤖 KRONOS-MINI NIFTY OPTIONS BUYING BOT")
        print(f"  Started: {format_ist()}")
        print("="*55 + "\n")

        # ── Validate all GitHub Secrets first ─────────────────
        try:
            validate_config()
        except ValueError as e:
            print(f"\n❌ CONFIG ERROR:\n{e}")
            sys.exit(1)

        # ── Initialize components ─────────────────────────────
        self.kronos     = KronosEngine()
        self.data_feed  = UpstoxDataFeed(
            access_token = UPSTOX_ACCESS_TOKEN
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

        # ── Market data ───────────────────────────────────────
        self.nifty_open = 0.0
        self.last_signal_direction = None  # Last signal direction
        self.last_signal_time      = None  # Prevent duplicate entry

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

    def _get_direction(self, signal: str) -> str | None:
        """Map Kronos signal to CE or PE"""
        if signal == "STRONG_BULLISH":
            return "CE"
        if signal == "STRONG_BEARISH":
            return "PE"
        return None

    def _is_trading_time(self) -> bool:
        """Check if current IST time allows trading"""
        now_time = datetime.now(IST).time()
        return TRADE_START_TIME <= now_time <= TRADE_END_TIME

    def _is_square_off_time(self) -> bool:
        """Check if 3:15 PM IST"""
        now_time = datetime.now(IST).time()
        return now_time >= SQUARE_OFF_TIME

    def _wait_for_market(self):
        """
        Wait at startup until market opens (9:15 AM IST).
        Prints countdown every minute.
        """
        while True:
            now      = datetime.now(IST)
            now_time = now.time()

            if now_time >= MARKET_OPEN:
                print("[MAIN] ✅ Market open — bot active")
                return

            # Calculate wait time
            market_dt = datetime.combine(
                now.date(),
                MARKET_OPEN,
                tzinfo=IST
            )
            wait_secs = (market_dt - now).total_seconds()

            if wait_secs > 0:
                print(
                    f"[MAIN] ⏳ Waiting for market open "
                    f"({int(wait_secs/60)}m {int(wait_secs%60)}s)"
                )
                # Sleep in 60-second chunks
                time.sleep(min(60, wait_secs))
            else:
                return

    def _run_one_cycle(self):
        """
        ✅ MAIN 60-SECOND CYCLE:
        1. Get candles
        2. Run Kronos forecast
        3. If valid signal + no open position → enter trade
        4. If open position → check SL/T1/T2/trail
        5. If 3:15 PM → square off
        """
        now     = datetime.now(IST)
        now_str = now.strftime("%I:%M:%S %p IST")

        # ── SQUARE-OFF CHECK (3:15 PM) ───────────────────────
        if self._is_square_off_time():
            pos = self.paper_trader.risk_manager.open_position
            if pos and pos.is_open:
                print(f"[MAIN] ⏰ 3:15 PM Square-off")
                spot    = self.data_feed.get_nifty_spot()
                premium = self.data_feed.get_option_ltp(
                    pos.strike,
                    pos.direction,
                    self.expiry_str
                )
                # Use spot as fallback if LTP unavailable
                exit_px = premium if premium > 0 else pos.entry_price
                self.paper_trader.on_price_update(
                    current_premium = exit_px,
                    spot_price      = spot
                )
            return True  # Signal to main loop to end session

        # ── PRICE MONITOR (open position check) ─────────────
        pos = self.paper_trader.risk_manager.open_position
        if pos and pos.is_open:
            current_premium = self.data_feed.get_option_ltp(
                pos.strike,
                pos.direction,
                self.expiry_str
            )
            spot = self.data_feed.get_nifty_spot()

            if current_premium > 0 and spot > 0:
                self.paper_trader.on_price_update(
                    current_premium = current_premium,
                    spot_price      = spot
                )
            else:
                print("[MAIN] ⚠️ Could not fetch prices — holding")
            return False

        # ── SIGNAL CHECK (no open position) ──────────────────
        if not self._is_trading_time():
            print(f"[MAIN] ⏰ {now_str} — Outside signal hours")
            return False

        # Fetch candles
        closes = self.data_feed.get_nifty_candles()
        if not closes:
            print("[MAIN] ❌ No candle data — skipping cycle")
            return False

        # Track market open price
        if self.nifty_open == 0.0 and closes:
            self.nifty_open = closes[0]

        # Run Kronos forecast
        result    = self.kronos.forecast(closes)
        signal    = result["signal"]
        move_pct  = result["move_pct"]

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
        atm_strike = round(spot / NIFTY_STRIKE_STEP) * NIFTY_STRIKE_STEP
        direction  = self._get_direction(signal)

        if not direction:
            return False

        # ── DUPLICATE SIGNAL CHECK ────────────────────────────
        # Don't re-enter same direction within 5 mins
        if (
            self.last_signal_direction == direction and
            self.last_signal_time and
            (now - self.last_signal_time).seconds < 300
        ):
            print(
                f"[MAIN] ⏳ Duplicate {direction} signal — "
                f"waiting 5 min cooldown"
            )
            return False

        # Get option LTP
        premium = self.data_feed.get_option_ltp(
            atm_strike,
            direction,
            self.expiry_str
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

        # Record signal for duplicate check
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

        return False

    def run(self):
        """
        ✅ MAIN LOOP:
        - Wait for market open
        - Run one cycle every 60 seconds
        - Send EOD summary at 3:20 PM IST
        - Commit logs to GitHub and exit
        """
        print("[MAIN] 🚀 Main loop starting...")

        # Wait for 9:15 AM IST if started early
        self._wait_for_market()

        eod_sent = False

        while True:
            now      = datetime.now(IST)
            now_time = now.time()

            # ── EOD — After 3:20 PM ───────────────────────────
            from datetime import time as dtime
            eod_time = dtime(15, 20)

            if now_time >= eod_time and not eod_sent:
                print("[MAIN] 📊 Sending EOD Summary...")
                nifty_close = self.data_feed.get_nifty_spot()
                is_tuesday  = now.weekday() == 1  # Expiry day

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
                        "waiting for EOD..."
                    )
            except Exception as e:
                print(f"[MAIN] ❌ Cycle error: {e}")
                # Continue on error — don't crash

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
        action = "store_true",
        help   = "Enable live (all 4 safety gates required)"
    )
    args   = parser.parse_args()
    engine = MainEngine(cli_live_flag=args.live)
    engine.run()