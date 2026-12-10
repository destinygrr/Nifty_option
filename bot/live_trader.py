# ============================================================
# bot/live_trader.py
# LIVE TRADING ENGINE — UPSTOX API
# ✅ FIXED: Import prefix changed to bot.config
# 4-GATE SAFETY — OFF BY DEFAULT (PAPER_MODE=True)
# ============================================================
import os
import requests
from datetime import datetime
from bot.config import (
    IST, UPSTOX_BASE_URL,
    UPSTOX_API_KEY, UPSTOX_ACCESS_TOKEN,
    INDEX_LOT_SIZE, MAX_LOSS_PER_DAY,
    PAPER_MODE
)

class LiveTrader:
    """
    Live Upstox order placement.
    ALL 4 gates must pass before any real order is placed.
    GATE 1: PAPER_MODE = False in config.py (via env var)
    GATE 2: --live flag on command line
    GATE 3: Type "I CONFIRM LIVE TRADING" at prompt
    GATE 4: LIVE_TRADING=true in GitHub Secret env var
    If ANY gate fails → stays in paper mode.
    """
    def __init__(self):
        self.live_enabled  = False
        self.access_token  = UPSTOX_ACCESS_TOKEN
        self.daily_loss    = 0.0
        self.orders_placed = 0

    def check_all_gates(self, cli_live_flag: bool) -> bool:
        """
        Verify all 4 safety gates.
        Returns True only if ALL pass.
        """
        print("\n[LIVE] 🔐 Checking 4 safety gates...")

        # GATE 1
        if PAPER_MODE:
            print("[LIVE] ❌ GATE 1: PAPER_MODE=True (env var)")
            return False
        print("[LIVE] ✅ GATE 1: PAPER_MODE=False")

        # GATE 2
        if not cli_live_flag:
            print("[LIVE] ❌ GATE 2: --live flag missing")
            return False
        print("[LIVE] ✅ GATE 2: --live flag present")

        # GATE 3
        confirm = input(
            "\n[LIVE] ⚠️  TYPE EXACTLY:\n"
            "        → I CONFIRM LIVE TRADING\n"
            "        Input: "
        )
        if confirm.strip() != "I CONFIRM LIVE TRADING":
            print("[LIVE] ❌ GATE 3: Confirmation failed")
            return False
        print("[LIVE] ✅ GATE 3: Confirmed")

        # GATE 4
        env_live = os.getenv("LIVE_TRADING", "false").lower()
        if env_live != "true":
            print("[LIVE] ❌ GATE 4: LIVE_TRADING!=true in env")
            return False
        print("[LIVE] ✅ GATE 4: LIVE_TRADING=true")

        print("[LIVE] 🔴 ALL GATES PASSED — LIVE MODE ACTIVE")
        self.live_enabled = True
        return True

    def _get_headers(self) -> dict:
        token = (
            os.getenv("UPSTOX_ACCESS_TOKEN") or
            self.access_token
        )
        return {
            "Authorization" : f"Bearer {token}",
            "Content-Type"  : "application/json",
            "Accept"        : "application/json"
        }

    def get_atm_strike(
        self,
        spot_price : float,
        step       : int = 50
    ) -> int:
        """NIFTY ATM strike — nearest multiple of 50"""
        return round(spot_price / step) * step

    def get_ltp(self, instrument_key: str) -> float:
        """Fetch LTP from Upstox"""
        url    = f"{UPSTOX_BASE_URL}/market-quote/ltp"
        params = {"instrument_key": instrument_key}
        try:
            resp = requests.get(
                url,
                headers = self._get_headers(),
                params  = params,
                timeout = 5
            )
            if resp.status_code == 200:
                data = resp.json()
                return float(
                    data["data"][instrument_key]["last_price"]
                )
        except Exception as e:
            print(f"[LIVE] ❌ LTP error: {e}")
        return 0.0

    def place_buy_order(
        self,
        instrument_key : str,
        qty            : int = INDEX_LOT_SIZE
    ) -> dict:
        """
        MIS MARKET BUY via Upstox.
        Only executes if live_enabled = True.
        """
        if not self.live_enabled:
            print("[LIVE] ⚠️ Not live — BUY not placed (paper)")
            return {"status": "PAPER", "order_id": None}

        url     = f"{UPSTOX_BASE_URL}/order/place"
        payload = {
            "quantity"          : qty,
            "product"           : "I",        # MIS (Intraday)
            "validity"          : "DAY",
            "price"             : 0,           # Market order
            "tag"               : "KRONOS_BOT",
            "instrument_token"  : instrument_key,
            "order_type"        : "MARKET",
            "transaction_type"  : "BUY",
            "disclosed_quantity": 0,
            "trigger_price"     : 0,
            "is_amo"            : False
        }
        try:
            resp = requests.post(
                url,
                headers = self._get_headers(),
                json    = payload,
                timeout = 10
            )
            if resp.status_code == 200:
                data     = resp.json()
                order_id = data["data"]["order_id"]
                print(f"[LIVE] ✅ BUY placed: {order_id}")
                self.orders_placed += 1
                return {
                    "status"   : "SUCCESS",
                    "order_id" : order_id
                }
            else:
                print(f"[LIVE] ❌ BUY failed: {resp.text}")
                return {"status": "FAILED", "order_id": None}
        except Exception as e:
            print(f"[LIVE] ❌ Exception: {e}")
            return {
                "status"   : "ERROR",
                "order_id" : None,
                "error"    : str(e)
            }

    def place_sell_order(
        self,
        instrument_key : str,
        qty            : int = INDEX_LOT_SIZE
    ) -> dict:
        """MIS MARKET SELL — exit position"""
        if not self.live_enabled:
            print("[LIVE] ⚠️ Not live — SELL not placed (paper)")
            return {"status": "PAPER", "order_id": None}

        url     = f"{UPSTOX_BASE_URL}/order/place"
        payload = {
            "quantity"          : qty,
            "product"           : "I",
            "validity"          : "DAY",
            "price"             : 0,
            "tag"               : "KRONOS_EXIT",
            "instrument_token"  : instrument_key,
            "order_type"        : "MARKET",
            "transaction_type"  : "SELL",
            "disclosed_quantity": 0,
            "trigger_price"     : 0,
            "is_amo"            : False
        }
        try:
            resp = requests.post(
                url,
                headers = self._get_headers(),
                json    = payload,
                timeout = 10
            )
            if resp.status_code == 200:
                data     = resp.json()
                order_id = data["data"]["order_id"]
                print(f"[LIVE] ✅ SELL placed: {order_id}")
                return {
                    "status"   : "SUCCESS",
                    "order_id" : order_id
                }
            else:
                print(f"[LIVE] ❌ SELL failed: {resp.text}")
                return {"status": "FAILED", "order_id": None}
        except Exception as e:
            print(f"[LIVE] ❌ Exception: {e}")
            return {
                "status"   : "ERROR",
                "order_id" : None
            }

    def get_positions(self) -> list:
        """Fetch current intraday positions from Upstox"""
        url = (
            f"{UPSTOX_BASE_URL}/"
            f"portfolio/short-term-positions"
        )
        try:
            resp = requests.get(
                url,
                headers = self._get_headers(),
                timeout = 5
            )
            if resp.status_code == 200:
                return resp.json().get("data", [])
        except Exception as e:
            print(f"[LIVE] ❌ Positions error: {e}")
        return []

    def square_off_all(self):
        """Force close ALL open positions at 3:15 PM IST"""
        print("[LIVE] ⏰ Emergency square-off...")
        positions = self.get_positions()
        if not positions:
            print("[LIVE] No open positions found")
            return
        for pos in positions:
            if pos.get("quantity", 0) > 0:
                inst = pos.get("instrument_token")
                qty  = abs(pos.get("quantity", 0))
                self.place_sell_order(inst, qty)
                print(f"[LIVE] Squared off: {inst} | {qty}")

    def on_kronos_signal(
        self,
        signal        : str,
        forecast_move : float,
        atm_strike    : int,
        direction     : str,
        premium_ltp   : float,
        spot_price    : float,
        expiry_str    : str
    ):
        """
        Called from main_engine.py in live mode.
        Builds instrument key and places BUY order.
        Only executes if all 4 gates passed.
        """
        if not self.live_enabled:
            print("[LIVE] ⚠️ Live not enabled — skipping order")
            return

        # Build Upstox instrument key
        # Format: NFO_OPT|NIFTY{YYMMDD}{STRIKE}{CE/PE}
        try:
            from datetime import datetime
            exp_dt   = datetime.strptime(expiry_str, "%d-%b-%Y")
            exp_code = exp_dt.strftime("%y%m%d")
        except Exception:
            exp_code = expiry_str.replace("-", "")

        inst_key = (
            f"NFO_OPT|NIFTY{exp_code}"
            f"{atm_strike}{direction}"
        )
        print(
            f"[LIVE] 🔴 Placing BUY: {inst_key} | "
            f"₹{premium_ltp:.2f} | "
            f"Spot ₹{spot_price:,.2f}"
        )
        result = self.place_buy_order(inst_key, INDEX_LOT_SIZE)
        print(f"[LIVE] Order result: {result}")
