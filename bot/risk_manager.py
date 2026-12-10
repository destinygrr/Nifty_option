# ============================================================
# bot/risk_manager.py
# SL / T1 / T2 / TRAILING SL / KILL SWITCH ENGINE
# ✅ FIXED: Import prefix changed to bot.config / bot.telegram_alerts
# Connects correctly to: paper_trader.py, main_engine.py
# ============================================================
from bot.config import (
    TARGET_1_PCT, TARGET_2_PCT,
    STOP_LOSS_PCT, PROFIT_LOCK_AMOUNT,
    MAX_LOSS_PER_TRADE, MAX_LOSS_PER_DAY,
    CAPITAL_KILL_SWITCH, INDEX_LOT_SIZE,
    MAX_TRADES_PER_DAY, MAX_OPEN_POSITIONS,
    BROKERAGE_PER_TRADE, STT_PCT,
    EXCHANGE_CHARGE_PCT, GST_PCT,
    STAMP_DUTY_PCT, SLIPPAGE_PER_LEG
)
from bot.telegram_alerts import (
    alert_profit_locked,
    alert_trail_sl_updated,
    alert_kill_switch
)

class TradePosition:
    """
    Tracks a single open options trade position.
    Manages SL / T1 / T2 / trailing SL logic.
    Called every 60 seconds from main_engine.py
    """
    def __init__(
        self,
        strike        : int,
        direction     : str,
        entry_price   : float,
        spot_at_entry : float,
        lot_size      : int = INDEX_LOT_SIZE
    ):
        self.strike          = strike
        self.direction       = direction
        self.entry_price     = entry_price
        self.spot_at_entry   = spot_at_entry
        self.lot_size        = lot_size
        self.qty             = lot_size  # 65 units

        # ── Price levels ──────────────────────────────────────
        self.t1_price        = round(
            entry_price * (1 + TARGET_1_PCT), 2
        )
        self.t2_price        = round(
            entry_price * (1 + TARGET_2_PCT), 2
        )
        self.sl_price        = round(
            entry_price * (1 - STOP_LOSS_PCT), 2
        )
        self.initial_sl      = self.sl_price

        # ── State flags ───────────────────────────────────────
        self.t1_hit          = False
        self.profit_locked   = False
        self.trailing_active = False
        self.is_open         = True

        # ── Tracking ──────────────────────────────────────────
        self.highest_price   = entry_price
        self.current_price   = entry_price

        print(f"[POSITION] ✅ New: {strike} {direction}")
        print(f"           Entry ₹{entry_price} | "
              f"T1 ₹{self.t1_price} | "
              f"T2 ₹{self.t2_price} | "
              f"SL ₹{self.sl_price}")

    def calculate_costs(
        self,
        entry : float,
        exit  : float
    ) -> dict:
        """
        All Indian market transaction costs:
        Brokerage + STT + Exchange + GST + Stamp + Slippage
        """
        buy_val   = entry * self.qty
        sell_val  = exit  * self.qty
        brokerage = BROKERAGE_PER_TRADE
        stt       = sell_val * (STT_PCT / 100)
        exchange  = (buy_val + sell_val) * (EXCHANGE_CHARGE_PCT / 100)
        gst       = (brokerage + exchange) * GST_PCT
        stamp     = buy_val * (STAMP_DUTY_PCT / 100)
        slippage  = SLIPPAGE_PER_LEG * self.qty * 2
        total = brokerage + stt + exchange + gst + stamp + slippage
        return {
            "brokerage" : round(brokerage, 2),
            "stt"       : round(stt,       2),
            "exchange"  : round(exchange,  2),
            "gst"       : round(gst,       2),
            "stamp"     : round(stamp,     2),
            "slippage"  : round(slippage,  2),
            "total"     : round(total,     2)
        }

    def calculate_pnl(self, exit_price: float) -> dict:
        """Gross and net P&L for given exit price"""
        gross_pnl = (exit_price - self.entry_price) * self.qty
        costs     = self.calculate_costs(self.entry_price, exit_price)
        net_pnl   = gross_pnl - costs["total"]
        return {
            "gross_pnl" : round(gross_pnl, 2),
            "net_pnl"   : round(net_pnl,   2),
            "costs"     : costs
        }

    def update(
        self,
        current_price : float,
        spot_price    : float
    ) -> dict:
        """
        Called every 60 seconds from main_engine.py
        Returns action dict:
        {
          "action"     : "HOLD|T1|T2|SL|TRAIL_UPDATED",
          "exit_price" : float | None,
          "pnl"        : dict  | None,
          "sl_type"    : str
        }
        """
        self.current_price = current_price

        # Track highest price for trailing
        if current_price > self.highest_price:
            self.highest_price = current_price

        pnl_now = self.calculate_pnl(current_price)

        # ── PROFIT LOCK ───────────────────────────────────────
        if (
            not self.profit_locked and
            pnl_now["net_pnl"] >= PROFIT_LOCK_AMOUNT
        ):
            old_sl               = self.sl_price
            self.sl_price        = self.entry_price
            self.profit_locked   = True
            self.trailing_active = True
            print(f"[RISK] 🔒 Profit locked! "
                  f"SL ₹{old_sl} → ₹{self.entry_price}")
            alert_profit_locked(
                strike         = self.strike,
                direction      = self.direction,
                entry_price    = self.entry_price,
                current_price  = current_price,
                unrealised_net = pnl_now["net_pnl"],
                old_sl         = old_sl,
                new_sl         = self.sl_price,
                t2_price       = self.t2_price
            )

        # ── TRAILING SL UPDATE ────────────────────────────────
        if self.trailing_active:
            trail_sl = round(
                current_price * (1 - STOP_LOSS_PCT * 0.5), 2
            )
            if trail_sl > self.sl_price:
                old_sl        = self.sl_price
                self.sl_price = trail_sl
                alert_trail_sl_updated(
                    strike        = self.strike,
                    direction     = self.direction,
                    current_price = current_price,
                    old_sl        = old_sl,
                    new_sl        = self.sl_price,
                    unrealised    = pnl_now["net_pnl"]
                )
                return {
                    "action"     : "TRAIL_UPDATED",
                    "exit_price" : None,
                    "pnl"        : None,
                    "sl_type"    : "TRAILING SL"
                }

        # ── T2 CHECK ─────────────────────────────────────────
        if current_price >= self.t2_price:
            pnl          = self.calculate_pnl(self.t2_price)
            self.is_open = False
            print(f"[RISK] 🏆 T2 hit ₹{self.t2_price}")
            return {
                "action"     : "T2",
                "exit_price" : self.t2_price,
                "pnl"        : pnl,
                "sl_type"    : "TARGET 2"
            }

        # ── T1 CHECK ─────────────────────────────────────────
        if not self.t1_hit and current_price >= self.t1_price:
            self.t1_hit = True
            print(f"[RISK] 🎯 T1 hit ₹{self.t1_price}")
            return {
                "action"     : "T1",
                "exit_price" : None,
                "pnl"        : pnl_now,
                "sl_type"    : None
            }

        # ── SL CHECK ─────────────────────────────────────────
        if current_price <= self.sl_price:
            sl_type = (
                "TRAILING SL"
                if self.trailing_active
                else "INITIAL SL (-20%)"
            )
            pnl          = self.calculate_pnl(self.sl_price)
            self.is_open = False
            print(f"[RISK] 🔴 SL hit ₹{self.sl_price} ({sl_type})")
            return {
                "action"     : "SL",
                "exit_price" : self.sl_price,
                "pnl"        : pnl,
                "sl_type"    : sl_type
            }

        # ── HOLD ─────────────────────────────────────────────
        return {
            "action"     : "HOLD",
            "exit_price" : None,
            "pnl"        : None,
            "sl_type"    : None
        }

    def force_exit(self, current_price: float) -> dict:
        """Force exit at 3:15 PM IST square-off"""
        pnl          = self.calculate_pnl(current_price)
        self.is_open = False
        print(f"[RISK] ⏰ Force exit ₹{current_price}")
        return {
            "action"     : "SQUARE_OFF",
            "exit_price" : current_price,
            "pnl"        : pnl,
            "sl_type"    : "15:15 SQUARE-OFF"
        }


class RiskManager:
    """
    Daily risk manager:
    Tracks P&L, enforces rules, fires kill switch.
    """
    def __init__(self, capital: float):
        self.capital               = capital
        self.opening_capital       = capital
        self.daily_pnl             = 0.0
        self.trades_today          = 0
        self.trade_history         = []
        self.kill_switch_on        = False
        self.open_position         = None
        # ✅ Tracks last trade close time for cooldown
        self.last_trade_close_time = None

    def can_trade(self) -> tuple:
        """
        Returns (bool, reason_str)
        All checks before allowing a new trade
        """
        if self.kill_switch_on:
            return False, "DAILY LOSS LIMIT REACHED"
        if self.trades_today >= MAX_TRADES_PER_DAY:
            return False, f"MAX {MAX_TRADES_PER_DAY} TRADES REACHED"
        if self.capital <= CAPITAL_KILL_SWITCH:
            return False, f"CAPITAL ≤ ₹{CAPITAL_KILL_SWITCH:,.0f}"
        if self.open_position and self.open_position.is_open:
            return False, "POSITION ALREADY OPEN"
        return True, "OK"

    def can_afford(self, premium: float) -> tuple:
        """Check affordability — premium × 65 vs capital"""
        required   = premium * INDEX_LOT_SIZE
        affordable = required <= self.capital
        shortfall  = max(0.0, required - self.capital)
        return affordable, required, shortfall

    def register_trade(self, position: TradePosition):
        """Register new open position"""
        self.trades_today += 1
        self.open_position = position
        print(f"[RISK] Trade #{self.trades_today} registered")

    def close_trade(
        self,
        exit_result  : dict,
        spot_at_exit : float
    ):
        """
        Close trade, update capital + daily P&L.
        Check kill switch after close.
        Records close time for cooldown.
        """
        if not self.open_position:
            return

        from datetime import datetime
        from bot.config import IST          # ✅ FIXED: bot.config prefix

        pos     = self.open_position
        pnl     = exit_result["pnl"]
        net_pnl = pnl["net_pnl"]

        self.capital   += net_pnl
        self.daily_pnl += net_pnl

        self.trade_history.append({
            "trade_no"  : self.trades_today,
            "strike"    : pos.strike,
            "direction" : pos.direction,
            "entry"     : pos.entry_price,
            "exit"      : exit_result["exit_price"],
            "net_pnl"   : net_pnl,
            "reason"    : exit_result["action"]
        })

        # ✅ Record close time for cooldown
        self.last_trade_close_time = datetime.now(IST)
        self.open_position         = None

        # Kill switch check
        if (
            abs(self.daily_pnl) >= MAX_LOSS_PER_DAY and
            self.daily_pnl < 0
        ):
            self.kill_switch_on = True
            print(f"[RISK] 🚨 KILL SWITCH — "
                  f"Loss ₹{abs(self.daily_pnl):,.2f}")
            alert_kill_switch(
                daily_pnl     = self.daily_pnl,
                trade_history = self.trade_history,
                capital       = self.capital
            )

        print(f"[RISK] Closed. Net P&L: ₹{net_pnl:,.2f} | "
              f"Capital: ₹{self.capital:,.2f}")

    @property
    def daily_loss_pct(self) -> float:
        """Daily loss as % of kill switch limit"""
        if self.daily_pnl >= 0:
            return 0.0
        return (abs(self.daily_pnl) / MAX_LOSS_PER_DAY) * 100
