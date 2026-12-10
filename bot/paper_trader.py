# ============================================================
# bot/paper_trader.py
# FULL PAPER TRADING ENGINE
# ✅ FIXED: All imports updated to bot. prefix
# Called every 60 seconds from main_engine.py
# ============================================================
from datetime import datetime
from bot.config import (
    IST, TOTAL_CAPITAL, INDEX_LOT_SIZE,
    TRADE_START_TIME, SQUARE_OFF_TIME,
    MAX_TRADES_PER_DAY, POST_TRADE_COOLDOWN_SECS
)
from bot.risk_manager        import RiskManager, TradePosition
from bot.affordability_filter import AffordabilityFilter
from bot.trade_logger        import TradeLogger
from bot.telegram_alerts     import (
    alert_trade_executed,
    alert_t1_hit,
    alert_t2_hit,
    alert_sl_hit,
    alert_square_off,
    alert_insufficient_funds,
    alert_eod_summary
)

class PaperTrader:
    """
    Paper trading engine:
    - Receives Kronos signal every 60 seconds
    - Runs all checks before entering trade
    - Tracks SL / T1 / T2 / trailing SL
    - Sends all Telegram alerts in IST
    - Logs all trades to CSV
    - Sends EOD summary
    """
    def __init__(self):
        self.capital         = TOTAL_CAPITAL
        self.risk_manager    = RiskManager(TOTAL_CAPITAL)
        self.afford_filter   = AffordabilityFilter()
        self.logger          = TradeLogger()
        self.bot_start_time  = datetime.now(IST)

        # Market tracking
        self.nifty_open  = 0.0
        self.nifty_high  = 0.0
        self.nifty_low   = float("inf")
        self.nifty_close = 0.0

        # Kronos accuracy tracking
        self.signals_generated = 0
        self.signals_traded    = 0
        self.signals_skipped   = 0
        self.kronos_correct    = 0

        print(f"[PAPER] 📄 Initialized | Capital: ₹{TOTAL_CAPITAL:,.2f}")

    def is_market_open(self) -> bool:
        now_time = datetime.now(IST).time()
        return TRADE_START_TIME <= now_time < SQUARE_OFF_TIME

    def should_square_off(self) -> bool:
        now_time = datetime.now(IST).time()
        return (
            now_time.hour   == SQUARE_OFF_TIME.hour and
            now_time.minute >= SQUARE_OFF_TIME.minute
        )

    def _is_in_cooldown(self) -> bool:
        """
        Returns True if within POST_TRADE_COOLDOWN_SECS
        after last trade closed.
        Prevents re-entry on same candle.
        """
        rm = self.risk_manager
        if rm.last_trade_close_time is None:
            return False
        elapsed = (
            datetime.now(IST) - rm.last_trade_close_time
        ).total_seconds()
        in_cooldown = elapsed < POST_TRADE_COOLDOWN_SECS
        if in_cooldown:
            remaining = POST_TRADE_COOLDOWN_SECS - int(elapsed)
            print(
                f"[PAPER] ⏳ Cooldown: {remaining}s remaining "
                f"after last trade"
            )
        return in_cooldown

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
        Called every 60 seconds when Kronos generates
        a STRONG_BULLISH or STRONG_BEARISH signal.
        """
        self.signals_generated += 1
        now = datetime.now(IST)

        print(f"\n[PAPER] 📡 {signal} | "
              f"{atm_strike} {direction} | "
              f"₹{premium_ltp} | "
              f"Spot ₹{spot_price:,.2f}")

        # ── TIMING CHECK ──────────────────────────────────────
        if not self.is_market_open():
            print("[PAPER] ⏰ Outside trading hours — skip")
            self.signals_skipped += 1
            return

        # ── COOLDOWN CHECK ────────────────────────────────────
        if self._is_in_cooldown():
            self.signals_skipped += 1
            return

        # ── RISK CHECKS ───────────────────────────────────────
        can_trade, reason = self.risk_manager.can_trade()
        if not can_trade:
            print(f"[PAPER] ❌ Cannot trade: {reason}")
            self.signals_skipped += 1
            return

        # ── AFFORDABILITY CHECK ───────────────────────────────
        afford = self.afford_filter.check(
            premium_ltp,
            self.risk_manager.capital
        )
        if not afford["affordable"]:
            self.signals_skipped += 1
            alert_insufficient_funds(
                signal      = signal,
                strike      = atm_strike,
                direction   = direction,
                premium     = premium_ltp,
                required    = afford["trade_value"],
                available   = self.risk_manager.capital,
                shortfall   = afford["shortfall"],
                trades_left = (
                    MAX_TRADES_PER_DAY -
                    self.risk_manager.trades_today
                )
            )
            return

        # ── OPEN POSITION ─────────────────────────────────────
        position = TradePosition(
            strike        = atm_strike,
            direction     = direction,
            entry_price   = premium_ltp,
            spot_at_entry = spot_price
        )
        self.risk_manager.register_trade(position)
        self.signals_traded += 1

        # ── ENTRY ALERT ───────────────────────────────────────
        alert_trade_executed(
            trade_no    = self.risk_manager.trades_today,
            direction   = direction,
            strike      = atm_strike,
            expiry      = expiry_str,
            entry_price = premium_ltp,
            spot_price  = spot_price,
            t1_price    = position.t1_price,
            t2_price    = position.t2_price,
            sl_price    = position.sl_price,
            trade_value = afford["trade_value"],
            capital     = self.risk_manager.capital,
            signal_str  = signal
        )

    def on_price_update(
        self,
        current_premium : float,
        spot_price      : float
    ):
        """
        Called every 60 seconds while position is open.
        Checks SL / T1 / T2 / trailing SL / square-off.
        """
        # Update NIFTY market data
        if spot_price > self.nifty_high:
            self.nifty_high = spot_price
        if 0 < spot_price < self.nifty_low:
            self.nifty_low = spot_price
        self.nifty_close = spot_price

        pos = self.risk_manager.open_position
        if not pos or not pos.is_open:
            return

        # ── SQUARE-OFF CHECK (3:15 PM IST) ───────────────────
        if self.should_square_off():
            result = pos.force_exit(current_premium)
            self.risk_manager.close_trade(result, spot_price)
            pnl = result["pnl"]
            alert_square_off(
                strike        = pos.strike,
                direction     = pos.direction,
                entry_price   = pos.entry_price,
                exit_price    = current_premium,
                spot_at_entry = pos.spot_at_entry,
                spot_at_exit  = spot_price,
                net_pnl       = pnl["net_pnl"],
                new_capital   = self.risk_manager.capital
            )
            self._log_closed_trade(pos, result, spot_price)
            return

        # ── NORMAL PRICE UPDATE ───────────────────────────────
        result = pos.update(current_premium, spot_price)

        if result["action"] == "T1":
            alert_t1_hit(
                strike        = pos.strike,
                direction     = pos.direction,
                entry_price   = pos.entry_price,
                t1_price      = pos.t1_price,
                spot_at_entry = pos.spot_at_entry,
                spot_now      = spot_price,
                gross_profit  = result["pnl"]["gross_pnl"],
                t2_price      = pos.t2_price,
                sl_price      = pos.sl_price
            )

        elif result["action"] == "T2":
            pnl = result["pnl"]
            self.risk_manager.close_trade(result, spot_price)
            alert_t2_hit(
                strike        = pos.strike,
                direction     = pos.direction,
                entry_price   = pos.entry_price,
                exit_price    = result["exit_price"],
                spot_at_entry = pos.spot_at_entry,
                spot_at_exit  = spot_price,
                gross_profit  = pnl["gross_pnl"],
                net_profit    = pnl["net_pnl"],
                costs         = pnl["costs"]["total"],
                new_capital   = self.risk_manager.capital,
                daily_pnl     = self.risk_manager.daily_pnl,
                trade_no      = self.risk_manager.trades_today
            )
            self._log_closed_trade(pos, result, spot_price)

        elif result["action"] == "SL":
            pnl = result["pnl"]
            self.risk_manager.close_trade(result, spot_price)
            alert_sl_hit(
                strike         = pos.strike,
                direction      = pos.direction,
                entry_price    = pos.entry_price,
                exit_price     = result["exit_price"],
                sl_type        = result["sl_type"],
                spot_at_entry  = pos.spot_at_entry,
                spot_at_exit   = spot_price,
                gross_loss     = abs(pnl["gross_pnl"]),
                net_loss       = pnl["net_pnl"],
                costs          = pnl["costs"]["total"],
                new_capital    = self.risk_manager.capital,
                daily_pnl      = self.risk_manager.daily_pnl,
                daily_loss_pct = self.risk_manager.daily_loss_pct,
                trade_no       = self.risk_manager.trades_today
            )
            self._log_closed_trade(pos, result, spot_price)

    def _log_closed_trade(
        self,
        pos    : TradePosition,
        result : dict,
        spot   : float
    ):
        pnl = result["pnl"]
        self.logger.log_trade(
            trade_no      = self.risk_manager.trades_today,
            strike        = pos.strike,
            direction     = pos.direction,
            expiry        = "WEEKLY-TUE",
            entry_price   = pos.entry_price,
            exit_price    = result["exit_price"],
            spot_at_entry = pos.spot_at_entry,
            spot_at_exit  = spot,
            qty           = INDEX_LOT_SIZE,
            gross_pnl     = pnl["gross_pnl"],
            costs         = pnl["costs"]["total"],
            net_pnl       = pnl["net_pnl"],
            exit_reason   = result["action"],
            t1_hit        = pos.t1_hit,
            profit_locked = pos.profit_locked,
            capital_after = self.risk_manager.capital,
            daily_pnl     = self.risk_manager.daily_pnl
        )

    def send_eod_summary(
        self,
        nifty_open  : float,
        nifty_close : float,
        is_expiry   : bool = False
    ):
        rm      = self.risk_manager
        history = rm.trade_history
        winners = [t for t in history if t["net_pnl"] > 0]
        losers  = [t for t in history if t["net_pnl"] <= 0]
        gross_p = sum(
            t["net_pnl"] for t in history if t["net_pnl"] > 0
        )
        gross_l = abs(sum(
            t["net_pnl"] for t in history if t["net_pnl"] <= 0
        ))
        nifty_chg = nifty_close - nifty_open
        nifty_pct = (
            nifty_chg / nifty_open * 100
            if nifty_open else 0
        )
        day_ret = (
            (rm.capital - rm.opening_capital) /
            rm.opening_capital * 100
            if rm.opening_capital else 0
        )
        alert_eod_summary(
            date_str         = datetime.now(IST).strftime(
                "%d-%b-%Y (%A)"
            ),
            expiry_today     = is_expiry,
            bot_start        = self.bot_start_time.strftime(
                "%I:%M:%S %p IST"
            ),
            bot_stop         = datetime.now(IST).strftime(
                "%I:%M:%S %p IST"
            ),
            nifty_open       = nifty_open,
            nifty_high       = self.nifty_high,
            nifty_low        = (
                self.nifty_low
                if self.nifty_low != float("inf")
                else nifty_close
            ),
            nifty_close      = nifty_close,
            nifty_change     = nifty_chg,
            nifty_change_pct = nifty_pct,
            trade_history    = history,
            total_trades     = rm.trades_today,
            winners          = len(winners),
            losers           = len(losers),
            gross_profit     = gross_p,
            gross_loss       = gross_l,
            net_pnl          = rm.daily_pnl,
            opening_capital  = rm.opening_capital,
            closing_capital  = rm.capital,
            day_return_pct   = day_ret,
            signals_gen      = self.signals_generated,
            signals_traded   = self.signals_traded,
            signals_skipped  = self.signals_skipped,
            kronos_accuracy  = (
                self.kronos_correct /
                self.signals_generated * 100
                if self.signals_generated > 0 else 0
            ),
            daily_loss_used  = (
                abs(rm.daily_pnl)
                if rm.daily_pnl < 0 else 0
            ),
            kill_triggered   = rm.kill_switch_on,
            paper_mode       = True
        )
        # Save to logger
        self.logger.save_daily_summary({
            "total_trades"   : rm.trades_today,
            "net_pnl"        : rm.daily_pnl,
            "closing_capital": rm.capital,
            "win_rate"       : (
                len(winners) / rm.trades_today * 100
                if rm.trades_today else 0
            ),
            "kill_triggered" : rm.kill_switch_on
        })
