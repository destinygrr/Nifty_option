# ============================================================
# bot/trade_logger.py
# CSV + JSON TRADE LOG & P&L TRACKER
# ✅ FIXED: Import prefix changed to bot.config
# Logs every trade and EOD summary to logs/ folder
# Logs/ folder is committed back to GitHub repo
# ============================================================
import csv
import json
import os
from datetime import datetime
from bot.config import (
    TRADE_LOG_FILE,
    DAILY_SUMMARY_FILE,
    KRONOS_ACCURACY_FILE,
    IST,
    LOG_DIR,
    STATE_DIR
)

class TradeLogger:
    """
    Persistent trade logging:
    - trade_log.csv       → Every completed trade
    - daily_summary.json  → EOD summary per date
    - kronos_accuracy.csv → Kronos forecast accuracy
    All files committed to GitHub repo after session
    """
    def __init__(self):
        # Ensure directories exist
        os.makedirs(LOG_DIR,   exist_ok=True)
        os.makedirs(STATE_DIR, exist_ok=True)

        if not os.path.exists(TRADE_LOG_FILE):
            self._init_trade_csv()
        if not os.path.exists(KRONOS_ACCURACY_FILE):
            self._init_kronos_csv()

    def _init_trade_csv(self):
        with open(TRADE_LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Date", "Time_IST", "Trade_No",
                "Strike", "Direction", "Expiry",
                "Entry_Price", "Exit_Price",
                "Spot_At_Entry", "Spot_At_Exit",
                "Qty", "Gross_PnL", "Total_Costs",
                "Net_PnL", "Exit_Reason",
                "T1_Hit", "Profit_Locked",
                "Capital_After", "Daily_PnL"
            ])

    def _init_kronos_csv(self):
        with open(KRONOS_ACCURACY_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Date", "Time_IST", "Signal",
                "Forecast_Move_Pct", "Actual_Move_Pct",
                "Direction_Correct", "Traded"
            ])

    def log_trade(
        self,
        trade_no      : int,
        strike        : int,
        direction     : str,
        expiry        : str,
        entry_price   : float,
        exit_price    : float,
        spot_at_entry : float,
        spot_at_exit  : float,
        qty           : int,
        gross_pnl     : float,
        costs         : float,
        net_pnl       : float,
        exit_reason   : str,
        t1_hit        : bool,
        profit_locked : bool,
        capital_after : float,
        daily_pnl     : float
    ):
        now = datetime.now(IST)
        with open(TRADE_LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                now.strftime("%Y-%m-%d"),
                now.strftime("%I:%M:%S %p IST"),
                trade_no, strike, direction, expiry,
                entry_price, exit_price,
                round(spot_at_entry, 2),
                round(spot_at_exit,  2),
                qty,
                round(gross_pnl,    2),
                round(costs,        2),
                round(net_pnl,      2),
                exit_reason,
                t1_hit, profit_locked,
                round(capital_after, 2),
                round(daily_pnl,     2)
            ])
        print(f"[LOG] ✅ Trade #{trade_no} logged")

    def log_kronos_signal(
        self,
        signal            : str,
        forecast_move_pct : float,
        actual_move_pct   : float,
        direction_correct : bool,
        traded            : bool
    ):
        now = datetime.now(IST)
        with open(KRONOS_ACCURACY_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                now.strftime("%Y-%m-%d"),
                now.strftime("%I:%M:%S %p IST"),
                signal,
                round(forecast_move_pct, 4),
                round(actual_move_pct,   4),
                direction_correct,
                traded
            ])

    def save_daily_summary(self, summary: dict):
        now      = datetime.now(IST)
        date_key = now.strftime("%Y-%m-%d")
        data = {}
        if os.path.exists(DAILY_SUMMARY_FILE):
            with open(DAILY_SUMMARY_FILE, "r") as f:
                try:
                    data = json.load(f)
                except Exception:
                    data = {}
        data[date_key] = summary
        with open(DAILY_SUMMARY_FILE, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[LOG] ✅ Daily summary saved for {date_key}")

    def save_state(self, state: dict):
        """Save daily trading state to state/daily_state.json"""
        from bot.config import DAILY_STATE_FILE      # ✅ FIXED
        with open(DAILY_STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)

    def load_state(self) -> dict:
        """Load state if exists and is from today"""
        from bot.config import DAILY_STATE_FILE      # ✅ FIXED
        from datetime import date
        if not os.path.exists(DAILY_STATE_FILE):
            return {}
        try:
            with open(DAILY_STATE_FILE, "r") as f:
                state = json.load(f)
            today = date.today().isoformat()
            if state.get("date") == today:
                return state
        except Exception:
            pass
        return {}

    def get_overall_stats(self) -> dict:
        """
        Read all trades and compute:
        Win rate, avg win/loss, max drawdown
        """
        if not os.path.exists(TRADE_LOG_FILE):
            return {}
        trades = []
        with open(TRADE_LOG_FILE, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                trades.append(row)
        if not trades:
            return {}

        net_pnls = [float(t["Net_PnL"]) for t in trades]
        winners  = [p for p in net_pnls if p > 0]
        losers   = [p for p in net_pnls if p <= 0]
        total    = len(net_pnls)

        # Max drawdown
        cumulative = peak = max_dd = 0
        for pnl in net_pnls:
            cumulative += pnl
            if cumulative > peak:
                peak = cumulative
            dd = peak - cumulative
            if dd > max_dd:
                max_dd = dd

        return {
            "total_trades" : total,
            "winners"      : len(winners),
            "losers"       : len(losers),
            "win_rate_pct" : round(
                len(winners) / total * 100, 2
            ) if total else 0,
            "total_net_pnl": round(sum(net_pnls), 2),
            "avg_win"      : round(
                sum(winners) / len(winners), 2
            ) if winners else 0,
            "avg_loss"     : round(
                sum(losers) / len(losers), 2
            ) if losers else 0,
            "max_drawdown" : round(max_dd, 2),
            "best_trade"   : round(max(net_pnls), 2),
            "worst_trade"  : round(min(net_pnls), 2)
        }
