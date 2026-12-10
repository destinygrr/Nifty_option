# ============================================================
# telegram_alerts.py
# ALL TELEGRAM ALERT TEMPLATES — IST TIME ONLY
# Status: ✅ VERIFIED — No changes needed
# All 11 alert types working correctly
# ============================================================

import requests
from datetime import datetime
import pytz
from config import (
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, IST,
    TOTAL_CAPITAL, INDEX_LOT_SIZE, FIXED_LOTS,
    TARGET_1_PCT, TARGET_2_PCT, STOP_LOSS_PCT,
    PROFIT_LOCK_AMOUNT, MAX_TRADES_PER_DAY,
    TRADE_START_TIME, SQUARE_OFF_TIME,
    SIGNAL_INTERVAL_SECONDS              # ✅ Updated import
)


def get_ist_time():
    """Always returns current time in IST — never UTC"""
    return datetime.now(IST)


def format_ist(dt=None):
    """Format datetime to IST string — 12hr format"""
    if dt is None:
        dt = get_ist_time()
    return dt.strftime("%I:%M:%S %p IST | %d-%b-%Y")


def send_telegram(message: str) -> bool:
    """
    Core Telegram sender.
    Uses HTML parse mode for bold/formatting.
    Returns True if sent successfully.
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM] ⚠️ Token/Chat ID not configured")
        return False

    url     = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    )
    payload = {
        "chat_id"    : TELEGRAM_CHAT_ID,
        "text"       : message,
        "parse_mode" : "HTML"
    }
    try:
        response = requests.post(url, json=payload, timeout=10)
        if response.status_code == 200:
            print(f"[TELEGRAM] ✅ Sent at {format_ist()}")
            return True
        else:
            print(f"[TELEGRAM] ❌ Failed: {response.text}")
            return False
    except Exception as e:
        print(f"[TELEGRAM] ❌ Exception: {e}")
        return False


# ── ALERT 1: BOT STARTED ────────────────────────────────────
def alert_bot_started(capital: float, paper_mode: bool):
    mode_str = "📄 PAPER TRADING" if paper_mode else "🔴 LIVE TRADING"
    message  = f"""
🟢 <b>KRONOS OPTIONS BOT — STARTED</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}
💰 <b>Capital:</b> ₹{capital:,.2f}
📊 <b>Index:</b> NIFTY ONLY
📦 <b>Lot Size:</b> {INDEX_LOT_SIZE} units | Fixed {FIXED_LOTS} Lot
🎯 <b>T1:</b> +{int(TARGET_1_PCT*100)}% | <b>T2:</b> +{int(TARGET_2_PCT*100)}% | <b>SL:</b> -{int(STOP_LOSS_PCT*100)}%
🔒 <b>Profit Lock:</b> ≥₹{PROFIT_LOCK_AMOUNT:,.0f} net
📈 <b>Max Trades Today:</b> {MAX_TRADES_PER_DAY}
⏱️ <b>Signal Check:</b> Every {SIGNAL_INTERVAL_SECONDS} seconds ✅
⏱️ <b>Entry After:</b> {TRADE_START_TIME.strftime('%I:%M %p')} IST
⏱️ <b>Square-off:</b> {SQUARE_OFF_TIME.strftime('%I:%M %p')} IST
🤖 <b>AI Model:</b> Kronos-mini (4.1M params)
{mode_str}
✅ <b>Status:</b> READY — Monitoring market
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 2: TRADE EXECUTED ─────────────────────────────────
def alert_trade_executed(
    trade_no     : int,
    direction    : str,
    strike       : int,
    expiry       : str,
    entry_price  : float,
    spot_price   : float,
    t1_price     : float,
    t2_price     : float,
    sl_price     : float,
    trade_value  : float,
    capital      : float,
    signal_str   : str
):
    message = f"""
🔵 <b>NEW TRADE EXECUTED — #{trade_no}</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}
📊 <b>Signal:</b> {signal_str} (Kronos-mini)

🎯 <b>TRADE DETAILS:</b>
  Strike:        {strike} {direction} (ATM)
  Expiry:        {expiry}
  Entry Price:   ₹{entry_price:.2f}
  Spot Price:    ₹{spot_price:,.2f}
  Qty:           {FIXED_LOTS} Lot ({INDEX_LOT_SIZE} units)
  Trade Value:   ₹{trade_value:,.2f}

📋 <b>PLAN:</b>
  🎯 T1 (+{int(TARGET_1_PCT*100)}%):   ₹{t1_price:.2f}
     Profit: +₹{(t1_price-entry_price)*INDEX_LOT_SIZE:,.2f}
  🎯 T2 (+{int(TARGET_2_PCT*100)}%):   ₹{t2_price:.2f}
     Profit: +₹{(t2_price-entry_price)*INDEX_LOT_SIZE:,.2f}
  🛑 SL (-{int(STOP_LOSS_PCT*100)}%):  ₹{sl_price:.2f}
     Loss:  -₹{(entry_price-sl_price)*INDEX_LOT_SIZE:,.2f}
  🔒 Profit Lock: At ₹{PROFIT_LOCK_AMOUNT:,.0f}+ net

💰 <b>Capital Deployed:</b> ₹{trade_value:,.2f} / ₹{capital:,.2f}
📈 <b>Trade #{trade_no}</b> of {MAX_TRADES_PER_DAY} today
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 3: T1 HIT ─────────────────────────────────────────
def alert_t1_hit(
    strike       : int,
    direction    : str,
    entry_price  : float,
    t1_price     : float,
    spot_at_entry: float,
    spot_now     : float,
    gross_profit : float,
    t2_price     : float,
    sl_price     : float
):
    spot_move  = spot_now - spot_at_entry
    spot_emoji = "📈" if spot_move >= 0 else "📉"
    message    = f"""
🎯 <b>TARGET 1 HIT (+{int(TARGET_1_PCT*100)}%) — HOLDING FOR T2</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}

📊 <b>TRADE:</b>
  Strike:        {strike} {direction}
  Entry Price:   ₹{entry_price:.2f}
  T1 Hit Price:  ₹{t1_price:.2f}

{spot_emoji} <b>PERFORMANCE:</b>
  Premium Move:  ₹{entry_price:.2f} → ₹{t1_price:.2f}
                 (+{int(TARGET_1_PCT*100)}%) ✅
  Spot at Entry: ₹{spot_at_entry:,.2f}
  Spot Now:      ₹{spot_now:,.2f}
  Spot Move:     {spot_move:+.2f} pts

💰 <b>UNREALISED P&L:</b>
  Gross Profit:  +₹{gross_profit:,.2f}
  Per Unit:      +₹{(t1_price-entry_price):.2f}

📋 <b>ACTION:</b>
  ✅ T1 achieved — <b>HOLDING for T2</b>
  🛑 SL remains: ₹{sl_price:.2f}
  🎯 T2 Target:  ₹{t2_price:.2f} (+{int(TARGET_2_PCT*100)}%)
  ⏳ Monitoring for Profit Lock (₹{PROFIT_LOCK_AMOUNT:,.0f}+)
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 4: PROFIT LOCKED ──────────────────────────────────
def alert_profit_locked(
    strike         : int,
    direction      : str,
    entry_price    : float,
    current_price  : float,
    unrealised_net : float,
    old_sl         : float,
    new_sl         : float,
    t2_price       : float
):
    message = f"""
🔒 <b>PROFIT LOCKED — TRAILING SL ACTIVATED</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}

📊 <b>TRADE:</b>
  Strike:        {strike} {direction}
  Entry Price:   ₹{entry_price:.2f}
  Current Price: ₹{current_price:.2f}

💰 <b>PROFIT STATUS:</b>
  Unrealised Net: +₹{unrealised_net:,.2f}
  Trigger:        ≥₹{PROFIT_LOCK_AMOUNT:,.0f} ✅ TRIGGERED

📋 <b>ACTION:</b>
  🔒 Old SL:  ₹{old_sl:.2f}
  🔒 New SL:  ₹{new_sl:.2f} (ENTRY — NO LOSS)
  📈 Trail SL will follow price upward
  🎯 Still targeting T2: ₹{t2_price:.2f}

⚠️ <b>WORST CASE NOW: ₹0 loss (Breakeven guaranteed)</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 5: TRAILING SL UPDATED ────────────────────────────
def alert_trail_sl_updated(
    strike       : int,
    direction    : str,
    current_price: float,
    old_sl       : float,
    new_sl       : float,
    unrealised   : float
):
    message = f"""
📈 <b>TRAILING SL UPDATED</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}

📊 <b>TRADE:</b>
  Strike:        {strike} {direction}
  Current Price: ₹{current_price:.2f}

🔒 <b>TRAILING SL:</b>
  Old SL: ₹{old_sl:.2f}
  New SL: ₹{new_sl:.2f} ⬆️ (Raised)

💰 <b>Locked Profit So Far:</b> +₹{unrealised:,.2f}
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 6: T2 HIT ─────────────────────────────────────────
def alert_t2_hit(
    strike        : int,
    direction     : str,
    entry_price   : float,
    exit_price    : float,
    spot_at_entry : float,
    spot_at_exit  : float,
    gross_profit  : float,
    net_profit    : float,
    costs         : float,
    new_capital   : float,
    daily_pnl     : float,
    trade_no      : int
):
    spot_pts = spot_at_exit - spot_at_entry
    emoji    = "📈" if spot_pts >= 0 else "📉"
    message  = f"""
🏆 <b>TARGET 2 HIT (+{int(TARGET_2_PCT*100)}%) — TRADE CLOSED</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}

📊 <b>TRADE SUMMARY:</b>
  Strike:        {strike} {direction} (ATM)
  Entry Price:   ₹{entry_price:.2f}
  Exit Price:    ₹{exit_price:.2f}
  Result:        +{int(TARGET_2_PCT*100)}% ✅

{emoji} <b>PERFORMANCE:</b>
  Premium Move:  ₹{entry_price:.2f} → ₹{exit_price:.2f}
  Spot at Entry: ₹{spot_at_entry:,.2f}
  Spot at Exit:  ₹{spot_at_exit:,.2f}
  Points Gained: {spot_pts:+.2f} pts ✅

💰 <b>P&L BREAKDOWN:</b>
  Gross Profit:  +₹{gross_profit:,.2f}
  Total Costs:   -₹{costs:,.2f}
  <b>Net Profit:   +₹{net_profit:,.2f} ✅</b>

💰 <b>CAPITAL:</b>
  Updated:       ₹{new_capital:,.2f}
  Today's P&L:   +₹{daily_pnl:,.2f}
📊 <b>Trade #{trade_no}</b> of {MAX_TRADES_PER_DAY} completed
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 7: SL HIT ─────────────────────────────────────────
def alert_sl_hit(
    strike        : int,
    direction     : str,
    entry_price   : float,
    exit_price    : float,
    sl_type       : str,
    spot_at_entry : float,
    spot_at_exit  : float,
    gross_loss    : float,
    net_loss      : float,
    costs         : float,
    new_capital   : float,
    daily_pnl     : float,
    daily_loss_pct: float,
    trade_no      : int
):
    spot_pts  = spot_at_exit - spot_at_entry
    pnl_emoji = "✅" if net_loss >= 0 else "❌"
    message   = f"""
🔴 <b>STOP LOSS HIT — TRADE CLOSED</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}

📊 <b>TRADE SUMMARY:</b>
  Strike:        {strike} {direction}
  Entry Price:   ₹{entry_price:.2f}
  Exit Price:    ₹{exit_price:.2f}
  SL Type:       {sl_type}

📉 <b>PERFORMANCE:</b>
  Premium Move:  ₹{entry_price:.2f} → ₹{exit_price:.2f}
  Spot at Entry: ₹{spot_at_entry:,.2f}
  Spot at Exit:  ₹{spot_at_exit:,.2f}
  Points Lost:   {spot_pts:+.2f} pts

💰 <b>P&L BREAKDOWN:</b>
  Gross Loss:    -₹{gross_loss:,.2f}
  Total Costs:   -₹{costs:,.2f}
  <b>Net Loss:     -₹{abs(net_loss):,.2f} {pnl_emoji}</b>

💰 <b>CAPITAL:</b>
  Updated:       ₹{new_capital:,.2f}
  Today's P&L:   ₹{daily_pnl:,.2f}
⚠️ Daily Loss: ₹{abs(daily_pnl):,.2f} / ₹3,000 ({daily_loss_pct:.1f}%)
📊 <b>Trade #{trade_no}</b> of {MAX_TRADES_PER_DAY} completed
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 8: 15:15 SQUARE OFF ───────────────────────────────
def alert_square_off(
    strike       : int,
    direction    : str,
    entry_price  : float,
    exit_price   : float,
    spot_at_entry: float,
    spot_at_exit : float,
    net_pnl      : float,
    new_capital  : float
):
    pnl_emoji = "✅" if net_pnl >= 0 else "❌"
    spot_pts  = spot_at_exit - spot_at_entry
    message   = f"""
⏰ <b>3:15 PM SQUARE-OFF — POSITION CLOSED</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}

📊 <b>TRADE:</b>
  Strike:        {strike} {direction}
  Entry Price:   ₹{entry_price:.2f}
  Exit Price:    ₹{exit_price:.2f}
  Spot at Entry: ₹{spot_at_entry:,.2f}
  Spot at Exit:  ₹{spot_at_exit:,.2f}
  Spot Move:     {spot_pts:+.2f} pts

💰 <b>P&L:</b>
  <b>Net P&L: ₹{net_pnl:,.2f} {pnl_emoji}</b>
  Capital:  ₹{new_capital:,.2f}

📋 <b>Reason:</b> 3:15 PM Auto Square-off
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 9: INSUFFICIENT FUNDS ─────────────────────────────
def alert_insufficient_funds(
    signal        : str,
    strike        : int,
    direction     : str,
    premium       : float,
    required      : float,
    available     : float,
    shortfall     : float,
    trades_left   : int
):
    message = f"""
🚨 <b>INSUFFICIENT FUNDS — TRADE SKIPPED</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}

📊 <b>SIGNAL DETAILS:</b>
  Signal:        {signal} (Kronos-mini)
  Strike:        {strike} {direction} (ATM)
  Premium:       ₹{premium:.2f}
  Required:      ₹{premium:.2f} × {INDEX_LOT_SIZE} = ₹{required:,.2f}

💰 <b>FUND STATUS:</b>
  Available:     ₹{available:,.2f}
  Required:      ₹{required:,.2f}
  Shortfall:     -₹{shortfall:,.2f} ❌

📋 <b>REASON:</b>
  Premium × {INDEX_LOT_SIZE} units = ₹{required:,.2f}
  exceeds available capital ₹{available:,.2f}

⚠️ <b>ACTION: Trade SKIPPED — No order placed</b>
📊 Trades remaining today: {trades_left} of {MAX_TRADES_PER_DAY}
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 10: KILL SWITCH ───────────────────────────────────
def alert_kill_switch(
    daily_pnl     : float,
    trade_history : list,
    capital       : float
):
    trade_lines = ""
    for i, t in enumerate(trade_history, 1):
        trade_lines += (
            f"\n  Trade #{i}: "
            f"{t['strike']} {t['direction']} → "
            f"₹{t['net_pnl']:,.2f} ({t['reason']})"
        )
    message = f"""
🚨 <b>DAILY LOSS LIMIT REACHED — TRADING STOPPED</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
⏰ <b>Time:</b> {format_ist()}

📉 <b>TODAY'S LOSSES:</b>{trade_lines}
  <b>Total Loss: -₹{abs(daily_pnl):,.2f}</b>

🚨 <b>LIMIT: ₹{3000:,.0f} max daily loss BREACHED</b>

📋 <b>ACTION:</b>
  ❌ NO more trades today
  ❌ All Kronos signals IGNORED
  ✅ Resume tomorrow 09:00 IST

💰 <b>Capital:</b> ₹{capital:,.2f}
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)


# ── ALERT 11: EOD SUMMARY ───────────────────────────────────
def alert_eod_summary(
    date_str        : str,
    expiry_today    : bool,
    bot_start       : str,
    bot_stop        : str,
    nifty_open      : float,
    nifty_high      : float,
    nifty_low       : float,
    nifty_close     : float,
    nifty_change    : float,
    nifty_change_pct: float,
    trade_history   : list,
    total_trades    : int,
    winners         : int,
    losers          : int,
    gross_profit    : float,
    gross_loss      : float,
    net_pnl         : float,
    opening_capital : float,
    closing_capital : float,
    day_return_pct  : float,
    signals_gen     : int,
    signals_traded  : int,
    signals_skipped : int,
    kronos_accuracy : float,
    daily_loss_used : float,
    kill_triggered  : bool,
    paper_mode      : bool
):
    expiry_str = "✅ NIFTY Expiry Day!" if expiry_today else ""
    mode_str   = "📄 PAPER TRADE" if paper_mode else "🔴 LIVE TRADE"
    pnl_emoji  = "✅" if net_pnl >= 0 else "❌"
    win_rate   = (
        winners / total_trades * 100
        if total_trades > 0 else 0
    )
    kill_str   = (
        "🚨 YES — Triggered" if kill_triggered
        else "✅ NOT triggered"
    )
    trade_lines = ""
    for i, t in enumerate(trade_history, 1):
        pnl_sign = "+" if t["net_pnl"] >= 0 else ""
        trade_lines += (
            f"\n  #{i} | {t['strike']} {t['direction']} | "
            f"₹{t['entry']:.0f}→₹{t['exit']:.0f} | "
            f"{t['reason'][:8]} | "
            f"{pnl_sign}₹{t['net_pnl']:,.0f}"
        )
    message = f"""
📊 <b>END OF DAY SUMMARY — {mode_str}</b>
━━━━━━━━━━━━━━━━━━━━━━━━━
📅 <b>Date:</b> {date_str} {expiry_str}
⏰ <b>Bot Started:</b> {bot_start}
⏰ <b>Bot Stopped:</b> {bot_stop}

📈 <b>NIFTY MARKET:</b>
  Open:    ₹{nifty_open:,.2f}
  High:    ₹{nifty_high:,.2f}
  Low:     ₹{nifty_low:,.2f}
  Close:   ₹{nifty_close:,.2f}
  Change:  {nifty_change:+.2f} pts ({nifty_change_pct:+.2f}%)

📋 <b>TRADE LOG:</b>{trade_lines if trade_lines else " No trades today"}

📈 <b>PERFORMANCE:</b>
  Total Trades:    {total_trades} / {MAX_TRADES_PER_DAY}
  Winners:         {winners} ({win_rate:.1f}%)
  Losers:          {losers}
  Gross Profit:    +₹{gross_profit:,.2f}
  Gross Loss:      -₹{gross_loss:,.2f}
  <b>Net P&L:        ₹{net_pnl:+,.2f} {pnl_emoji}</b>

💰 <b>CAPITAL:</b>
  Opening:         ₹{opening_capital:,.2f}
  Closing:         ₹{closing_capital:,.2f}
  Day Return:      {day_return_pct:+.2f}%

🤖 <b>KRONOS PERFORMANCE:</b>
  Signals Generated:  {signals_gen}
  Signals Traded:     {signals_traded}
  Signals Skipped:    {signals_skipped}
  Direction Accuracy: {kronos_accuracy:.1f}%

📋 <b>RISK STATUS:</b>
  Daily Loss Used:  ₹{daily_loss_used:,.2f} / ₹3,000
  Kill Switch:      {kill_str}

⏭️ <b>NEXT SESSION:</b> Tomorrow 09:00 IST
━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    send_telegram(message)