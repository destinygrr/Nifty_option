# ============================================================
# bot/affordability_filter.py
# PRE-TRADE CAPITAL CHECK
# ✅ FIXED: Import prefix changed to bot.config
# Called every 60 seconds before each signal execution
# ============================================================
from bot.config import INDEX_LOT_SIZE

class AffordabilityFilter:
    """
    Before every trade:
    Checks if premium × 65 <= available capital
    """
    def __init__(self, lot_size: int = INDEX_LOT_SIZE):
        self.lot_size = lot_size

    def check(
        self,
        premium : float,
        capital : float
    ) -> dict:
        """
        Returns:
        {
          "affordable"  : bool,
          "trade_value" : float,
          "shortfall"   : float,
          "max_premium" : float
        }
        """
        trade_value = premium * self.lot_size
        affordable  = trade_value <= capital
        shortfall   = max(0.0, trade_value - capital)
        max_premium = capital / self.lot_size

        result = {
            "affordable"  : affordable,
            "trade_value" : round(trade_value, 2),
            "shortfall"   : round(shortfall,   2),
            "max_premium" : round(max_premium, 2)
        }

        status = "✅" if affordable else "❌"
        print(
            f"[AFFORD] {status} "
            f"₹{premium} × {self.lot_size} = "
            f"₹{trade_value:,.2f} | "
            f"Capital: ₹{capital:,.2f} | "
            f"Max Premium: ₹{max_premium:.0f}"
        )
        return result
