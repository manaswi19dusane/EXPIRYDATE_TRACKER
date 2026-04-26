"""
=============================================================
STEP 4 — DATE COMPARATOR  (Step E of the app workflow)
=============================================================
Purpose : Compare extracted expiry date with today's date.
          Return status: SAFE / NEAR_EXPIRY / EXPIRED
          + human-readable message + days difference.
=============================================================
"""

from datetime import date, datetime
from dataclasses import dataclass
from enum import Enum


# ── Status enum ───────────────────────────────────────────

class Status(Enum):
    SAFE        = "SAFE"
    NEAR_EXPIRY = "NEAR_EXPIRY"
    EXPIRED     = "EXPIRED"
    UNKNOWN     = "UNKNOWN"


# ── Result dataclass ──────────────────────────────────────

@dataclass
class ExpiryResult:
    status      : Status
    days_diff   : int       # positive = days remaining, negative = overdue
    expiry_date : date | None
    today       : date
    message     : str       # short human text
    voice_msg   : str       # spoken text (Step G)
    color       : str       # hex colour for UI
    emoji       : str       # 🟢 🟡 🔴

    # ── Display helpers ───────────────────────────────────

    @property
    def days_label(self) -> str:
        if self.status == Status.EXPIRED:
            return f"{abs(self.days_diff)} days past expiry"
        elif self.status in (Status.SAFE, Status.NEAR_EXPIRY):
            return f"{self.days_diff} days remaining"
        return "Date not found"

    @property
    def status_label(self) -> str:
        labels = {
            Status.SAFE       : "✅  SAFE TO USE",
            Status.NEAR_EXPIRY: "⚠️  NEAR EXPIRY",
            Status.EXPIRED    : "❌  EXPIRED",
            Status.UNKNOWN    : "❓  UNKNOWN",
        }
        return labels[self.status]

    def to_dict(self) -> dict:
        return {
            "status"     : self.status.value,
            "days_diff"  : self.days_diff,
            "expiry_date": str(self.expiry_date) if self.expiry_date else None,
            "today"      : str(self.today),
            "message"    : self.message,
            "voice_msg"  : self.voice_msg,
            "color"      : self.color,
            "emoji"      : self.emoji,
        }


# ── Comparator ────────────────────────────────────────────

class DateComparator:
    """
    Step E — compare extracted expiry date with today.
    Near-expiry threshold: products expiring within 30 days get warning.
    """

    NEAR_EXPIRY_DAYS = 30   # days before expiry to show warning

    def check(self, expiry: date | None, product_name: str = "This product") -> ExpiryResult:
        today = date.today()

        if expiry is None:
            return ExpiryResult(
                status      = Status.UNKNOWN,
                days_diff   = 0,
                expiry_date = None,
                today       = today,
                message     = "Could not read expiry date. Please scan again.",
                voice_msg   = "Could not read the expiry date. Please scan again more clearly.",
                color       = "#888888",
                emoji       = "❓",
            )

        diff = (expiry - today).days   # negative if expired

        if diff < 0:
            # ── EXPIRED ──
            abs_days = abs(diff)
            return ExpiryResult(
                status      = Status.EXPIRED,
                days_diff   = diff,
                expiry_date = expiry,
                today       = today,
                message     = f"Expired {abs_days} days ago. Do NOT consume.",
                voice_msg   = (
                    f"Warning! {product_name} has expired {abs_days} days ago. "
                    f"Do not consume this product. Please discard it safely."
                ),
                color       = "#E74C3C",
                emoji       = "🔴",
            )

        elif diff <= self.NEAR_EXPIRY_DAYS:
            # ── NEAR EXPIRY ──
            return ExpiryResult(
                status      = Status.NEAR_EXPIRY,
                days_diff   = diff,
                expiry_date = expiry,
                today       = today,
                message     = f"Expires in {diff} days. Use soon.",
                voice_msg   = (
                    f"Caution! {product_name} expires in {diff} days. "
                    f"Please use it soon."
                ),
                color       = "#F39C12",
                emoji       = "🟡",
            )

        else:
            # ── SAFE ──
            return ExpiryResult(
                status      = Status.SAFE,
                days_diff   = diff,
                expiry_date = expiry,
                today       = today,
                message     = f"Safe to use. {diff} days remaining.",
                voice_msg   = (
                    f"{product_name} is safe to use. "
                    f"{diff} days remaining before expiry."
                ),
                color       = "#2ECC71",
                emoji       = "🟢",
            )


# ── CLI test ──────────────────────────────────────────────

if __name__ == "__main__":
    from datetime import timedelta

    comp  = DateComparator()
    today = date.today()

    tests = [
        ("Safe product",     today + timedelta(days=120), "Amul Milk"),
        ("Near expiry",      today + timedelta(days=10),  "Britannia Bread"),
        ("Expired product",  today - timedelta(days=45),  "MDH Masala"),
        ("Unknown date",     None,                        "Unknown product"),
    ]

    print("\n" + "="*55)
    print("  STEP 4 — DATE COMPARATOR TEST")
    print("="*55)

    for label, expiry_date, product in tests:
        result = comp.check(expiry_date, product)
        print(f"\n  {label}")
        print(f"  Expiry  : {expiry_date}")
        print(f"  Status  : {result.status_label}")
        print(f"  Days    : {result.days_label}")
        print(f"  Voice   : {result.voice_msg}")

    print("\n  Next step → python step5_voice_alert.py")
