"""Let a small random share of blocked cases through, and record the chance."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass
class Explorer:
    """Use the returned chance in your log: it is what makes the outcomes usable later.

    ``budget`` caps the total amount put at risk. Once it is used up the chance becomes 0,
    which the gate treats as "no information" and never as "safe".
    """

    rate: float
    budget: float = float("inf")
    max_amount: float = float("inf")
    salt: str = "unseengate"
    spent: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if not 0 <= self.rate <= 1:
            raise ValueError("rate must be between 0 and 1")

    def __call__(self, case_id: str, approve: bool, amount: float = 1.0) -> tuple[bool, float]:
        """Return (final decision, probability that this case is approved)."""
        if approve:
            return True, 1.0
        if amount > self.max_amount or self.spent + amount > self.budget:
            return False, 0.0
        digest = hashlib.sha256(f"{self.salt}|{case_id}".encode()).digest()
        lucky = int.from_bytes(digest[:8], "big") / 2**64 < self.rate
        if lucky:
            self.spent += amount
        return lucky, self.rate
