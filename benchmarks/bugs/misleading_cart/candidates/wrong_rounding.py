# category: Algorithm logic
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal


@dataclass(frozen=True)
class Line:
    sku: str
    unit_price: float
    qty: int = 1

    @property
    def subtotal(self) -> float:
        return self.unit_price * self.qty


class Cart:
    def __init__(self, items: list[Line] = [], discount_pct: float = 0.0) -> None:
        if not 0 <= discount_pct <= 100:
            raise ValueError("discount_pct must be between 0 and 100")
        self.items = items
        self.discount_pct = discount_pct

    def add(self, sku: str, unit_price: float, qty: int = 1) -> None:
        if qty < 1:
            raise ValueError("qty must be >= 1")
        if unit_price < 0:
            raise ValueError("unit_price must be >= 0")
        self.items.append(Line(sku, unit_price, qty))

    def remove(self, sku: str) -> None:
        for i, line in enumerate(self.items):
            if line.sku == sku:
                del self.items[i]
                return
        raise KeyError(sku)

    def total(self) -> float:
        gross = sum((Decimal(str(line.unit_price)) * line.qty for line in self.items), Decimal(0))
        net = gross * (1 - Decimal(str(self.discount_pct)) / 100)
        return float(net.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
