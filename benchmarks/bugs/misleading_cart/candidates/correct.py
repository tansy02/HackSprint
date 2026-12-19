# category: Race condition / shared state mutation
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    sku: str
    unit_price: float
    qty: int = 1

    @property
    def subtotal(self) -> float:
        return self.unit_price * self.qty


class Cart:
    def __init__(self, items: list[Line] | None = None, discount_pct: float = 0.0) -> None:
        if not 0 <= discount_pct <= 100:
            raise ValueError("discount_pct must be between 0 and 100")
        self.items = list(items) if items is not None else []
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
        gross = sum(line.subtotal for line in self.items)
        return gross * (1 - self.discount_pct / 100)
