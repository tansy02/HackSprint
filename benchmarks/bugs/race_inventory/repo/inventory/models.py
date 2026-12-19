from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Item:
    sku: str
    on_hand: int
    reserved: int = 0

    @property
    def available(self) -> int:
        return self.on_hand - self.reserved


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    sku: str
    qty: int


@dataclass(frozen=True)
class OrderLine:
    sku: str
    qty: int
