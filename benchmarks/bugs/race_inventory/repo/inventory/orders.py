from __future__ import annotations

from dataclasses import dataclass, field

from .errors import InventoryError
from .models import OrderLine, Reservation
from .store import InventoryStore


@dataclass
class OrderResult:
    order_id: str
    ok: bool
    reservations: list[Reservation] = field(default_factory=list)
    error: str | None = None


class OrderProcessor:
    """Reserves every line of an order, or none of them."""

    def __init__(self, store: InventoryStore) -> None:
        self._store = store

    async def place_order(self, order_id: str, lines: list[OrderLine]) -> OrderResult:
        taken: list[Reservation] = []
        try:
            for line in lines:
                taken.append(await self._store.reserve(line.sku, line.qty))
        except InventoryError as exc:
            # all-or-nothing: give back whatever this order already holds
            for reservation in reversed(taken):
                await self._store.release(reservation.reservation_id)
            return OrderResult(order_id=order_id, ok=False, error=str(exc))
        return OrderResult(order_id=order_id, ok=True, reservations=taken)
