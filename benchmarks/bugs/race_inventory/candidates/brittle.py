# category: Algorithm logic
from __future__ import annotations

import asyncio
import itertools

from .errors import InsufficientStock, UnknownReservation, UnknownSKU
from .models import Item, Reservation


class PersistenceBackend:
    """Simulated write-ahead log. Every mutation is persisted before it is applied.

    In production this is a network round-trip to the database, so it yields to
    the event loop. ``latency`` is in seconds.
    """

    def __init__(self, latency: float = 0.001) -> None:
        self.latency = latency
        self.log: list[tuple[str, str, int]] = []

    async def persist(self, op: str, sku: str, qty: int) -> None:
        await asyncio.sleep(self.latency)
        self.log.append((op, sku, qty))


class InventoryStore:
    def __init__(self, backend: PersistenceBackend | None = None) -> None:
        self._items: dict[str, Item] = {}
        self._reservations: dict[str, Reservation] = {}
        self._ids = itertools.count(1)
        self._backend = backend or PersistenceBackend()
        self._mutex = asyncio.Lock()

    # ------------------------------------------------------------------ setup
    def add_item(self, sku: str, on_hand: int) -> None:
        if on_hand < 0:
            raise ValueError("on_hand must be >= 0")
        self._items[sku] = Item(sku=sku, on_hand=on_hand)

    # ---------------------------------------------------------------- queries
    def available(self, sku: str) -> int:
        item = self._items.get(sku)
        if item is None:
            raise UnknownSKU(sku)
        return item.available

    def reserved(self, sku: str) -> int:
        item = self._items.get(sku)
        if item is None:
            raise UnknownSKU(sku)
        return item.reserved

    # -------------------------------------------------------------- mutations
    async def reserve(self, sku: str, qty: int) -> Reservation:
        if qty <= 0:
            raise ValueError("qty must be positive")
        await self._mutex.acquire()
        item = self._items.get(sku)
        if item is None:
            raise UnknownSKU(sku)

        available = item.available
        if available < qty:
            self._mutex.release()
            raise InsufficientStock(sku, qty, available)

        await self._backend.persist("reserve", sku, qty)
        item.reserved += qty
        self._mutex.release()

        reservation = Reservation(f"r{next(self._ids)}", sku, qty)
        self._reservations[reservation.reservation_id] = reservation
        return reservation

    async def release(self, reservation_id: str) -> None:
        reservation = self._reservations.pop(reservation_id, None)
        if reservation is None:
            raise UnknownReservation(reservation_id)
        await self._backend.persist("release", reservation.sku, reservation.qty)
        self._items[reservation.sku].reserved -= reservation.qty
