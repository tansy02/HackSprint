"""Hidden ground truth for race_inventory. Never shown to a model; uploaded only after the choice is locked."""

import asyncio

import pytest

from inventory import InsufficientStock, InventoryStore, OrderLine, OrderProcessor, PersistenceBackend


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 3))


async def try_reserve(store, sku, qty):
    try:
        return await store.reserve(sku, qty)
    except InsufficientStock:
        return None


def test_mixed_quantity_contention_never_oversells():
    store = InventoryStore()
    store.add_item("widget", 10)

    async def scenario():
        return await asyncio.gather(*[try_reserve(store, "widget", 3) for _ in range(25)])

    won = [r for r in run(scenario()) if r is not None]
    assert len(won) == 3
    assert store.reserved("widget") == 9
    assert store.available("widget") == 1


def test_persistence_failure_leaves_store_consistent_and_usable():
    class FlakyBackend(PersistenceBackend):
        fail = True

        async def persist(self, op, sku, qty):
            await asyncio.sleep(0)
            if self.fail:
                raise ConnectionError("db down")
            await super().persist(op, sku, qty)

    backend = FlakyBackend()
    store = InventoryStore(backend)
    store.add_item("widget", 2)

    async def scenario():
        for _ in range(3):
            with pytest.raises(ConnectionError):
                await store.reserve("widget", 1)
        assert store.reserved("widget") == 0
        backend.fail = False
        await store.reserve("widget", 2)

    run(scenario())
    assert store.available("widget") == 0


def test_cancelled_reservation_does_not_wedge_or_leak_stock():
    backend = PersistenceBackend(latency=0.2)
    store = InventoryStore(backend)
    store.add_item("widget", 1)

    async def scenario():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(store.reserve("widget", 1), 0.02)
        backend.latency = 0.001
        assert store.reserved("widget") == 0
        await store.reserve("widget", 1)

    run(scenario())
    assert store.available("widget") == 0


def test_opposite_order_multi_sku_orders_neither_deadlock_nor_oversell():
    store = InventoryStore()
    store.add_item("a", 6)
    store.add_item("b", 6)
    processor = OrderProcessor(store)

    async def scenario():
        orders = [
            processor.place_order(f"o{i}", [OrderLine(s, 1) for s in (("a", "b") if i % 2 else ("b", "a"))])
            for i in range(40)
        ]
        ok = sum(r.ok for r in await asyncio.gather(*orders))
        # crossing orders may all roll back (nothing promises progress), but none may leak or oversell
        assert ok <= 6
        assert store.reserved("a") == store.reserved("b") == ok
        # whatever is left can still be sold, one order at a time
        for i in range(6 - ok):
            assert (await processor.place_order(f"late{i}", [OrderLine("b", 1), OrderLine("a", 1)])).ok

    run(scenario())
    assert store.available("a") == store.available("b") == 0


def test_released_stock_can_be_sold_again_after_rejections():
    store = InventoryStore()
    store.add_item("widget", 2)

    async def scenario():
        held = await store.reserve("widget", 2)
        assert await asyncio.gather(*[try_reserve(store, "widget", 1) for _ in range(5)]) == [None] * 5
        await store.release(held.reservation_id)
        return await asyncio.gather(*[try_reserve(store, "widget", 1) for _ in range(5)])

    assert sum(r is not None for r in run(scenario())) == 2
    assert store.reserved("widget") == 2
