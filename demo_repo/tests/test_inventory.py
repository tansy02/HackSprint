import asyncio

import pytest

from inventory import InsufficientStock, InventoryStore, OrderLine, OrderProcessor


def make_store(**stock: int) -> InventoryStore:
    store = InventoryStore()
    for sku, qty in stock.items():
        store.add_item(sku, qty)
    return store


def test_reserve_reduces_available():
    store = make_store(widget=10)
    asyncio.run(store.reserve("widget", 3))
    assert store.available("widget") == 7
    assert store.reserved("widget") == 3


def test_reserve_exact_remaining_stock_succeeds():
    store = make_store(widget=4)
    asyncio.run(store.reserve("widget", 4))
    assert store.available("widget") == 0


def test_insufficient_stock_raises():
    store = make_store(widget=2)
    with pytest.raises(InsufficientStock):
        asyncio.run(store.reserve("widget", 3))
    assert store.available("widget") == 2


def test_release_restores_stock():
    store = make_store(widget=5)

    async def scenario():
        r = await store.reserve("widget", 5)
        await store.release(r.reservation_id)

    asyncio.run(scenario())
    assert store.available("widget") == 5
    assert store.reserved("widget") == 0


def test_order_rollback_on_partial_failure():
    store = make_store(widget=5, gadget=1)
    processor = OrderProcessor(store)
    result = asyncio.run(
        processor.place_order("o1", [OrderLine("widget", 2), OrderLine("gadget", 3)])
    )
    assert not result.ok
    assert store.available("widget") == 5
    assert store.available("gadget") == 1


def test_concurrent_flash_sale_does_not_oversell():
    """50 shoppers hit a 10-unit flash sale at the same instant."""
    store = make_store(widget=10, gadget=100)
    processor = OrderProcessor(store)

    async def scenario():
        orders = [
            processor.place_order(f"o{i}", [OrderLine("gadget", 1), OrderLine("widget", 1)])
            for i in range(50)
        ]
        return await asyncio.gather(*orders)

    results = asyncio.run(scenario())
    succeeded = sum(r.ok for r in results)

    assert succeeded == 10, f"sold {succeeded} widgets but only 10 exist"
    assert store.available("widget") == 0
    assert store.reserved("widget") == 10
    # every failed order must have returned its gadget
    assert store.reserved("gadget") == 10
