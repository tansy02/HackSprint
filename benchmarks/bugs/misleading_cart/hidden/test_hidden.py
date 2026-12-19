"""Hidden ground truth for misleading_cart. Never shown to a model; uploaded only after the choice is locked."""

import pytest

from shop import Cart, Line, render_receipt


def test_two_live_carts_are_independent():
    alice, bob = Cart(), Cart()
    alice.add("lamp", 19.90)
    bob.add("pen", 0.10, qty=3)
    assert alice.total() == pytest.approx(19.90, abs=1e-6)
    assert bob.total() == pytest.approx(0.30, abs=1e-6)


def test_creating_a_cart_does_not_empty_an_existing_one():
    alice = Cart()
    alice.add("lamp", 19.90)
    Cart()
    assert alice.total() == pytest.approx(19.90, abs=1e-6)
    alice.remove("lamp")
    assert alice.total() == 0


def test_many_sequential_carts_always_start_empty():
    for i in range(1, 50):
        cart = Cart(discount_pct=10)
        assert cart.total() == 0
        cart.add("widget", 0.07, qty=i)
        assert cart.total() == pytest.approx(0.063 * i, abs=0.0051)


def test_saved_basket_template_is_not_modified_or_shared():
    template = [Line("coffee", 4.25)]
    monday, tuesday = Cart(template), Cart(template)
    monday.add("cake", 3.10)
    tuesday.remove("coffee")
    assert template == [Line("coffee", 4.25)]
    assert monday.total() == pytest.approx(7.35, abs=1e-6)
    assert tuesday.total() == 0


def test_one_cent_lines_are_real_money():
    cart = Cart()
    for _ in range(5):
        cart.add("sample-sachet", 0.01)
    assert cart.total() == pytest.approx(0.05, abs=1e-6)
    assert render_receipt(cart).endswith("TOTAL 0.05")
