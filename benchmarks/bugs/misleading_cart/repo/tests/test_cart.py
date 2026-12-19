import pytest

from shop import Cart, Line, render_receipt


def test_free_sample_is_billed_at_one_cent():
    cart = Cart()
    cart.add("sample-sachet", 0.01)
    assert cart.total() == pytest.approx(0.01, abs=0.001)


def test_total_of_three_mugs():
    cart = Cart()
    cart.add("mug", 9.99, qty=3)
    assert cart.total() == pytest.approx(29.97, abs=0.001)


def test_discount_is_applied_to_the_whole_cart():
    cart = Cart([Line("lamp", 19.90, 2)], discount_pct=15)
    assert cart.total() == pytest.approx(33.83, abs=0.001)


def test_remove_line():
    cart = Cart([Line("lamp", 19.90), Line("bulb", 3.35)])
    cart.remove("lamp")
    assert cart.total() == pytest.approx(3.35, abs=0.001)
    with pytest.raises(KeyError):
        cart.remove("lamp")


def test_receipt_shows_two_decimals():
    receipt = render_receipt(Cart([Line("pen", 0.10, 3)]))
    assert receipt == "3 x pen @ 0.10\nTOTAL 0.30"


def test_rejects_invalid_quantity():
    with pytest.raises(ValueError):
        Cart([]).add("mug", 9.99, qty=0)
