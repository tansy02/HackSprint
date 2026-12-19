import pytest

from catalog import CatalogService, paginate


def products(n):
    return [f"p{i}" for i in range(1, n + 1)]


def test_first_page_is_full():
    page = paginate(products(25), 1, 10)
    assert page.items == products(10)
    assert page.has_next


def test_last_partial_page_is_reachable():
    page = paginate(products(25), 3, 10)
    assert page.items == ["p21", "p22", "p23", "p24", "p25"]
    assert not page.has_next


def test_exact_multiple_has_no_extra_page():
    page = paginate(products(20), 2, 10)
    assert page.total_pages == 2
    assert not page.has_next


def test_empty_catalog_has_one_empty_page():
    page = paginate([], 1, 10)
    assert page.items == []
    assert page.total_pages == 1


def test_export_contains_every_product():
    assert CatalogService(products(23)).export_all(per_page=10) == products(23)


def test_invalid_per_page_is_rejected():
    with pytest.raises(ValueError):
        paginate(products(3), 1, 0)
