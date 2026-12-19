"""Hidden ground truth for easy_pagination. Never shown to a model; uploaded only after the choice is locked."""

import math

import pytest

from catalog import CatalogService, iter_pages, paginate


def test_every_size_exports_everything_exactly_once():
    for total in range(0, 31):
        items = list(range(total))
        for per_page in range(1, 12):
            assert CatalogService(items).export_all(per_page) == items, (total, per_page)


def test_page_count_is_minimal():
    for total in range(1, 31):
        for per_page in range(1, 12):
            pages = list(iter_pages(list(range(total)), per_page))
            assert len(pages) == math.ceil(total / per_page)
            assert all(p.items for p in pages)


def test_one_item_over_a_page_boundary():
    page = paginate(list(range(11)), 2, 10)
    assert page.items == [10]
    assert page.total_pages == 2 and page.total_items == 11


def test_page_past_the_end_is_still_rejected():
    for total, per_page, beyond in ((25, 10, 4), (20, 10, 3), (0, 10, 2)):
        with pytest.raises(IndexError):
            paginate(list(range(total)), beyond, per_page)


def test_page_zero_is_still_rejected():
    with pytest.raises(IndexError):
        paginate([1, 2, 3], 0, 10)
