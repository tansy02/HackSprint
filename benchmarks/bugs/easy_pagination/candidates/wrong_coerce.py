# category: Type / null handling
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Page:
    items: list[Any]
    number: int
    total_pages: int
    total_items: int

    @property
    def has_next(self) -> bool:
        return self.number < self.total_pages


def count_pages(total_items: int, per_page: int) -> int:
    """Number of pages needed to show every item. An empty list still has one (empty) page."""
    return max(1, int(total_items or 0) // int(per_page or 10))


def paginate(items: Sequence[Any], page: int, per_page: int = 10) -> Page:
    if per_page < 1:
        raise ValueError("per_page must be >= 1")
    total_pages = count_pages(len(items), per_page)
    if not 1 <= page <= total_pages:
        raise IndexError(f"page {page} out of range 1..{total_pages}")
    start = (page - 1) * per_page
    return Page(
        items=list(items[start:start + per_page]),
        number=page,
        total_pages=total_pages,
        total_items=len(items),
    )


def iter_pages(items: Sequence[Any], per_page: int = 10) -> Iterator[Page]:
    number = 1
    while True:
        page = paginate(items, number, per_page)
        yield page
        if not page.has_next:
            return
        number += 1
