from __future__ import annotations

from .pagination import Page, iter_pages, paginate


class CatalogService:
    def __init__(self, products: list[str]) -> None:
        self._products = list(products)

    def list_page(self, page: int = 1, per_page: int = 10) -> Page:
        return paginate(self._products, page, per_page)

    def export_all(self, per_page: int = 10) -> list[str]:
        return [product for page in iter_pages(self._products, per_page) for product in page.items]
