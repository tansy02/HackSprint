class InventoryError(Exception):
    """Base class for inventory errors."""


class UnknownSKU(InventoryError):
    def __init__(self, sku: str) -> None:
        super().__init__(f"unknown SKU: {sku!r}")
        self.sku = sku


class InsufficientStock(InventoryError):
    def __init__(self, sku: str, requested: int, available: int) -> None:
        super().__init__(f"insufficient stock for {sku!r}: requested {requested}, available {available}")
        self.sku = sku
        self.requested = requested
        self.available = available


class UnknownReservation(InventoryError):
    def __init__(self, reservation_id: str) -> None:
        super().__init__(f"unknown reservation: {reservation_id!r}")
        self.reservation_id = reservation_id
