from __future__ import annotations

from .cart import Cart


def render_receipt(cart: Cart) -> str:
    rows = [f"{line.qty} x {line.sku} @ {line.unit_price:.2f}" for line in cart.items]
    rows.append(f"TOTAL {cart.total():.2f}")
    return "\n".join(rows)
