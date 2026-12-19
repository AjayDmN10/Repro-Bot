"""
demo_app/pricing.py
Mock pricing module.
Bug 2: Negative total price when discount > 100%.
"""

def calculate_discount(price: float, discount_percent: float) -> float:
    """Calculates discount amount."""
    return price * (discount_percent / 100.0)

def apply_discount(price: float, discount_percent: float) -> float:
    """
    Applies discount percentage to original price.
    Bug 2: Allows discount_percent > 100%, causing a negative price balance
    instead of raising ValueError or capping at 0.0!
    """
    discount_amount = calculate_discount(price, discount_percent)
    final_price = price - discount_amount
    # Intentional Bug: No lower bound check or validation for discount > 100%
    return final_price

def calculate_cart_total(items: list[dict], discount_percent: float = 0.0, tax_rate: float = 0.05) -> float:
    """
    Computes total cart balance with discount and sales tax.
    Each item in items is a dict with 'price' (float) and optional 'quantity' (int).
    """
    subtotal = sum(item.get("price", 0.0) * item.get("quantity", 1) for item in items)
    discounted_subtotal = apply_discount(subtotal, discount_percent)
    total = discounted_subtotal * (1.0 + tax_rate)
    return round(total, 2)
