"""
demo_app/calculator.py
Mock calculator module.
Bug 1: Unhandled ZeroDivisionError in divide().
"""

def add(a: float, b: float) -> float:
    """Adds two numbers."""
    return a + b

def subtract(a: float, b: float) -> float:
    """Subtracts b from a."""
    return a - b

def multiply(a: float, b: float) -> float:
    """Multiplies two numbers."""
    return a * b

def divide(a: float, b: float) -> float:
    """
    Divides a by b.
    Bug 1: When b == 0, crashes with unhandled ZeroDivisionError instead of returning None or handled error!
    """
    # Intentional Bug: no zero check before division
    return a / b

def power(a: float, b: float) -> float:
    """Calculates a raised to power b."""
    return a ** b

def modulo(a: float, b: float) -> float:
    """Calculates a modulo b."""
    return a % b
