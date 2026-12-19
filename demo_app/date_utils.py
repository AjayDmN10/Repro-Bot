"""
demo_app/date_utils.py
Mock date utilities.
Bug 4: Century leap year calculation flaw.
"""

def is_leap_year(year: int) -> bool:
    """
    Determines if a year is a leap year.
    Bug 4: Checks divisible by 4, but incorrectly treats century years (divisible by 100)
    as not leap years without checking if year % 400 == 0! E.g. year 2000 is reported as False.
    """
    if year % 100 == 0:
        # Intentional Bug: misses the year % 400 == 0 exception
        return False
    return year % 4 == 0

def days_in_month(year: int, month: int) -> int:
    """
    Returns the number of days in a given month.
    """
    if month < 1 or month > 12:
        raise ValueError(f"Invalid month: {month}")
    days = [31, 29 if is_leap_year(year) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return days[month - 1]
