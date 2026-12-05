"""Input validation for the synthetic bike-demand prediction example."""
import math

def validate_input(weekday, temp, rain):
    if isinstance(weekday, bool) or not isinstance(weekday, int) or not 0 <= weekday <= 6:
        raise ValueError("weekday must be an integer from 0 to 6")
    if isinstance(rain, bool) or not isinstance(rain, int) or rain not in (0, 1):
        raise ValueError("rain must be 0 or 1")
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp):
        raise ValueError("temp must be a finite number")
    return True
