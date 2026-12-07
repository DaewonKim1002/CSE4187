"""Shared opt-in experiment planning reserve with an unchanged official budget."""
from decimal import Decimal

from .budget import MAX_DECIMAL_PLACES, _ticks
from .validation import InputValidationError


def validate_reserve_percentage(value):
    if value is not None and (type(value) is not int or not 0 <= value <= 100):
        raise InputValidationError("experiment reserve_percentage requires an integer from 0 through 100")


def planning_budget(official, places, reserve_percentage):
    validate_reserve_percentage(reserve_percentage)
    if reserve_percentage is None:
        return official
    if type(places) is not int or not 0 <= places <= MAX_DECIMAL_PLACES:
        raise InputValidationError("invalid experiment cost tick precision")
    ticks = _ticks(official, places, "official arm budget")
    return Decimal(f"{ticks * (100-reserve_percentage) // 100}e-{places}")
