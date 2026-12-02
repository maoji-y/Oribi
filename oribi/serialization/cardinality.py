"""Text formatting shared by the cardinality reports."""


def format_uniqueness_ratio(ratio: float, decimal_places: int) -> str:
    """Keep small positive ratios visible without changing ordinary precision."""
    if 0 < ratio < 0.0001:
        return "<0.01%"
    if 0 < ratio < 0.01:
        return f"{ratio:.2%}"
    return f"{ratio:.{decimal_places}%}"
