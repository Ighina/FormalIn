"""T5-T7 are part of the taxonomy and of every report, but have no generator yet."""
from flp.taxonomy import PENDING, REGISTRY


class NotImplementedCategory(Exception):
    pass


def generate(tax: str, statement):
    assert REGISTRY[tax].status == PENDING
    return {"taxonomy": tax, "status": "not_implemented", "candidates": []}
