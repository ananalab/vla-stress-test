"""Published results should work with JSON readers that reject NaN and Infinity."""

import json
from pathlib import Path


def test_headline_is_standard_json():
    def reject(token):
        raise ValueError(f"non-finite number in headline.json: {token}")

    summary = Path(__file__).resolve().parents[1] / "results" / "summary" / "headline.json"
    json.loads(summary.read_text(encoding="utf-8"), parse_constant=reject)
