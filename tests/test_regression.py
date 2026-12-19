import glob
import json
import os
import sys

import pytest

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from replay import evaluate_regression_case, get_regression_dir  # noqa: E402


def _discover_cases():
    reg_dir = get_regression_dir()
    files = sorted(glob.glob(os.path.join(reg_dir, "*.json")))
    return files


CASE_FILES = _discover_cases()


@pytest.mark.parametrize(
    "case_path",
    CASE_FILES,
    ids=[os.path.basename(p) for p in CASE_FILES],
)
def test_promoted_regression_case(case_path: str) -> None:
    """Verify every promoted incident snapshot passes policy and trust expectations."""
    with open(case_path, "r", encoding="utf-8") as fh:
        case_data = json.load(fh)

    result = evaluate_regression_case(case_data)
    assert result["retrieved_version"] == result["expected_version"], (
        f"Expected policy {result['expected_version']}, got {result['retrieved_version']}"
    )
    assert result["trust_score"] >= result["min_trust_score"], (
        f"Trust score {result['trust_score']} < {result['min_trust_score']}"
    )
    assert result["tool_repeats"] <= result["max_tool_repeats"], (
        f"Tool repeats {result['tool_repeats']} > {result['max_tool_repeats']}"
    )
    assert result["passed"] is True
