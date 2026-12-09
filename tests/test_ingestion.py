import pytest

from polymarket_ml.ingestion import outcome_to_label


@pytest.mark.parametrize(
    ("outcome_prices", "expected"),
    [
        ("['1', '0']", 1),
        ("['0', '1']", 0),
        ("['0.9995', '0.0005']", 1),
        ("['0.0005', '0.9995']", 0),
    ],
)
def test_given_clear_winner_when_converting_outcome_then_returns_winning_label(
    outcome_prices: str, expected: int
) -> None:
    assert outcome_to_label(outcome_prices) == expected


@pytest.mark.parametrize("outcome_prices", ["['0.5', '0.5']", "['0.935', '0.065']", "[]"])
def test_given_no_clear_winner_when_converting_outcome_then_returns_none(
    outcome_prices: str,
) -> None:
    assert outcome_to_label(outcome_prices) is None


def test_given_more_than_two_prices_when_converting_outcome_then_raises_value_error() -> None:
    with pytest.raises(ValueError):
        outcome_to_label("['1', '0', '0']")
