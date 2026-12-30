import pytest

from app.pricing import ModelPrice, PricingTable


def test_exact_model_price():
    table = PricingTable()
    assert table.price_for("gpt-4o-mini") == ModelPrice(0.15, 0.60)
    assert table.price_for("GPT-4o-Mini") == ModelPrice(0.15, 0.60)


def test_longest_prefix_match_for_dated_model_names():
    table = PricingTable()
    # must match gpt-4o-mini (longest prefix), not gpt-4o
    assert table.price_for("gpt-4o-mini-2024-07-18") == ModelPrice(0.15, 0.60)
    assert table.price_for("gpt-4o-2024-08-06") == ModelPrice(2.50, 10.00)


def test_unknown_model_falls_back_to_default_price():
    table = PricingTable()
    assert table.price_for("some-local-llama") == table.price_for("default")


def test_cost_estimate_computation():
    table = PricingTable({"my-model": ModelPrice(1.0, 2.0)})
    # 1,000,000 prompt tokens at $1/1M + 500,000 completion tokens at $2/1M = $2
    assert table.estimate_cost("my-model", 1_000_000, 500_000) == pytest.approx(2.0)
    # unknown models use the default table entry (gpt-4o-mini pricing unless overridden)
    expected = 1000 / 1_000_000 * 0.15 + 100 / 1_000_000 * 0.60
    assert table.estimate_cost("unknown-model", 1000, 100) == pytest.approx(expected)


def test_zero_and_negative_token_counts_are_safe():
    table = PricingTable()
    assert table.estimate_cost("gpt-4o-mini", 0, 0) == 0.0
    assert table.estimate_cost("gpt-4o-mini", -5, -5) == 0.0


def test_from_json_list_and_dict_formats():
    table = PricingTable.from_json('{"my-model": [0.5, 1.5], "other-model": {"input": 2, "output": 4}}')
    assert table.price_for("my-model") == ModelPrice(0.5, 1.5)
    assert table.price_for("other-model") == ModelPrice(2.0, 4.0)


def test_from_json_can_override_default():
    table = PricingTable.from_json('{"default": [1, 1]}')
    assert table.price_for("unlisted-model") == ModelPrice(1.0, 1.0)


def test_from_json_empty_or_none_uses_defaults():
    assert PricingTable.from_json(None).price_for("gpt-4o-mini") == ModelPrice(0.15, 0.60)
    assert PricingTable.from_json("  ").price_for("gpt-4o-mini") == ModelPrice(0.15, 0.60)


def test_openrouter_free_models_are_priced_at_zero():
    table = PricingTable()
    assert table.price_for("openrouter/free") == ModelPrice(0.0, 0.0)
    assert table.price_for("z-ai/glm-5.3:free") == ModelPrice(0.0, 0.0)
    assert table.price_for("google/gemma-4-31b-it:free") == ModelPrice(0.0, 0.0)
    assert table.estimate_cost("openrouter/free", 10_000, 5_000) == 0.0

    # Non-free variants of the same model still use the default (or configured) price.
    assert table.price_for("z-ai/glm-5.3") == table.price_for("default")


def test_pricing_json_can_impute_paid_equivalent_for_free_models():
    # e.g. report "savings" against what the same tokens would cost on a paid model.
    table = PricingTable.from_json('{"openrouter/free": [0.15, 0.60], "some/model:free": [1.0, 2.0]}')
    assert table.price_for("openrouter/free") == ModelPrice(0.15, 0.60)
    assert table.price_for("some/model:free") == ModelPrice(1.0, 2.0)
    assert table.price_for("another/model:free") == ModelPrice(0.0, 0.0)
    assert table.estimate_cost("openrouter/free", 1_000_000, 1_000_000) == pytest.approx(0.75)


@pytest.mark.parametrize(
    "raw",
    [
        "{not json",
        "[]",
        '{"m": [1]}',
        '{"m": [1, 2, 3]}',
        '{"m": ["a", "b"]}',
        '{"m": [-1, 2]}',
        '{"m": {"input": 1}}',
        '{"m": "cheap"}',
    ],
)
def test_from_json_rejects_invalid_input(raw):
    with pytest.raises(ValueError):
        PricingTable.from_json(raw)
