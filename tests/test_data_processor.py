# tests/test_data_processor.py
import pytest

from mlops_forge.data_processor import DataProcessor


def test_clean_keeps_only_expected_columns(config, raw_df):
    clean = DataProcessor(config).clean(raw_df)
    assert list(clean.columns) == [config.id_column, *config.features, config.target]


def test_clean_removes_duplicate_customers(config, raw_df):
    assert raw_df[config.id_column].duplicated().any()
    clean = DataProcessor(config).clean(raw_df)
    assert not clean[config.id_column].duplicated().any()


def test_clean_leaves_no_missing_values(config, raw_df):
    clean = DataProcessor(config).clean(raw_df)
    assert not clean.isna().any().any()


def test_target_is_binary(config, raw_df):
    clean = DataProcessor(config).clean(raw_df)
    assert set(clean[config.target].unique()) == {0, 1}


def test_contract_spellings_are_normalised(config, raw_df):
    clean = DataProcessor(config).clean(raw_df)
    assert set(clean["contract_type"].unique()) == {"month_to_month", "one_year", "two_year"}


def test_invalid_charges_are_dropped(config, raw_df):
    clean = DataProcessor(config).clean(raw_df)
    assert (clean["monthly_charges"] > 0).all()


def test_split_is_stratified(config, raw_df):
    processor = DataProcessor(config)
    train, test = processor.split(processor.clean(raw_df))

    assert len(test) / (len(train) + len(test)) == pytest.approx(config.test_size, abs=0.01)
    assert abs(train[config.target].mean() - test[config.target].mean()) < 0.01
