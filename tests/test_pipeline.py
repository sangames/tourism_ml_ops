"""Checks for the data steps, and that the app sends values the model knows."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.data_validation import load_registered_data, validate_dataset
from src.prepare_data import POST_CONTACT_COLUMNS, clean_data, make_splits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tourism.csv"


@pytest.fixture(scope="module")
def customers():
    return load_registered_data(DATA)


def test_registered_dataset_is_valid():
    assert len(validate_dataset(DATA)) > 0


def test_missing_column_is_refused(customers, tmp_path):
    customers.drop(columns="Age").to_csv(tmp_path / "rows.csv", index=False)
    with pytest.raises(ValueError, match="Age"):
        validate_dataset(tmp_path / "rows.csv")


def test_label_variants_are_merged(customers):
    cleaned = clean_data(customers)
    assert set(cleaned["Gender"].dropna()) == {"female", "male"}
    assert "free lancer" not in set(cleaned["Occupation"].dropna())


def test_splits_hold_nothing_known_only_after_contact(customers, tmp_path):
    train, test = make_splits(customers, tmp_path)
    assert not {"CustomerID", *POST_CONTACT_COLUMNS} & set(train.columns)
    assert abs(train["ProdTaken"].mean() - test["ProdTaken"].mean()) < 0.01


def test_app_sends_only_values_the_model_knows(monkeypatch):
    """The encoder ignores unknown values, so a wrong spelling would silently weaken the estimate."""
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    train = clean_data(load_registered_data(DATA))
    sent = []

    class Recorder:
        def predict_proba(self, profile: pd.DataFrame):
            sent.append(profile)
            return pd.DataFrame([[0.7, 0.3]]).to_numpy()

    monkeypatch.setattr(joblib, "load", lambda path: Recorder())
    app = app_test.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for box in ("Occupation", "Gender", "Marital status", "Designation"):
        for option in next(s for s in app.selectbox if s.label == box).options:
            next(s for s in app.selectbox if s.label == box).select(option)
            app.button[0].click().run()
            assert not app.exception
    for column in ("Occupation", "Gender", "MaritalStatus", "Designation"):
        assert {row[column].iloc[0] for row in sent} <= set(train[column].dropna())
