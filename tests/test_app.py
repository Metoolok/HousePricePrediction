from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from preprocessing import clean_data, extract_floor_info, extract_sqft, parse_price

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_parse_price():
    assert parse_price("42 Lac") == 4_200_000
    assert parse_price("1.40 Cr") == pytest.approx(14_000_000)
    assert np.isnan(parse_price(None))


def test_parse_area_and_floor():
    assert extract_sqft("1,250 sqft") == 1250
    assert extract_floor_info("10 out of 11") == (10, 11)
    assert all(np.isnan(v) for v in extract_floor_info(None))


def test_clean_data_leaves_no_gaps():
    n = 200
    raw = pd.DataFrame(
        {
            "Amount(in rupees)": [f"{40 + i} Lac" for i in range(n)],
            "Carpet Area": [f"{600 + i} sqft" if i % 5 else None for i in range(n)],
            "Super Area": [f"{800 + i} sqft" for i in range(n)],
            "Floor": ["3 out of 10", None] * (n // 2),
            "Bathroom": ["2", None] * (n // 2),
            "location": ["thane"] * n,
        }
    )
    clean = clean_data(raw)
    model_inputs = ["Area_Sqft", "Bathroom", "Balcony", "Floor_Ratio", "Area_per_Bathroom", "Price_Log"]
    assert len(clean) > 150
    assert not clean[["Area_Sqft", "Bathroom", "Floor_Ratio", "Area_per_Bathroom", "Price_Log"]].isna().any().any()
    assert set(model_inputs) <= set(clean.columns)


def test_app_predicts_a_price():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert [m.label for m in app.metric][-2:] == ["Estimated Price", "Price per sqft"]
