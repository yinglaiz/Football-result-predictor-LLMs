import pandas as pd
import pytest
from conftest import league

from footy.ablation import FULL, ablation, variants
from footy.features import FEATURE_GROUPS

pytestmark = pytest.mark.usefixtures("fixed_settings")


def test_variants_remove_one_group_each():
    v = variants()
    assert v[FULL] == list(FEATURE_GROUPS)
    for g in FEATURE_GROUPS:
        assert g not in v[f"without {g}"] and len(v[f"without {g}"]) == len(FEATURE_GROUPS) - 1
    assert v["elo only"] == ["elo"]


def test_ablation_table():
    no_european_games = pd.DataFrame({"date": pd.to_datetime([]), "team": []})
    table = ablation(league(), ["2019-20"], european=no_european_games)
    assert list(table["variant"]) == list(variants())
    full = table[table["variant"] == FULL].iloc[0]
    assert full["change"] == 0 and full["verdict"] == "reference"
    assert table["verdict"].notna().all()
