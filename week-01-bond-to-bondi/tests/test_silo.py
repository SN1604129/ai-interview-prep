import pandas as pd
import pytest
from src.clean_beaches import read_rain


def test_patched_mm_including_estimates(tmp_path):
    path = tmp_path / "station.csv"
    frame = pd.DataFrame(
        {
            "station": 66037,
            "YYYY-MM-DD": pd.date_range("2021-11-01", "2026-11-30"),
            "daily_rain": 12.4,
            "daily_rain_source": 15,
        }
    )
    frame.to_csv(path, index=False)
    assert next(read_rain(path, "66037")) == ("66037", pd.Timestamp("2021-11-01"), 12.4)
    for column, invalid in [
        ("station", 1234),
        ("YYYY-MM-DD", frame.iloc[1, 1]),
        ("daily_rain", -999),
        ("daily_rain", float("inf")),
    ]:
        changed = frame.copy()
        changed.loc[0, column] = invalid
        changed.to_csv(path, index=False)
        with pytest.raises(ValueError):
            read_rain(path, "66037")
