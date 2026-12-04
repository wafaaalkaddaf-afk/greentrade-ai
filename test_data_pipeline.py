from pathlib import Path
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import prepare_data


def test_pipeline_shapes_and_scaling():
    root = Path(__file__).resolve().parents[1]
    candidates = [
        Path(os.environ['GREENTRADE_CSV']) if os.environ.get('GREENTRADE_CSV') else None,
        root / 'data' / 'raw' / 'Steel_industry_data.csv',
        root.parent / 'Steel_industry_data(1).csv',
    ]
    csv = next((p for p in candidates if p is not None and p.exists()), None)
    if csv is None:
        import pytest
        pytest.skip('Set GREENTRADE_CSV or place the dataset at data/raw/Steel_industry_data.csv to run the full-data integration test.')
    p = prepare_data(csv)
    assert p.X_train.shape == (24337, 96, 11)
    assert p.y_train.shape == (24337, 96)
    assert p.X_val.shape == (53, 96, 11)
    assert p.y_val.shape == (53, 96)
    assert p.X_test.shape == (53, 96, 11)
    assert p.y_test.shape == (53, 96)
    assert 'Load_Type' not in p.feature_names
    assert p.report['scalers_fit_on_train_only'] is True
    assert p.report['windows_cross_split_boundaries'] is False
