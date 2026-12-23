import pandas as pd
import pytest

from src.data_pipeline.preprocess_i24 import purge_boundary_targets
from src.data_pipeline.validate_acc_dataset import check_boundaries


@pytest.mark.parametrize("target", [2.0, 2.05])
def test_purge_both_boundaries(target):
    rows = pd.DataFrame({
        "source_file": "trip",
        "Time": [0, 1, 2, 3, 4],
        "target_time": [1, target, 3, target + 2, 5],
        "split": ["train", "train", "validation", "validation", "test"],
    })
    assert not check_boundaries(rows)
    clean = purge_boundary_targets(rows)
    assert clean.index.tolist() == [0, 2, 4]
    assert check_boundaries(clean)
