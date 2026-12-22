from pathlib import Path

import pandas as pd

FEATHER_KW = {'compression': 'zstd', 'compression_level': 9}


def save_feather(df: pd.DataFrame, path, **kw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_feather(path, **{**FEATHER_KW, **kw})
