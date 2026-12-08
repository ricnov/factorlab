import pandas as pd
import numpy as np
from pandas.core.groupby import DataFrameGroupBy
from typing import Union, Optional


def to_dataframe(data: Union[pd.Series, pd.DataFrame], name: Optional[str] = None) -> pd.DataFrame:
    """
    Converts input to DataFrame and ensures float64 dtype.
    This method is used to standardize input for transformations and features.
    It handles both Series and DataFrame inputs, converting Series to a DataFrame
    with a single column.

    Parameters
    ----------
    data: Union[pd.Series, pd.DataFrame]
        Input data to be converted. If a Series, it will be converted to a DataFrame.
    name: str
        The name of the column if the input is a Series. This will be used as the column name
        in the resulting DataFrame.

    Returns
    -------
    pd.DataFrame
        A DataFrame with float64 dtype. If input is a Series, it will be converted to a DataFrame.
        If input is already a DataFrame, it will be cast to float64.
    """
    if isinstance(data, pd.Series):
        df = data.to_frame(name=name) if name is not None else data.to_frame()
        if pd.api.types.is_numeric_dtype(df.iloc[:, 0]) and not pd.api.types.is_bool_dtype(df.iloc[:, 0]):
            return df.astype("float64")
        return df
    elif isinstance(data, pd.DataFrame):
        num_cols = [
            c for c in data.columns
            if pd.api.types.is_numeric_dtype(data[c]) and not pd.api.types.is_bool_dtype(data[c])
        ]
        if len(num_cols) == data.shape[1]:
            return data.astype("float64")
        df = data.copy()
        if len(num_cols) > 0:
            df[num_cols] = df[num_cols].astype("float64")
        return df
    else:
        raise TypeError("Input must be a pandas Series or DataFrame")


def grouped(df: pd.DataFrame, axis: str = 'ts') -> Union[pd.DataFrame, pd.core.groupby.generic.DataFrameGroupBy]:
    """
    Returns either a grouped object or the original DataFrame depending on the index type.
    """
    if isinstance(df.index, pd.MultiIndex):
        return df.groupby(level=1, group_keys=False) if axis == 'ts' else df.groupby(level=0, group_keys=False)
    return df


def maybe_droplevel(result: Union[pd.Series, pd.DataFrame], level: int = 0) -> pd.DataFrame:
    """
    Drops a level from the index if the original DataFrame has a MultiIndex.
    """
    if result.index.nlevels > 2:
        return result.droplevel(level).sort_index()
    return result


def infer_freq_str(idx: pd.Index) -> Optional[str]:
    """Infer frequency string safely across Pandas 2.x, 3.x, and 4.x without Pandas4Warning."""
    import warnings

    if len(idx) < 3:
        return None
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*infer_freq.*")
            f = pd.infer_freq(idx)
        if f is None:
            return None
        return str(getattr(f, "freqstr", f))
    except (ValueError, TypeError):
        return None


def _match_multiindex_level(mi: pd.MultiIndex, single_idx: pd.Index) -> int | None:
    """Return MultiIndex level that aligns with 1-level `single_idx` (name-, dtype-, and equality-aware)."""
    denom_set = set(single_idx)
    if not denom_set:
        return None
    if single_idx.name is not None:
        for lvl in (0, 1):
            if mi.names[lvl] == single_idx.name:
                lvl_set = set(mi.get_level_values(lvl))
                if lvl_set & denom_set:
                    return lvl
    single_is_dt = pd.api.types.is_datetime64_any_dtype(single_idx)
    for lvl in (0, 1):
        lvl_vals = mi.get_level_values(lvl)
        if pd.api.types.is_datetime64_any_dtype(lvl_vals) == single_is_dt:
            if set(lvl_vals) == denom_set:
                return lvl
    lvl_order = (0, 1) if single_is_dt else (1, 0)
    for lvl in lvl_order:
        lvl_vals = mi.get_level_values(lvl)
        if pd.api.types.is_datetime64_any_dtype(lvl_vals) == single_is_dt:
            lvl_set = set(lvl_vals)
            if lvl_set and (lvl_set.issubset(denom_set) or denom_set.issubset(lvl_set)):
                return lvl
    for lvl in lvl_order:
        lvl_set = set(mi.get_level_values(lvl))
        if lvl_set and (lvl_set.issubset(denom_set) or denom_set.issubset(lvl_set)):
            return lvl
    for lvl in lvl_order:
        if set(mi.get_level_values(lvl)) & denom_set:
            return lvl
    return None


def safe_divide(
    numer: Union[pd.DataFrame, pd.Series],
    denom: Union[pd.DataFrame, pd.Series]
) -> Union[pd.DataFrame, pd.Series]:
    """
    Safely divides a DataFrame or Series by another, handling shape, column label, and index alignment.
    """
    denom = denom.replace(0, np.nan)

    if isinstance(numer, pd.Series) and isinstance(denom, pd.Series):
        if numer.index.equals(denom.index):
            return pd.Series(numer.values / denom.values, index=numer.index, name=numer.name).replace([np.inf, -np.inf], np.nan)
        if isinstance(numer.index, pd.MultiIndex) and denom.index.nlevels == 1:
            lvl = _match_multiindex_level(numer.index, denom.index)
            if lvl is not None:
                mapped = np.asarray(numer.index.get_level_values(lvl).map(denom), dtype="float64")
                return pd.Series(numer.values / mapped, index=numer.index, name=numer.name).replace([np.inf, -np.inf], np.nan)
        return numer.div(denom).replace([np.inf, -np.inf], np.nan)

    if isinstance(numer, pd.Series) and isinstance(denom, pd.DataFrame):
        if denom.shape[1] == 1:
            return safe_divide(numer, denom.iloc[:, 0])
        return denom.rdiv(numer, axis=0).replace([np.inf, -np.inf], np.nan)

    # numer is DataFrame
    if isinstance(denom, pd.Series):
        if numer.index.equals(denom.index):
            return numer.div(denom, axis=0).replace([np.inf, -np.inf], np.nan)
        if isinstance(numer.index, pd.MultiIndex) and denom.index.nlevels == 1:
            lvl = _match_multiindex_level(numer.index, denom.index)
            if lvl is not None:
                denom_aligned = pd.Series(
                    np.asarray(numer.index.get_level_values(lvl).map(denom), dtype="float64"),
                    index=numer.index,
                )
                return numer.div(denom_aligned, axis=0).replace([np.inf, -np.inf], np.nan)
        if denom.index.equals(numer.columns) or set(numer.columns).issubset(set(denom.index)):
            return numer.div(denom.reindex(numer.columns), axis=1).replace([np.inf, -np.inf], np.nan)
        return numer.div(denom.reindex(numer.index), axis=0).replace([np.inf, -np.inf], np.nan)

    def _divide_aligned_frames(num_df: pd.DataFrame, den_df: pd.DataFrame) -> pd.DataFrame:
        if num_df.columns.equals(den_df.columns):
            return (num_df / den_df).replace([np.inf, -np.inf], np.nan)
        if set(num_df.columns) == set(den_df.columns):
            return (num_df / den_df.reindex(columns=num_df.columns)).replace([np.inf, -np.inf], np.nan)
        if den_df.shape[1] == 1:
            return num_df.div(den_df.iloc[:, 0], axis=0).replace([np.inf, -np.inf], np.nan)
        if set(num_df.columns) & set(den_df.columns):
            return (num_df / den_df).replace([np.inf, -np.inf], np.nan)
        if num_df.shape == den_df.shape:
            return (num_df / den_df.values).replace([np.inf, -np.inf], np.nan)
        return (num_df / den_df).replace([np.inf, -np.inf], np.nan)

    # Both numer and denom are DataFrames
    if numer.index.equals(denom.index):
        return _divide_aligned_frames(numer, denom)

    # MultiIndex numer and 1-level denom
    if isinstance(numer.index, pd.MultiIndex) and denom.index.nlevels == 1:
        lvl = _match_multiindex_level(numer.index, denom.index)
        if lvl is not None:
            denom_reidx = denom.reindex(numer.index.get_level_values(lvl))
            denom_reidx.index = numer.index
            return _divide_aligned_frames(numer, denom_reidx)

    denom_reidx = denom.reindex(numer.index)
    return _divide_aligned_frames(numer, denom_reidx)
