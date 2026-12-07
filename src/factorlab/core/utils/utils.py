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


def _match_multiindex_level(mi: pd.MultiIndex, single_idx: pd.Index) -> int | None:
    """Return MultiIndex level (preferring 1 then 0) that aligns with 1-level `single_idx` (including OOS subsets)."""
    denom_set = set(single_idx)
    if not denom_set:
        return None
    for lvl in (1, 0):
        lvl_set = set(mi.get_level_values(lvl))
        if lvl_set and (lvl_set.issubset(denom_set) or denom_set.issubset(lvl_set)):
            return lvl
    for lvl in (1, 0):
        if set(mi.get_level_values(lvl)) & denom_set:
            return lvl
    return None


def safe_divide(
    numer: Union[pd.DataFrame, pd.Series],
    denom: Union[pd.DataFrame, pd.Series]
) -> Union[pd.DataFrame, pd.Series]:
    """
    Safely divides a DataFrame or Series by another, handling shape and index alignment.
    """
    # Ensure division by zero is handled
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
        if denom.index.equals(numer.columns):
            return numer.div(denom, axis=1).replace([np.inf, -np.inf], np.nan)
        return numer.div(denom.reindex(numer.index), axis=0).replace([np.inf, -np.inf], np.nan)

    # Both numer and denom are DataFrames
    if numer.index.equals(denom.index):
        if numer.columns.equals(denom.columns):
            return (numer / denom).replace([np.inf, -np.inf], np.nan)
        if denom.shape[1] == 1:
            return numer.div(denom.iloc[:, 0], axis=0).replace([np.inf, -np.inf], np.nan)
        if numer.shape == denom.shape:
            return (numer / denom.values).replace([np.inf, -np.inf], np.nan)
        return (numer / denom).replace([np.inf, -np.inf], np.nan)

    # MultiIndex numer and 1-level denom
    if isinstance(numer.index, pd.MultiIndex) and denom.index.nlevels == 1:
        lvl = _match_multiindex_level(numer.index, denom.index)
        if lvl is not None:
            denom_reidx = denom.reindex(numer.index.get_level_values(lvl))
            denom_reidx.index = numer.index
            if denom_reidx.shape[1] == 1:
                return numer.div(denom_reidx.iloc[:, 0], axis=0).replace([np.inf, -np.inf], np.nan)
            if numer.columns.equals(denom_reidx.columns):
                return (numer / denom_reidx).replace([np.inf, -np.inf], np.nan)
            if numer.shape == denom_reidx.shape:
                return (numer / denom_reidx.values).replace([np.inf, -np.inf], np.nan)

    denom_reidx = denom.reindex(numer.index)
    if denom_reidx.shape[1] == 1:
        return numer.div(denom_reidx.iloc[:, 0], axis=0)
    if numer.columns.equals(denom_reidx.columns):
        return numer / denom_reidx
    if numer.shape == denom_reidx.shape:
        return numer / denom_reidx.values
    return numer / denom_reidx


