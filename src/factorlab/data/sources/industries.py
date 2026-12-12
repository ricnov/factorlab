"""
Industry classification from SIC codes.

EDGAR gives every filer, alive or dead, a four-digit SIC code. That makes SIC
the only free industry label that also covers delisted companies (Yahoo's
sector field exists for survivors only and reflects today's business mix).

Two classifications ship with the package and need no download: the ten SIC
divisions and the Fama-French 12 industries. Finer Fama-French schemes (17,
30, 38, 48, 49 industries) are read from the Ken French data library with
:meth:`factorlab.data.sources.french.KenFrenchLibrary.industry_definitions`
and passed in through ``definitions``.
"""
from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "SIC_DIVISIONS",
    "FF12_DEFINITIONS",
    "parse_sic_definitions",
    "sic_to_industry",
]

_DEFINITION_COLUMNS = ["industry_id", "code", "name", "sic_start", "sic_end"]

# (code, name, first SIC, last SIC) - the official SIC manual divisions.
_SIC_DIVISION_ROWS: Tuple[Tuple[str, str, int, int], ...] = (
    ("Agric", "Agriculture, Forestry and Fishing", 100, 999),
    ("Mining", "Mining", 1000, 1499),
    ("Constr", "Construction", 1500, 1799),
    ("Manuf", "Manufacturing", 2000, 3999),
    ("Transp", "Transportation, Communications, Electric, Gas and Sanitary Services", 4000, 4999),
    ("Whlsl", "Wholesale Trade", 5000, 5199),
    ("Retail", "Retail Trade", 5200, 5999),
    ("Fin", "Finance, Insurance and Real Estate", 6000, 6799),
    ("Serv", "Services", 7000, 8999),
    ("Public", "Public Administration and Nonclassifiable", 9100, 9999),
)

# Fama-French 12 industries, as published in Siccodes12 of the Ken French data library.
# "Other" has no ranges of its own: it is every code not claimed above.
_FF12_ROWS: Tuple[Tuple[str, str, Tuple[Tuple[int, int], ...]], ...] = (
    ("NoDur", "Consumer NonDurables -- Food, Tobacco, Textiles, Apparel, Leather, Toys",
     ((100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989))),
    ("Durbl", "Consumer Durables -- Cars, TV's, Furniture, Household Appliances",
     ((2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716), (3750, 3751),
      (3792, 3792), (3900, 3939), (3990, 3999))),
    ("Manuf", "Manufacturing -- Machinery, Trucks, Planes, Off Furn, Paper, Com Printing",
     ((2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629), (3700, 3709),
      (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799), (3830, 3839), (3860, 3899))),
    ("Enrgy", "Oil, Gas, and Coal Extraction and Products", ((1200, 1399), (2900, 2999))),
    ("Chems", "Chemicals and Allied Products", ((2800, 2829), (2840, 2899))),
    ("BusEq", "Business Equipment -- Computers, Software, and Electronic Equipment",
     ((3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379))),
    ("Telcm", "Telephone and Television Transmission", ((4800, 4899),)),
    ("Utils", "Utilities", ((4900, 4949),)),
    ("Shops", "Wholesale, Retail, and Some Services (Laundries, Repair Shops)",
     ((5000, 5999), (7200, 7299), (7600, 7699))),
    ("Hlth", "Healthcare, Medical Equipment, and Drugs", ((2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099))),
    ("Money", "Finance", ((6000, 6999),)),
    ("Other", "Other -- Mines, Constr, BldMt, Trans, Hotels, Bus Serv, Entertainment", ()),
)


def _division_frame() -> pd.DataFrame:
    rows = [(i + 1, code, name, lo, hi) for i, (code, name, lo, hi) in enumerate(_SIC_DIVISION_ROWS)]
    return pd.DataFrame(rows, columns=_DEFINITION_COLUMNS)


def _ff12_frame() -> pd.DataFrame:
    rows: List[Tuple[Any, ...]] = []
    for i, (code, name, ranges) in enumerate(_FF12_ROWS, start=1):
        if not ranges:
            rows.append((i, code, name, np.nan, np.nan))
        rows.extend((i, code, name, lo, hi) for lo, hi in ranges)
    return pd.DataFrame(rows, columns=_DEFINITION_COLUMNS)


#: SIC divisions as a definitions table (``industry_id``, ``code``, ``name``, ``sic_start``, ``sic_end``).
SIC_DIVISIONS: pd.DataFrame = _division_frame()
#: Fama-French 12 industries as a definitions table.
FF12_DEFINITIONS: pd.DataFrame = _ff12_frame()

_HEADER = re.compile(r"^\s*(\d{1,2})\s+(\S+)\s+(.*\S)\s*$")
_RANGE = re.compile(r"^\s*(\d{4})\s*-\s*(\d{4})(?:\s+(.*\S))?\s*$")


def parse_sic_definitions(text: str) -> pd.DataFrame:
    """
    Parse a Ken French ``SiccodesNN.txt`` industry definition file.

    The file lists each industry as a header line (number, short code, long
    name) followed by its SIC ranges, one per line. An industry with no range
    (the catch-all "Other") is kept with NaN bounds.
    """
    rows: List[Tuple[Any, ...]] = []
    current: Optional[Tuple[int, str, str]] = None
    seen_range = True
    for line in text.replace("\r", "\n").split("\n"):
        if not line.strip():
            continue
        span = _RANGE.match(line)
        if span and current is not None:
            rows.append((*current, int(span.group(1)), int(span.group(2))))
            seen_range = True
            continue
        header = _HEADER.match(line)
        if header:
            if current is not None and not seen_range:
                rows.append((*current, np.nan, np.nan))
            current = (int(header.group(1)), header.group(2), header.group(3))
            seen_range = False
    if current is not None and not seen_range:
        rows.append((*current, np.nan, np.nan))
    if not rows:
        raise ValueError("No industry definitions found in the text.")
    return pd.DataFrame(rows, columns=_DEFINITION_COLUMNS)


def sic_to_industry(
    sic: Any,
    scheme: str = "ff12",
    definitions: Optional[pd.DataFrame] = None,
    unclassified: Optional[str] = None,
) -> pd.Series:
    """
    Map SIC codes to industry codes.

    Parameters
    ----------
    sic : scalar, sequence or pd.Series
        Four-digit SIC codes (numbers or digit strings; NaN stays NaN).
    scheme : {"ff12", "division"}
        Built-in classification, ignored when ``definitions`` is given.
    definitions : pd.DataFrame, optional
        A definitions table, for instance from
        ``KenFrenchLibrary().industry_definitions(49)``.
    unclassified : str, optional
        Label for codes no range covers. By default they go to the scheme's
        catch-all industry (the one called ``Other``) when it has one, as in
        Fama and French's own assignment, and are NaN otherwise.

    Returns
    -------
    pd.Series
        Industry short codes (``"BusEq"``, ``"Money"``, ...), same index as the input.
    """
    if definitions is None:
        builtin = {"ff12": FF12_DEFINITIONS, "division": SIC_DIVISIONS}
        if scheme not in builtin:
            raise ValueError(
                f"Unknown scheme {scheme!r}. Built in: {sorted(builtin)}. For other Fama-French schemes pass "
                "definitions=KenFrenchLibrary().industry_definitions(n)."
            )
        definitions = builtin[scheme]
    missing = set(_DEFINITION_COLUMNS) - set(definitions.columns)
    if missing:
        raise ValueError(f"definitions is missing column(s): {sorted(missing)}")

    series = sic if isinstance(sic, pd.Series) else pd.Series(np.atleast_1d(sic))
    codes = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)

    ranges = definitions.dropna(subset=["sic_start", "sic_end"]).sort_values("sic_start", kind="mergesort")
    starts = ranges["sic_start"].to_numpy(dtype=float)
    ends = ranges["sic_end"].to_numpy(dtype=float)
    labels = ranges["code"].to_numpy(dtype=object)

    if unclassified is None:
        catch_all = definitions.loc[definitions["code"].astype(str).str.lower() == "other", "code"]
        fallback: Any = catch_all.iloc[0] if len(catch_all) else np.nan
    else:
        fallback = unclassified

    out = np.full(len(codes), np.nan, dtype=object)
    valid = np.isfinite(codes)
    if valid.any() and len(starts):
        position = np.searchsorted(starts, codes[valid], side="right") - 1
        inside = (position >= 0) & (codes[valid] <= ends[np.clip(position, 0, len(ends) - 1)])
        resolved = np.where(inside, labels[np.clip(position, 0, len(labels) - 1)], fallback)
        out[valid] = resolved
    elif valid.any():
        out[valid] = fallback
    return pd.Series(out, index=series.index, name="industry", dtype=object)
