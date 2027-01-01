"""
Industry classification from SIC codes.

EDGAR gives every filer, alive or dead, a four-digit SIC code. That makes SIC
the only free industry label that also covers delisted companies (Yahoo's
sector field exists for survivors only and reflects today's business mix).

Three classifications ship with the package and need no download: the ten SIC
divisions and the Fama-French 12 and 49 industries. The other Fama-French
schemes (17, 30, 38 and 48 industries) are read from the Ken French data
library with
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
    "FF49_DEFINITIONS",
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

# Fama-French 49 industries, as published in Siccodes49 of the Ken French data library; ranges that follow one
# another within an industry are joined. Codes outside every range go to "Other", as in the authors' assignment.
_FF49_ROWS: Tuple[Tuple[str, str, Tuple[Tuple[int, int], ...]], ...] = (
    ("Agric", "Agriculture", ((100, 299), (700, 799), (910, 919), (2048, 2048))),
    ("Food", "Food Products", ((2000, 2046), (2050, 2063), (2070, 2079), (2090, 2092), (2095, 2095), (2098, 2099))),
    ("Soda", "Candy & Soda", ((2064, 2068), (2086, 2087), (2096, 2097))),
    ("Beer", "Beer & Liquor", ((2080, 2080), (2082, 2085))),
    ("Smoke", "Tobacco Products", ((2100, 2199),)),
    ("Toys", "Recreation", ((920, 999), (3650, 3652), (3732, 3732), (3930, 3931), (3940, 3949))),
    ("Fun", "Entertainment",
     ((7800, 7833), (7840, 7841), (7900, 7900), (7910, 7911), (7920, 7933), (7940, 7949), (7980, 7980), (7990, 7999))),
    ("Books", "Printing and Publishing", ((2700, 2749), (2770, 2771), (2780, 2799))),
    ("Hshld", "Consumer Goods",
     ((2047, 2047), (2391, 2392), (2510, 2519), (2590, 2599), (2840, 2844), (3160, 3161), (3170, 3172), (3190, 3199),
      (3229, 3231), (3260, 3260), (3262, 3263), (3269, 3269), (3630, 3639), (3750, 3751), (3800, 3800), (3860, 3861),
      (3870, 3873), (3910, 3911), (3914, 3915), (3960, 3962), (3991, 3991), (3995, 3995))),
    ("Clths", "Apparel", ((2300, 2390), (3020, 3021), (3100, 3111), (3130, 3131), (3140, 3151), (3963, 3965))),
    ("Hlth", "Healthcare", ((8000, 8099),)),
    ("MedEq", "Medical Equipment", ((3693, 3693), (3840, 3851))),
    ("Drugs", "Pharmaceutical Products", ((2830, 2831), (2833, 2836))),
    ("Chems", "Chemicals", ((2800, 2829), (2850, 2879), (2890, 2899))),
    ("Rubbr", "Rubber and Plastic Products", ((3031, 3031), (3041, 3041), (3050, 3053), (3060, 3099))),
    ("Txtls", "Textiles", ((2200, 2284), (2290, 2295), (2297, 2299), (2393, 2395), (2397, 2399))),
    ("BldMt", "Construction Materials",
     ((800, 899), (2400, 2439), (2450, 2459), (2490, 2499), (2660, 2661), (2950, 2952), (3200, 3200), (3210, 3211),
      (3240, 3241), (3250, 3259), (3261, 3261), (3264, 3264), (3270, 3275), (3280, 3281), (3290, 3293), (3295, 3299),
      (3420, 3433), (3440, 3442), (3446, 3446), (3448, 3452), (3490, 3499), (3996, 3996))),
    ("Cnstr", "Construction", ((1500, 1511), (1520, 1549), (1600, 1799))),
    ("Steel", "Steel Works Etc",
     ((3300, 3300), (3310, 3317), (3320, 3325), (3330, 3341), (3350, 3357), (3360, 3379), (3390, 3399))),
    ("FabPr", "Fabricated Products", ((3400, 3400), (3443, 3444), (3460, 3479))),
    ("Mach", "Machinery", ((3510, 3536), (3538, 3538), (3540, 3569), (3580, 3582), (3585, 3586), (3589, 3599))),
    ("ElcEq", "Electrical Equipment",
     ((3600, 3600), (3610, 3613), (3620, 3621), (3623, 3629), (3640, 3646), (3648, 3649), (3660, 3660), (3690, 3692),
      (3699, 3699))),
    ("Autos", "Automobiles and Trucks",
     ((2296, 2296), (2396, 2396), (3010, 3011), (3537, 3537), (3647, 3647), (3694, 3694), (3700, 3700), (3710, 3711),
      (3713, 3716), (3790, 3792), (3799, 3799))),
    ("Aero", "Aircraft", ((3720, 3721), (3723, 3725), (3728, 3729))),
    ("Ships", "Shipbuilding, Railroad Equipment", ((3730, 3731), (3740, 3743))),
    ("Guns", "Defense", ((3480, 3489), (3760, 3769), (3795, 3795))),
    ("Gold", "Precious Metals", ((1040, 1049),)),
    ("Mines", "Non-Metallic and Industrial Metal Mining", ((1000, 1039), (1050, 1119), (1400, 1499))),
    ("Coal", "Coal", ((1200, 1299),)),
    ("Oil", "Petroleum and Natural Gas",
     ((1300, 1300), (1310, 1339), (1370, 1382), (1389, 1389), (2900, 2912), (2990, 2999))),
    ("Util", "Utilities", ((4900, 4900), (4910, 4911), (4920, 4925), (4930, 4932), (4939, 4942))),
    ("Telcm", "Communication", ((4800, 4800), (4810, 4813), (4820, 4822), (4830, 4841), (4880, 4892), (4899, 4899))),
    ("PerSv", "Personal Services",
     ((7020, 7021), (7030, 7033), (7200, 7200), (7210, 7212), (7214, 7217), (7219, 7221), (7230, 7231), (7240, 7241),
      (7250, 7251), (7260, 7299), (7395, 7395), (7500, 7500), (7510, 7515), (7520, 7549), (7600, 7600), (7620, 7620),
      (7622, 7623), (7629, 7631), (7640, 7641), (7690, 7699), (8100, 8499), (8600, 8699), (8800, 8899))),
    ("BusSv", "Business Services",
     ((2750, 2759), (3993, 3993), (4220, 4229), (7218, 7218), (7300, 7300), (7310, 7342), (7349, 7353), (7359, 7369),
      (7374, 7374), (7376, 7385), (7389, 7394), (7396, 7397), (7399, 7399), (7519, 7519), (8700, 8700), (8710, 8713),
      (8720, 8721), (8730, 8734), (8740, 8748), (8900, 8911), (8920, 8999))),
    ("Hardw", "Computers", ((3570, 3579), (3680, 3689), (3695, 3695))),
    ("Softw", "Computer Software", ((7370, 7373), (7375, 7375))),
    ("Chips", "Electronic Equipment", ((3622, 3622), (3661, 3666), (3669, 3679), (3810, 3810), (3812, 3812))),
    ("LabEq", "Measuring and Control Equipment", ((3811, 3811), (3820, 3827), (3829, 3839))),
    ("Paper", "Business Supplies", ((2520, 2549), (2600, 2639), (2670, 2699), (2760, 2761), (3950, 3955))),
    ("Boxes", "Shipping Containers", ((2440, 2449), (2640, 2659), (3220, 3221), (3410, 3412))),
    ("Trans", "Transportation",
     ((4000, 4013), (4040, 4049), (4100, 4100), (4110, 4121), (4130, 4131), (4140, 4142), (4150, 4151), (4170, 4173),
      (4190, 4200), (4210, 4219), (4230, 4231), (4240, 4249), (4400, 4700), (4710, 4712), (4720, 4749), (4780, 4780),
      (4782, 4785), (4789, 4789))),
    ("Whlsl", "Wholesale",
     ((5000, 5000), (5010, 5015), (5020, 5023), (5030, 5060), (5063, 5065), (5070, 5078), (5080, 5088), (5090, 5094),
      (5099, 5100), (5110, 5113), (5120, 5122), (5130, 5172), (5180, 5182), (5190, 5199))),
    ("Rtail", "Retail",
     ((5200, 5200), (5210, 5231), (5250, 5251), (5260, 5261), (5270, 5271), (5300, 5300), (5310, 5311), (5320, 5320),
      (5330, 5331), (5334, 5334), (5340, 5349), (5390, 5400), (5410, 5412), (5420, 5469), (5490, 5500), (5510, 5579),
      (5590, 5700), (5710, 5722), (5730, 5736), (5750, 5799), (5900, 5900), (5910, 5912), (5920, 5932), (5940, 5990),
      (5992, 5995), (5999, 5999))),
    ("Meals", "Restaurants, Hotels, Motels",
     ((5800, 5829), (5890, 5899), (7000, 7000), (7010, 7019), (7040, 7049), (7213, 7213))),
    ("Banks", "Banking",
     ((6000, 6000), (6010, 6036), (6040, 6062), (6080, 6082), (6090, 6100), (6110, 6113), (6120, 6179), (6190, 6199))),
    ("Insur", "Insurance", ((6300, 6300), (6310, 6331), (6350, 6351), (6360, 6361), (6370, 6379), (6390, 6411))),
    ("RlEst", "Real Estate",
     ((6500, 6500), (6510, 6510), (6512, 6515), (6517, 6532), (6540, 6541), (6550, 6553), (6590, 6599), (6610, 6611))),
    ("Fin", "Trading",
     ((6200, 6299), (6700, 6700), (6710, 6726), (6730, 6733), (6740, 6779), (6790, 6795), (6798, 6799))),
    ("Other", "Almost Nothing", ((4950, 4961), (4970, 4971), (4990, 4991))),
)


def _division_frame() -> pd.DataFrame:
    rows = [(i + 1, code, name, lo, hi) for i, (code, name, lo, hi) in enumerate(_SIC_DIVISION_ROWS)]
    return pd.DataFrame(rows, columns=_DEFINITION_COLUMNS)


def _fama_french_frame(table: Tuple[Tuple[str, str, Tuple[Tuple[int, int], ...]], ...]) -> pd.DataFrame:
    rows: List[Tuple[Any, ...]] = []
    for i, (code, name, ranges) in enumerate(table, start=1):
        if not ranges:
            rows.append((i, code, name, np.nan, np.nan))
        rows.extend((i, code, name, lo, hi) for lo, hi in ranges)
    return pd.DataFrame(rows, columns=_DEFINITION_COLUMNS)


#: SIC divisions as a definitions table (``industry_id``, ``code``, ``name``, ``sic_start``, ``sic_end``).
SIC_DIVISIONS: pd.DataFrame = _division_frame()
#: Fama-French 12 industries as a definitions table.
FF12_DEFINITIONS: pd.DataFrame = _fama_french_frame(_FF12_ROWS)
#: Fama-French 49 industries as a definitions table.
FF49_DEFINITIONS: pd.DataFrame = _fama_french_frame(_FF49_ROWS)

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
    scheme : {"ff12", "ff49", "division"}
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
        builtin = {"ff12": FF12_DEFINITIONS, "ff49": FF49_DEFINITIONS, "division": SIC_DIVISIONS}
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
