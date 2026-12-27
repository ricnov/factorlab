"""
The holdings file: what the account holds, read strictly, because a number read wrongly becomes a wrong order.
"""
from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import pandas as pd

__all__ = ["Holdings", "read_holdings", "parse_number", "split_suspects"]

_TICKER = {"ticker", "symbol", "titolo", "simbolo"}
_SHARES = {"shares", "quantity", "qty", "quantita", "quantità"}
_COST = {"avg_cost", "average_cost", "avg_price", "prezzo_medio", "pmc"}
_WORDS = {"name", "note", "notes", "nome", "note_"}
_CASH = re.compile(r"^(CASH|LIQUIDITA|LIQUIDITÀ)(?:[._\- ]?([A-Z]{3}))?$")


@dataclass
class Holdings:
    """
    ``shares`` and ``avg_cost`` by ticker (average purchase cost per share in the account's currency, NaN if not
    given) and ``cash`` by currency.
    """

    shares: pd.Series
    avg_cost: pd.Series
    cash: Dict[str, float] = field(default_factory=dict)
    source: str = ""

    @property
    def empty(self) -> bool:
        return len(self.shares) == 0


def parse_number(text: Any, decimal_comma: bool = False) -> float:
    """
    A number as typed in a spreadsheet: ``1234.56``, ``1,234.56`` or, with ``decimal_comma``, ``1.234,56``.

    Refuses what could be read two ways, such as ``1,234`` without the flag.
    """
    raw = re.sub(r"[\s\u00a0\u202f]", "", str(text)).lstrip("€$").rstrip("€$")
    if decimal_comma:
        if not re.fullmatch(r"[+-]?(\d{1,3}(\.\d{3})+|\d+)(,\d+)?", raw):
            raise ValueError(f"cannot read the number {text!r} (this file uses the comma as decimal sign)")
        return float(raw.replace(".", "").replace(",", "."))
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+\.\d+", raw):
        return float(raw.replace(",", ""))
    if not re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)", raw):
        raise ValueError(f"cannot read the number {text!r}; write it as 1234.56")
    return float(raw)


def read_holdings(source: Union[str, Path], account_currency: str = "EUR") -> Holdings:
    """
    Read a holdings file: ``ticker,shares,avg_cost`` with a ``CASH,1234.56`` row (``avg_cost`` may be left out).

    Tickers as on Yahoo Finance (``ENEL.MI``, ``AAPL``, ``VUAA.MI``). ``CASH`` is money in the account's currency,
    ``CASH.USD`` dollars. A file with semicolons, as spreadsheets save it in Italy, is read with decimal commas.
    Lines that start with ``#`` are notes. Purchases of one share on several lines are added up, at their average
    cost. Anything else that is not understood is an error, never skipped.
    """
    path = Path(source)
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:                      # "Titolo;Quantità" as Excel saves it without the UTF-8 option
        try:
            text = data.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: this is not a plain text file. In a spreadsheet choose 'Save as' and the type 'CSV UTF-8'.") from exc
    if "\x00" in text:
        raise ValueError(f"{path}: this is not a plain text file. In a spreadsheet choose 'Save as' and the type 'CSV UTF-8'.")
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path}: the holdings file is empty. An account with only cash has the line CASH,1234.56.")
    separator = ";" if ";" in lines[0] else ("\t" if "\t" in lines[0] else ",")
    comma = separator == ";" and not any(re.search(r";\s*[+-]?\d+\.\d{1,2}(;|$)", l) or re.search(r"\d\.\d{4,}", l) for l in lines)
    rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=separator))
    header = [c.strip().lower().replace(" ", "_") for c in rows[0]]
    if not (set(header) & _TICKER and set(header) & _SHARES):
        raise ValueError(f"{path}: the first line must name the columns, for example ticker,shares,avg_cost; it is {lines[0]!r}.")
    known = _TICKER | _SHARES | _COST | _WORDS
    odd = [c for c in header if c and c not in known]
    if odd:
        raise ValueError(f"{path}: unknown column(s) {', '.join(odd)}. Use ticker, shares, avg_cost and, if you like, name or note.")
    i_t = next(i for i, c in enumerate(header) if c in _TICKER)
    i_s = next(i for i, c in enumerate(header) if c in _SHARES)
    i_c = next((i for i, c in enumerate(header) if c in _COST), None)
    words = [i for i, c in enumerate(header) if c in _WORDS]
    has_comma = any(re.search(r"\d,\d", c) for row in rows[1:] for c in row)

    def read(text: str, thousands_likely: bool) -> float:
        """A number of the file; ``1.500`` is refused where it may mean 1500 as well as 1.5."""
        value = parse_number(text, comma)
        if re.fullmatch(r"[+-]?[1-9]\d{0,2}\.\d{3}", re.sub(r"\s", "", text)) and (not has_comma if comma else thousands_likely):
            plain = re.sub(r"\s", "", text)
            raise ValueError(f"{plain} can mean {plain.replace('.', '')} or {float(plain):g}; write it without a point, or with two decimals")
        return value

    shares: Dict[str, float] = {}
    paid: Dict[str, float] = {}
    cash: Dict[str, float] = {}
    problems: List[str] = []
    for number, row in enumerate(rows[1:], start=2):
        cells = [c.strip() for c in row]
        if not any(cells):
            continue
        ticker = cells[i_t].upper() if i_t < len(cells) else ""
        try:
            if not ticker:
                raise ValueError("no ticker")
            if any(cells[len(header):]):
                raise ValueError(
                    "more values than columns; a decimal comma splits a number in a file with commas. Write 1234.56, or put semicolons between the columns"
                )
            if separator == "," and any(re.fullmatch(r"\d+", cells[i]) for i in words if i < len(cells)):
                raise ValueError("a note made only of digits looks like the end of a number with a decimal comma. Write 1234.56, or put semicolons between the columns")
            amount = read(cells[i_s] if i_s < len(cells) else "", True)
            match = _CASH.match(ticker)
            if match:
                if i_c is not None and i_c < len(cells) and cells[i_c]:
                    raise ValueError("a CASH row has one amount and no average cost; a decimal comma splits a number in a file with commas")
                currency = match.group(2) or account_currency.upper()
                if amount < 0.0:
                    raise ValueError("negative cash; this account cannot borrow")
                cash[currency] = cash.get(currency, 0.0) + amount
                continue
            if not math.isfinite(amount) or amount < 0.0:
                raise ValueError("a negative number of shares; the account is long only")
            if amount == 0.0:
                continue
            cost = float("nan")
            if i_c is not None and i_c < len(cells) and cells[i_c]:
                cost = read(cells[i_c], False)
                if cost <= 0.0:
                    raise ValueError("the average cost must be positive")
            shares[ticker] = shares.get(ticker, 0.0) + amount
            paid[ticker] = paid.get(ticker, 0.0) + amount * cost
        except ValueError as exc:
            problems.append(f"line {number} ({separator.join(row)}): {exc}")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    s = pd.Series(shares, dtype=float).rename("shares")
    return Holdings(
        shares=s,
        avg_cost=(pd.Series(paid, dtype=float) / s).rename("avg_cost") if len(s) else pd.Series(dtype=float, name="avg_cost"),
        cash=cash,
        source=str(path),
    )


def shares_after_split(shares: float, ratio: float) -> float:
    """
    What ``shares`` become with ``ratio`` new ones for each old one: whole shares, the bank pays the fraction in cash.

    A ratio read from two rounded prices is a little off, and 299.99 is not 299 shares: one that is close to a ratio of
    small whole numbers is taken as that. Holdings that are no whole number keep their fractions.
    """
    n, up = float(shares), float(ratio) >= 1.0
    if n != math.floor(n):
        return n * float(ratio)
    near = Fraction(float(ratio) if up else 1.0 / float(ratio)).limit_denominator(50)
    exact = near if up else 1 / near
    return float(math.floor(int(n) * exact)) if abs(float(exact) / float(ratio) - 1.0) < 5e-4 else float(math.floor(n * float(ratio) + 1e-6))


def split_suspects(before: Mapping[str, float], now: Mapping[str, float], tolerance: float = 0.15) -> Dict[str, float]:
    """
    Shares whose old price now reads differently: ``before`` holds the closes a past run saw on its day, ``now`` the
    closes today's data give for the same day. Data providers restate past prices after a split, so the ratio of the
    two is the number of new shares for each old one. Returns the ratios that differ from one by ``tolerance``.
    """
    out = {}
    for t, p in before.items():
        q: Optional[float] = now.get(t)
        if q is not None and float(p) > 0.0 and float(q) > 0.0:
            ratio = float(p) / float(q)
            if abs(math.log(ratio)) > math.log(1.0 + float(tolerance)):
                out[str(t)] = ratio
    return out
