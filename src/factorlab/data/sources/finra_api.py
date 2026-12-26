"""
FINRA's official query API: daily short-sale volume and twice-monthly short interest, for chosen symbols.

:class:`FinraApiClient` gives the tables of :class:`~factorlab.data.sources.finra.FinraClient` (same columns, same
index) from ``api.finra.org`` instead of the files of FINRA's website. It asks for the symbols of a panel only, so
a panel of S&P 500 members needs one short request per date where the file route downloads every listed symbol.

Credential
----------
A free "Public" credential, made in the API Console of FINRA Gateway. It has two parts, read from the environment
variables ``FINRA_API_CLIENT_ID`` and ``FINRA_API_CLIENT_SECRET``: the client ID is given by the console, and the
secret is a password its owner chooses through a link that FINRA sends by e-mail. The link expires after 24 hours,
and the secret after one year; both are renewed with "Reset" in the console. The client exchanges the pair for a
token, keeps the token in memory until it expires, and never writes either to disk or into a message.

What the API holds (read from its list of dates on 26 December 2026)
--------------------------------------------------------------------
* **Short interest** (``consolidatedShortInterest``): 216 settlement dates, from 29 December 2017 to 15 December
  2026, the same history as the files. (The dataset's own description says "one rolling year".)
* **Daily short-sale volume** (``regShoDaily``): ONE ROLLING YEAR, 251 trade dates from 26 December 2025 to 24
  December 2026. Every day the oldest date disappears. What this client has downloaded stays in its store, so a
  store that is updated at least once a year keeps growing into a longer history.

Differences from the files
--------------------------
The API has one row per symbol AND reporting facility in the daily dataset; the rows of a day are added up here,
which is what FINRA's consolidated file does. Dates come from the API's own list, so a day it does not hold is
never requested.

Terms of use
------------
FINRA's API terms and its specific terms for equity data (https://developer.finra.org/specific-terms-equity-data,
read on 26 December 2026 through a tool that quotes the page) allow the datasets of the ``otcMarket`` group for
one's own non-commercial personal or professional use, and derived data; FINRA has to be named as owner and source
when data is passed on. Read them before use: nothing here is legal advice. Documented limits: 5,000 records and 3
MB per answer, 1,200 requests a minute, 10 GB a month for a Public credential.

References
----------
* FINRA, "API documentation", https://developer.finra.org/docs
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import pandas as pd

from factorlab.data.sources._http import DataSourceError, HttpClient, default_cache_dir
from factorlab.data.sources.finra import (
    _VOLUME_COLUMNS,
    FinraClient,
    _interest_panel,
    _interest_table,
    _volume_panel,
    _wanted,
    finra_settlement_dates,
    finra_short_panel,
    short_interest_available_date,
    ticker_to_finra_symbol,
)
from factorlab.data.universe.point_in_time import _ts

__all__ = [
    "FINRA_API_CLIENT_ID_ENV",
    "FINRA_API_CLIENT_SECRET_ENV",
    "FINRA_API_URL",
    "FINRA_TOKEN_URL",
    "FinraApiClient",
]

FINRA_API_URL = "https://api.finra.org"
FINRA_TOKEN_URL = "https://ews.fip.finra.org/fip/rest/ews/oauth2/access_token?grant_type=client_credentials"
FINRA_API_CLIENT_ID_ENV = "FINRA_API_CLIENT_ID"
FINRA_API_CLIENT_SECRET_ENV = "FINRA_API_CLIENT_SECRET"

_GROUP = "otcMarket"
_PAGE = 5000                     # records per answer, FINRA's maximum
_SYMBOLS_PER_REQUEST = 500       # a symbol has at most five facility rows a day, so the answer fits one page
_TOKEN_MARGIN = 60.0             # seconds before its expiry at which a token is renewed
_FIRST_REPORT = pd.Timestamp("2017-12-29")       # first settlement date the API holds


class _Dataset(NamedTuple):
    name: str
    date: str
    symbol: str
    fields: Tuple[str, ...]


_DATASETS: Dict[str, _Dataset] = {
    "short_volume": _Dataset(
        "regShoDaily", "tradeReportDate", "securitiesInformationProcessorSymbolIdentifier",
        ("tradeReportDate", "securitiesInformationProcessorSymbolIdentifier", "reportingFacilityCode", "marketCode",
         "shortParQuantity", "shortExemptParQuantity", "totalParQuantity"),
    ),
    "short_interest": _Dataset(
        "consolidatedShortInterest", "settlementDate", "symbolCode",
        ("settlementDate", "symbolCode", "issueName", "marketClassCode", "currentShortPositionQuantity",
         "previousShortPositionQuantity", "averageDailyVolumeQuantity", "daysToCoverQuantity", "stockSplitFlag",
         "revisionFlag", "changePercent"),
    ),
}


def _dataset(kind: str) -> _Dataset:
    if kind not in _DATASETS:
        raise ValueError(f"kind must be 'short_volume' or 'short_interest', got {kind!r}.")
    return _DATASETS[kind]


def _short_volume_table(rows: Sequence[Sequence[Any]], columns: Sequence[str]) -> pd.DataFrame:
    """Facility rows of one day added up per symbol, in the columns of ``parse_finra_short_volume``."""
    if not rows:
        return pd.DataFrame({name: pd.Series(dtype="datetime64[ns]" if name == "date" else object if name in ("symbol", "market")
                                             else "float64") for name in _VOLUME_COLUMNS})
    table = pd.DataFrame(list(rows), columns=list(columns))
    symbol = table["securitiesInformationProcessorSymbolIdentifier"].astype(str)
    twice = pd.MultiIndex.from_arrays([symbol, table["reportingFacilityCode"], table["marketCode"]]).duplicated()
    if twice.any():
        raise DataSourceError(f"FINRA's API returned the row of {symbol[twice].iloc[0]!r} twice for one facility and day; "
                              "its pages overlap. Nothing was stored; ask again.")
    # One spelling for every symbol, that of the daily file.
    spelled = {code: ticker_to_finra_symbol(code, "daily") for code in symbol.unique()}
    work = pd.DataFrame({
        "date": pd.to_datetime(table["tradeReportDate"]).to_numpy().astype("datetime64[ns]"),
        "symbol": symbol.map(spelled).to_numpy(dtype=object),
        "short_volume": pd.to_numeric(table["shortParQuantity"], errors="coerce").to_numpy(dtype="float64"),
        "short_exempt_volume": pd.to_numeric(table["shortExemptParQuantity"], errors="coerce").to_numpy(dtype="float64"),
        "total_volume": pd.to_numeric(table["totalParQuantity"], errors="coerce").to_numpy(dtype="float64"),
        "market": table["marketCode"].fillna("").astype(str).to_numpy(dtype=object),
    })
    keys, amounts = ["date", "symbol"], ["short_volume", "short_exempt_volume", "total_volume"]
    unknown = work[amounts].isna().groupby([work["date"], work["symbol"]]).any()
    out = work.groupby(keys)[amounts].sum().mask(unknown)     # a facility without a number: the day's sum is unknown, not smaller
    out["market"] = work.sort_values("market").groupby(keys)["market"].agg(",".join)
    return out.reset_index()[_VOLUME_COLUMNS]


def _short_interest_table(rows: Sequence[Sequence[Any]], columns: Sequence[str]) -> pd.DataFrame:
    fields = {name: ["" if row[i] is None else str(row[i]).strip() for row in rows] for i, name in enumerate(columns)}
    return _interest_table(fields, len(rows))


_TABLES: Dict[str, Callable[[Sequence[Sequence[Any]], Sequence[str]], pd.DataFrame]] = {
    "short_volume": _short_volume_table, "short_interest": _short_interest_table}


class _Answer(NamedTuple):
    """What the API said about one date, and when."""

    asked: Optional[Set[str]]          # the symbols asked for; None: all
    rows: List[List[Any]]
    taken: pd.Timestamp                # the day the (oldest part of the) answer was given
    seconds: float                     # the same as clock time


class FinraApiClient:
    """
    Reader of FINRA's query API for the daily short-sale volume and the short interest of chosen symbols.

    The answer for each date is kept gzip-compressed under ``<cache_dir>/finra/api`` together with the list of
    symbols it was asked for. Asking again costs no request; asking for more symbols requests the new ones only.
    An answer taken before its date was final (three days for the volume, 45 for the short interest, as for the
    files) is asked again after ``recent_max_age_hours``, however old it is by then. Dates that the API no longer
    serves are read from the store, and so is everything else when the API cannot be reached: a refresh that
    fails, or that returns nothing for a date with stored rows, never takes away what is there.

    Parameters
    ----------
    client_id, client_secret : str, optional
        The credential. Default: the environment variables ``FINRA_API_CLIENT_ID`` and
        ``FINRA_API_CLIENT_SECRET``.
    cache_dir : str, Path, False or None
        Where answers are kept. ``None`` uses ``$FACTORLAB_CACHE_DIR`` or ``~/.cache/factorlab``; ``False`` keeps
        nothing.
    http : HttpClient, optional
        Pre-configured transport (tests inject one). Its own cache is not used.
    min_interval : float
        Seconds between two requests (default 0.25; FINRA allows 20 a second).
    recent_max_age_hours : float
        Hours a stored answer for a date that is not final, and the API's list of dates, are reused.
    today : date-like, optional
        The current date (default: now in New York).
    offline : bool
        Read the store only and make no request: for a machine without the credential that was given a copy of
        ``<cache_dir>/finra/api``. What the store lacks is missing from the result, with a warning.

    Attributes
    ----------
    n_requests : int
        Requests for data or lists of dates made so far (token requests excluded).
    stale_ : list of (str, pd.Timestamp)
        Dates whose last refresh failed: the stored copy was used.
    """

    _FINAL_AFTER_DAYS = FinraClient._FINAL_AFTER_DAYS
    _LATE_DAYS = 4                     # a date that is not there this many days after it was due is missing, not just late

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        cache_dir: Union[str, Path, bool, None] = None,
        http: Optional[HttpClient] = None,
        min_interval: float = 0.25,
        recent_max_age_hours: float = 6.0,
        today: Optional[Any] = None,
        offline: bool = False,
    ):
        if min_interval < 0:
            raise ValueError(f"min_interval must be >= 0, got {min_interval!r}.")
        if recent_max_age_hours < 0:
            raise ValueError(f"recent_max_age_hours must be >= 0, got {recent_max_age_hours!r}.")
        self._client_id = (client_id if client_id is not None else os.environ.get(FINRA_API_CLIENT_ID_ENV, "")).strip()
        self._client_secret = (client_secret if client_secret is not None
                               else os.environ.get(FINRA_API_CLIENT_SECRET_ENV, "")).strip()
        if cache_dir is False:
            self.cache_dir: Optional[Path] = None
        elif cache_dir is None or cache_dir is True:
            self.cache_dir = default_cache_dir() / "finra" / "api"
        else:
            self.cache_dir = Path(cache_dir).expanduser() / "finra" / "api"
        self.http = http or HttpClient(user_agent="python-factorlab", cache_dir=False, min_interval=float(min_interval))
        self.recent_max_age = float(recent_max_age_hours) * 3600.0
        self._today = _ts(today) if today is not None else None
        if today is not None and self._today is pd.NaT:
            raise ValueError(f"today is not a date: {today!r}.")
        self.offline = bool(offline)
        if self.offline and self.cache_dir is None:
            raise ValueError("offline=True reads the store, and cache_dir=False says that there is none.")
        self._token: Optional[Tuple[str, float]] = None                       # token, time.monotonic() of its expiry
        self._dates: Dict[str, Tuple[pd.DatetimeIndex, float]] = {}
        self.n_requests = 0
        self.stale_: List[Tuple[str, pd.Timestamp]] = []
        self._partly: List[pd.Timestamp] = []         # dates of the current call that the store has for other symbols only
        self._old: List[pd.Timestamp] = []            # dates of the current call whose refresh failed

    def __repr__(self) -> str:
        return f"FinraApiClient(credential={'set' if self.has_credential else 'missing'}, cache_dir={self.cache_dir})"

    today = FinraClient.today

    @property
    def has_credential(self) -> bool:
        """Whether both parts of the credential are set (not whether FINRA accepts them)."""
        return bool(self._client_id and self._client_secret)

    # ------------------------------------------------------------------ requests
    def _bearer(self) -> str:
        if self.offline:
            raise DataSourceError("This FinraApiClient is offline: it reads its store and makes no request.")
        if self._token is not None and time.monotonic() < self._token[1]:
            return self._token[0]
        if not self.has_credential:
            raise DataSourceError(
                f"FINRA's API needs a credential. Set {FINRA_API_CLIENT_ID_ENV} and {FINRA_API_CLIENT_SECRET_ENV} (a free "
                "Public credential from the API Console of FINRA Gateway), or pass client_id= and client_secret=."
            )
        pair = base64.b64encode(f"{self._client_id}:{self._client_secret}".encode("utf-8")).decode("ascii")
        try:
            body, _ = self.http.post(FINRA_TOKEN_URL, headers={"Authorization": f"Basic {pair}", "Accept": "application/json"})
        except DataSourceError as exc:
            if exc.status in (400, 401):
                raise DataSourceError(
                    f"FINRA did not accept the API credential (HTTP {exc.status}). Check that {FINRA_API_CLIENT_ID_ENV} is the "
                    "client ID shown under My Credentials in FINRA's API Console (not the user name of the account) and "
                    f"that {FINRA_API_CLIENT_SECRET_ENV} is the password chosen through the link FINRA e-mailed for it. "
                    "The link expires after 24 hours and the password after one year; Reset in the console sends a new link."
                ) from None
            raise
        try:
            answer = json.loads(body.decode("utf-8"))
            token, seconds = str(answer["access_token"]), float(answer.get("expires_in", 1800))
        except (UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
            raise DataSourceError("FINRA's token service answered something that is not a token.") from exc
        self._token = (token, time.monotonic() + max(seconds - _TOKEN_MARGIN, 0.0))
        return token

    def _authorized(self, send: Callable[[Dict[str, str]], Any], what: str) -> Any:
        """``send(headers)`` with a token; a token refused once (HTTP 401) is renewed and tried again."""
        for attempt in (1, 2):
            headers = {"Authorization": f"Bearer {self._bearer()}", "Accept": "application/json"}
            self.n_requests += 1
            try:
                return send(headers)
            except DataSourceError as exc:
                if exc.status == 401 and attempt == 1:
                    self._token = None
                    continue
                reason = {
                    400: "the query or the credential is not valid (FINRA answers so also when the secret has expired)",
                    401: "the token was refused",
                    403: "the credential has no permission for this dataset, or the network blocks api.finra.org",
                    429: "too many requests, or the monthly allowance is used up",
                }.get(exc.status or 0)
                if reason is None:
                    raise
                error = DataSourceError(f"FINRA's API refused the request for {what} (HTTP {exc.status}): {reason}.")
                error.status = exc.status
                raise error from exc
        raise AssertionError("unreachable")

    def available_dates(self, kind: str) -> pd.DatetimeIndex:
        """
        The dates the API holds now, sorted: trade dates (``"short_volume"``) or settlement dates (``"short_interest"``).

        One request, repeated after ``recent_max_age_hours``. Offline: the dates in the store.
        """
        dataset = _dataset(kind)
        if self.offline:
            stored = self._stored_dates(kind)
            if len(stored) == 0:
                raise DataSourceError(f"The store {self.cache_dir} has no {kind} data, and this client is offline.")
            return stored
        known = self._dates.get(kind)
        if known is not None and time.monotonic() - known[1] <= self.recent_max_age:
            return known[0]
        url = f"{FINRA_API_URL}/partitions/group/{_GROUP}/name/{dataset.name}"
        answer = self._authorized(lambda headers: self.http.get_json(url, headers=headers, cache=False),
                                  f"the dates of {dataset.name}")
        try:
            if [str(name) for name in answer["partitionFields"]] != [dataset.date]:
                raise KeyError(f"partitionFields {answer['partitionFields']}")
            days = pd.DatetimeIndex(pd.to_datetime([item["partitions"][0] for item in answer["availablePartitions"]],
                                                   format="%Y-%m-%d")).as_unit("ns").unique().sort_values()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise DataSourceError(f"FINRA's list of dates of {dataset.name} has an unexpected form: {exc}.") from exc
        if len(days) == 0:
            raise DataSourceError(f"FINRA's API lists no date for {dataset.name}.")
        self._dates[kind] = (days, time.monotonic())
        return days

    def _download(self, kind: str, stamp: pd.Timestamp, codes: Optional[Sequence[str]],
                  extra: Sequence[Dict[str, Any]] = ()) -> List[List[Any]]:
        """Every row of one date for the symbols in ``codes`` (``None``: all), checked against FINRA's record count."""
        dataset = _dataset(kind)
        url = f"{FINRA_API_URL}/data/group/{_GROUP}/name/{dataset.name}"
        day = f"{stamp:%Y-%m-%d}"
        query: Dict[str, Any] = {
            "fields": list(dataset.fields),
            "compareFilters": [{"compareType": "EQUAL", "fieldName": dataset.date, "fieldValue": day}, *extra],
            "limit": _PAGE,
        }
        if codes is not None:
            query["domainFilters"] = [{"fieldName": dataset.symbol, "values": list(codes)}]
        else:                                    # several pages: a fixed order, so that they neither overlap nor leave a gap
            query["sortFields"] = [f"+{dataset.symbol}"] + (["+reportingFacilityCode"] if kind == "short_volume" else [])
        rows: List[List[Any]] = []
        while True:
            body = json.dumps({**query, "offset": len(rows)}).encode("utf-8")
            payload, answered = self._authorized(
                lambda headers: self.http.post(url, body, headers={**headers, "Content-Type": "application/json"}),
                f"{dataset.name} of {day}")
            try:
                page = json.loads(payload.decode("utf-8")) if payload.strip() else []
                total = int(answered.get("record-total", "-1"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise DataSourceError(f"FINRA's answer for {dataset.name} of {day} is not valid JSON.") from exc
            if not isinstance(page, list) or not all(isinstance(row, dict) for row in page):
                raise DataSourceError(f"FINRA's answer for {dataset.name} of {day} is not a list of records.")
            if any(row.get(dataset.date) != day for row in page):
                raise DataSourceError(f"FINRA's answer for {dataset.name} of {day} holds rows of another date.")
            rows += [[row.get(name) for name in dataset.fields] for row in page]
            if total < 0:                        # no count in the answer: a page that is not full is the last one
                if len(page) < _PAGE:
                    return rows
            elif len(rows) >= total:
                if len(rows) > total:
                    raise DataSourceError(f"FINRA announced {total} records for {dataset.name} of {day} and sent {len(rows)}.")
                return rows
            elif not page:
                raise DataSourceError(f"FINRA announced {total} records for {dataset.name} of {day} and sent {len(rows)}: "
                                      "the answer is incomplete. Nothing was stored; ask again.")

    # ------------------------------------------------------------------ store
    def cache_path(self, kind: str, date: Any) -> Optional[Path]:
        """File the rows of a date are stored in, or ``None`` when nothing is kept."""
        dataset, stamp = _dataset(kind), _ts(date)
        if stamp is pd.NaT:
            raise ValueError(f"Not a date: {date!r}.")
        return None if self.cache_dir is None else self.cache_dir / dataset.name / f"{stamp:%Y%m%d}.json.gz"

    def _settled(self, kind: str, stamp: pd.Timestamp, taken: pd.Timestamp, seconds: float) -> bool:
        """Whether an answer about ``stamp`` taken on the day ``taken``, at the clock time ``seconds``, need not be asked again."""
        return (taken - stamp).days >= self._FINAL_AFTER_DAYS[kind] or 0.0 <= time.time() - seconds <= self.recent_max_age

    def _stored(self, kind: str, stamp: pd.Timestamp) -> Optional[_Answer]:
        path = self.cache_path(kind, stamp)
        if path is None or not path.is_file():
            return None
        try:
            kept = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
            if kept["columns"] != list(_dataset(kind).fields):
                raise ValueError("other columns")
            asked = None if kept["asked"] is None else set(kept["asked"])
            rows = list(kept["rows"])
            _TABLES[kind](rows, _dataset(kind).fields)
            seconds = float(kept.get("time", path.stat().st_mtime))
            taken = _ts(kept["taken"]) if "taken" in kept else pd.Timestamp(seconds, unit="s", tz="America/New_York").tz_localize(None).normalize()
        except Exception:                        # damaged, or written by another version: ask again
            return None
        return _Answer(asked, rows, taken, seconds)

    def _store(self, kind: str, stamp: pd.Timestamp, answer: _Answer) -> None:
        path = self.cache_path(kind, stamp)
        if path is None:
            return
        self._write(path, gzip.compress(json.dumps({
            "dataset": _dataset(kind).name, "date": f"{stamp:%Y-%m-%d}", "columns": list(_dataset(kind).fields),
            "asked": None if answer.asked is None else sorted(answer.asked), "taken": f"{answer.taken:%Y-%m-%d}",
            "time": answer.seconds, "rows": answer.rows}).encode("utf-8")))

    @staticmethod
    def _write(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(content)
        os.replace(tmp, path)  # atomic, so a crash never leaves half a file

    def _stored_dates(self, kind: str) -> pd.DatetimeIndex:
        if self.cache_dir is None:
            return pd.DatetimeIndex([])
        names = [path.name[:8] for path in (self.cache_dir / _dataset(kind).name).glob("????????.json.gz")]
        return pd.DatetimeIndex(pd.to_datetime([name for name in names if name.isdigit()], format="%Y%m%d")).as_unit("ns").sort_values()

    def _rows(self, kind: str, stamp: pd.Timestamp, codes: Optional[Sequence[str]], served: bool) -> Optional[List[List[Any]]]:
        """
        Rows of a date for the wanted symbols, from the store and the network; ``None`` when nothing is known.

        ``served`` says whether the API still has the date. A stored date it dropped is used as it is.
        """
        dataset = _dataset(kind)
        at = dataset.fields.index(dataset.symbol)
        wanted = None if codes is None else set(codes)
        if wanted is not None and not wanted:
            return []
        kept = self._stored(kind, stamp)
        if served and not self._covers(kept, wanted, kind, stamp):
            settled = kept is None or self._settled(kind, stamp, kept.taken, kept.seconds)
            known: Optional[Set[str]] = set() if kept is None else kept.asked
            if known is None or wanted is None:
                lacking = None
            else:                                              # not final yet: everything known so far is asked again
                lacking = wanted - known if settled else wanted | known
            try:
                new = self._ask(kind, stamp, lacking)
                if kept is not None and not settled and kept.rows and not new.rows:
                    raise DataSourceError(f"FINRA's API returned nothing for {dataset.name} of {stamp.date()}, where it had rows before.")
            except DataSourceError:
                if kept is None or settled or not (known is None or (wanted is not None and wanted <= known)):
                    raise
                self._old.append(stamp)
                if (kind, stamp) not in self.stale_:
                    self.stale_.append((kind, stamp))
            else:
                self.stale_ = [entry for entry in self.stale_ if entry != (kind, stamp)]
                # Another process may have added symbols meanwhile. What this answer does not cover stays, with its age.
                other = self._stored(kind, stamp)
                if other is not None:
                    new = self._joined(other, new, at)
                self._store(kind, stamp, new)
                kept = new
        if kept is None:
            return None
        if kept.asked is not None and (wanted is None or not wanted <= kept.asked):
            self._partly.append(stamp)
        return kept.rows if wanted is None else [row for row in kept.rows if row[at] in wanted]

    def _covers(self, kept: Optional[_Answer], wanted: Optional[Set[str]], kind: str, stamp: pd.Timestamp) -> bool:
        return (kept is not None and (kept.asked is None or (wanted is not None and wanted <= kept.asked))
                and self._settled(kind, stamp, kept.taken, kept.seconds))

    @staticmethod
    def _joined(old: _Answer, new: _Answer, at: int) -> _Answer:
        """The new answer and, for symbols it was not asked for, the old one. The age is that of the older part."""
        if new.asked is None or (old.asked is not None and old.asked <= new.asked):
            return new
        rows = [row for row in old.rows if row[at] not in new.asked] + new.rows
        return _Answer(None if old.asked is None else old.asked | new.asked, rows, min(old.taken, new.taken), min(old.seconds, new.seconds))

    def _ask(self, kind: str, stamp: pd.Timestamp, codes: Optional[Set[str]]) -> _Answer:
        """A checked answer of the API for one date."""
        taken, seconds = self.today(), time.time()
        if codes is None:
            rows = self._download(kind, stamp, None)
        else:
            ordered = sorted(codes)
            rows = [row for i in range(0, len(ordered), _SYMBOLS_PER_REQUEST)
                    for row in self._download(kind, stamp, ordered[i:i + _SYMBOLS_PER_REQUEST])]
        _TABLES[kind](rows, _dataset(kind).fields)             # raises when the rows cannot be used: they are not stored then
        return _Answer(codes, rows, taken, seconds)

    # ------------------------------------------------------------------ tables
    def _tables(self, kind: str, first: pd.Timestamp, last: pd.Timestamp, codes: Optional[Sequence[str]],
                progress: Optional[Callable[[int, int], None]]) -> Tuple[List[pd.DataFrame], pd.DatetimeIndex, pd.DatetimeIndex, pd.DatetimeIndex]:
        """
        Parsed tables of the dates in a window, those dates, the ones among them with an answer for the symbols (also an
        empty one), and every date the API holds.
        """
        stored = self._stored_dates(kind)
        try:
            held = self.available_dates(kind)
            served = set() if self.offline else set(held)
        except DataSourceError as exc:
            inside = stored[(stored >= first) & (stored <= last)]
            if self.offline or len(inside) == 0:
                raise
            warnings.warn(f"FINRA's list of dates could not be had: {exc} The {len(inside)} date(s) of the {kind} data in the store are "
                          "used; with offline=True the client does not ask.", RuntimeWarning, stacklevel=3)
            held, served = stored, set()
        dates = held.union(stored)
        dates = dates[(dates >= first) & (dates <= last)]
        self._partly, self._old = [], []
        pieces: List[pd.DataFrame] = []
        answered: List[pd.Timestamp] = []
        for done, stamp in enumerate(dates, start=1):
            rows = self._rows(kind, stamp, codes, stamp in served)
            if rows is not None and (rows or stamp not in self._partly):
                answered.append(stamp)
            if rows:
                pieces.append(_TABLES[kind](rows, _dataset(kind).fields))
            if progress is not None:
                progress(done, len(dates))
        if self._partly:
            warnings.warn(
                f"{len(self._partly)} date(s) of the {kind} data from {self._partly[0].date()} on can only be read from the store "
                f"({'the client is offline' if self.offline else 'the API no longer holds them'}), where they were downloaded for "
                "other symbols: some symbols asked now are missing on them.", RuntimeWarning, stacklevel=3)
        if self._old:
            warnings.warn(f"FINRA's API did not answer the refresh of {len(self._old)} date(s) of the {kind} data that were not final "
                          "when they were stored; the stored copies are used (`stale_` lists them).", RuntimeWarning, stacklevel=3)
        return pieces, dates, pd.DatetimeIndex(answered).as_unit("ns"), held

    @staticmethod
    def _window(start: Any, end: Any) -> Tuple[pd.Timestamp, pd.Timestamp]:
        first, last = _ts(start), _ts(end)
        if first is pd.NaT or last is pd.NaT:
            raise ValueError("start and end must be dates.")
        if last < first:
            raise ValueError(f"end ({last.date()}) is before start ({first.date()}).")
        return first, last

    def short_volume_panel(
        self,
        start: Any,
        end: Any,
        symbols: Optional[Iterable[str]] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        symbol_history: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Daily short-sale volume as a ``(date, ticker)`` table, as :meth:`FinraClient.short_volume_panel` gives it.

        Parameters
        ----------
        start, end : date-like
            First and last trade date, both included. The API holds one rolling year; earlier days are there
            only if this client stored them in time.
        symbols : iterable of str, optional
            Tickers to load, in the library's spelling (``BRK-B``). ``None`` loads every symbol (about 12,000 a
            day, in several requests).
        progress : callable, optional
            ``progress(done, total)`` after each day.
        symbol_history : pd.DataFrame, optional
            The table of :func:`~factorlab.data.sources.finra.trace_finra_symbols`, instead of ``symbols``: each
            ticker is read under the symbol it had at the time.

        Returns
        -------
        pd.DataFrame
            ``short_volume`` (short-exempt included), ``short_exempt_volume``, ``short_total_volume``: the sum of
            the day's trades reported to FINRA's facilities, NOT the consolidated volume, in shares as traded that
            day. ``attrs["missing_days"]`` lists the business days of the window without data.

        Warns
        -----
        RuntimeWarning
            When business days of the window have no data: before the first day the API or the store has, after
            the last one, or in between.
        """
        first, last = self._window(start, end)
        wanted, codes = _wanted(symbols, symbol_history, "daily")
        pieces, _, dates, held = self._tables("short_volume", first, last, codes, progress)
        # The newest day may not be posted yet; anything older than the API's last date that is missing is a gap.
        asked_end = min(last, max(held[-1], self.today() - pd.Timedelta(days=self._LATE_DAYS)))
        business = pd.DatetimeIndex([])
        if first <= asked_end:
            business = pd.DatetimeIndex([day for day in pd.bdate_range(first, asked_end) if FinraClient._is_session(day)]).as_unit("ns")
        missing = business.difference(dates)
        if len(missing):
            why = ("The client is offline and its store does not have them" if self.offline else
                   f"FINRA's API holds daily short volume for one rolling year only (now {held[0].date()} to {held[-1].date()})")
            warnings.warn(f"{len(missing)} business day(s) between {missing[0].date()} and {missing[-1].date()} have no short volume. {why}.",
                          RuntimeWarning, stacklevel=2)
        out = _volume_panel(pieces, wanted, symbol_history)
        out.attrs["missing_days"] = list(missing)
        return out

    def short_interest_panel(
        self,
        start: Any,
        end: Any,
        symbols: Optional[Iterable[str]] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        symbol_history: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Short interest as a ``(settlement_date, ticker)`` table, as :meth:`FinraClient.short_interest_panel` gives it.

        Parameters
        ----------
        start, end : date-like
            First and last SETTLEMENT date, both included. To know the short interest on a panel that starts on
            day ``d``, start about 45 days before ``d``.
        symbols : iterable of str, optional
            Tickers to load, in the library's spelling (``BRK-B`` is asked as FINRA's ``BRKB``); the result names
            them as given. ``None`` loads every symbol under FINRA's own code (about 22,000 a report).
        progress : callable, optional
            ``progress(done, total)`` after each report.
        symbol_history : pd.DataFrame, optional
            The table of :func:`~factorlab.data.sources.finra.trace_finra_symbols`, instead of ``symbols``: each
            ticker is read under the symbol it had at the time.

        Returns
        -------
        pd.DataFrame
            ``short_interest``, ``previous_short_interest``, ``average_daily_volume``, ``days_to_cover``,
            ``split_flag``, ``revision_flag`` and ``market``. The index date is the settlement date, NOT the date
            the value became known: see :func:`~factorlab.data.sources.finra.short_interest_available_date`.
            ``attrs["missing_dates"]`` lists the published settlement dates of the window without data.

        Warns
        -----
        RuntimeWarning
            When published reports of the window are missing.
        """
        first, last = self._window(start, end)
        wanted, codes = _wanted(symbols, symbol_history, "short_interest")
        pieces, _, dates, held = self._tables("short_interest", first, last, codes, progress)
        out = _interest_panel(pieces, wanted, symbol_history)
        out.attrs["missing_dates"] = missing = self._missing_reports(first, last, dates)
        if missing:
            why = "the client is offline and its store does not have them" if self.offline else \
                f"FINRA's API holds {held[0].date()} to {held[-1].date()}"
            warnings.warn(f"{len(missing)} short interest report(s) between {missing[0].date()} and {missing[-1].date()} are missing: {why}.",
                          RuntimeWarning, stacklevel=2)
        return out

    def _missing_reports(self, first: pd.Timestamp, last: pd.Timestamp, dates: pd.DatetimeIndex) -> List[pd.Timestamp]:
        """Settlement dates of the calendar that were due a few days ago (FINRA's list starts at the end of 2017) and have no answer."""
        due = finra_settlement_dates(max(first, _FIRST_REPORT), last)
        return [day for day in due if day not in dates
                and short_interest_available_date(day) + pd.Timedelta(days=self._LATE_DAYS) <= self.today()]

    def _interest_rows(self, first: pd.Timestamp, last: pd.Timestamp, codes: Sequence[str]) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
        """For :func:`trace_finra_symbols`: the parsed rows of some symbols, and the settlement dates of the window."""
        pieces, dates, _, _ = self._tables("short_interest", first, last, codes, None)
        rows = pd.concat(pieces, ignore_index=True) if pieces else _short_interest_table([], _DATASETS["short_interest"].fields)
        return rows, dates

    def _interest_holders(self, asked: Sequence[Tuple[pd.Timestamp, float]]) -> List[List[str]]:
        """For :func:`trace_finra_symbols`: the symbols whose position in the report of a date is exactly this number."""
        dataset = _DATASETS["short_interest"]
        symbol, current = dataset.fields.index(dataset.symbol), dataset.fields.index("currentShortPositionQuantity")
        path = None if self.cache_dir is None else self.cache_dir / dataset.name / "positions.json"
        known = self._known_positions(path)
        out: List[List[str]] = []
        added: Dict[str, Dict[str, Any]] = {}
        unknown: List[pd.Timestamp] = []
        for day, position in asked:
            key = f"{day:%Y-%m-%d} {int(position)}"
            kept = known.get(key)
            if kept is not None and (self.offline or self._settled("short_interest", day, _ts(kept["taken"]), float(kept["time"]))):
                out.append(list(kept["symbols"]))
                continue
            if not self.offline:
                same = {"compareType": "EQUAL", "fieldName": "currentShortPositionQuantity", "fieldValue": int(position)}
                found = [str(row[symbol]) for row in self._download("short_interest", day, None, extra=[same])]
                added[key] = {"symbols": found, "taken": f"{self.today():%Y-%m-%d}", "time": time.time()}
                out.append(found)
                continue
            stored = self._stored("short_interest", day)       # the store may hold the answer without having been asked for it
            found = [] if stored is None else [str(row[symbol]) for row in stored.rows if row[current] == position]
            if not found and (stored is None or stored.asked is not None):
                unknown.append(day)
            out.append(found)
        if added and path is not None:
            self._write(path, json.dumps({**self._known_positions(path), **added}, indent=0, sort_keys=True).encode("utf-8"))
        if unknown:
            warnings.warn(f"The client is offline and its store cannot say who held {len(unknown)} short position(s) of {min(unknown).date()} to "
                          f"{max(unknown).date()}: a company that changed its symbol then has no data before the change.", RuntimeWarning, stacklevel=3)
        return out

    @staticmethod
    def _known_positions(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
        """Answers of :meth:`_interest_holders` kept on disk, with the day and the time each was taken."""
        if path is None or not path.is_file():
            return {}
        try:
            seconds = path.stat().st_mtime
            taken = f"{pd.Timestamp(seconds, unit='s', tz='America/New_York'):%Y-%m-%d}"
            return {str(key): entry if isinstance(entry, dict) else {"symbols": list(entry), "taken": taken, "time": seconds}
                    for key, entry in json.loads(path.read_text(encoding="utf-8")).items()}
        except (ValueError, TypeError, AttributeError):
            return {}

    def short_panel(self, index: Any, **kwargs: Any) -> pd.DataFrame:
        """:func:`~factorlab.data.sources.finra.finra_short_panel` with this client."""
        return finra_short_panel(index, client=self, **kwargs)
