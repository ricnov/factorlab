"""
Small dependency-free HTTP layer shared by the free data sources.

It adds the three things every public data endpoint needs and none of them
provide: an on-disk cache (so a research run does not re-download the same
file), a polite rate limit (SEC EDGAR allows at most 10 requests per second),
and retries with backoff on transient failures.

Only the standard library is used, so the data layer adds no dependency.
"""
from __future__ import annotations

import functools
import gzip
import hashlib
import http.client
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Tuple, Union

__all__ = [
    "DataSourceError",
    "DataNotFoundError",
    "DataQuotaError",
    "HttpClient",
    "default_cache_dir",
]

CACHE_DIR_ENV = "FACTORLAB_CACHE_DIR"

#: ``transport(url, headers, timeout) -> bytes``. Tests inject one to run offline.
Transport = Callable[[str, Mapping[str, str], float], bytes]
#: ``post_transport(url, headers, body, timeout) -> (bytes, response headers)``: the same for :meth:`HttpClient.post`.
PostTransport = Callable[[str, Mapping[str, str], bytes, float], Tuple[bytes, Mapping[str, str]]]


class DataSourceError(RuntimeError):
    """A free data source could not be reached or returned something unusable."""

    #: HTTP status the source answered with, when the failure was an HTTP error (429: over the rate limit).
    status: Optional[int] = None


class DataNotFoundError(DataSourceError):
    """The source answered, but has nothing at this address (HTTP 404)."""


class DataQuotaError(DataSourceError):
    """A provider's allowance (requests per minute, hour, day or month) is used up. Try again later."""


def _with_status(error: DataSourceError, status: Optional[int]) -> DataSourceError:
    error.status = status
    return error


def default_cache_dir() -> Path:
    """``$FACTORLAB_CACHE_DIR`` if set, otherwise ``~/.cache/factorlab``."""
    env = os.environ.get(CACHE_DIR_ENV)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "factorlab"


def _is_ssl_cert_error(exc: BaseException) -> bool:
    if isinstance(exc, ssl.SSLCertVerificationError):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), ssl.SSLCertVerificationError):
        return True
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    return isinstance(cause, ssl.SSLCertVerificationError)


@functools.lru_cache(maxsize=1)
def _default_ssl_context() -> ssl.SSLContext:
    """
    Build a strictly verified ``ssl.SSLContext`` combining the OS trust store with ``certifi``.

    On Windows, ``ssl.create_default_context()`` enumerates only roots already cached in the
    local Windows Certificate Store without triggering CryptoAPI root auto-download, so newer
    public roots (such as ``Sectigo Public Server Authentication Root E46`` used by the ECB Data
    Portal ``data-api.ecb.europa.eu``) can be missing even when ``yfinance``/``requests`` work;
    on macOS ``python.org`` builds, the OpenSSL store is empty unless ``Install Certificates``
    was run. Merging ``certifi.where()`` plus any ``REQUESTS_CA_BUNDLE`` / ``CURL_CA_BUNDLE``
    trusts both up-to-date Mozilla public roots and OS/enterprise CAs while preserving full
    certificate and hostname verification (``CERT_REQUIRED``).
    """
    ctx = ssl.create_default_context()
    ctx.verify_flags |= getattr(ssl, "VERIFY_X509_PARTIAL_CHAIN", 0)
    extra_bundles = []
    try:
        import certifi

        c_path = certifi.where()
        if c_path:
            extra_bundles.append(c_path)
    except Exception:
        pass
    for env_var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        env_path = os.environ.get(env_var)
        if env_path:
            extra_bundles.append(os.path.expanduser(env_path))
    for bundle in extra_bundles:
        try:
            if os.path.isfile(bundle):
                ctx.load_verify_locations(cafile=bundle)
            elif os.path.isdir(bundle):
                ctx.load_verify_locations(capath=bundle)
        except ssl.SSLError:
            continue
    return ctx


@functools.lru_cache(maxsize=1)
def _native_truststore_context() -> Optional[ssl.SSLContext]:
    """Optional PEP 543 native OS trust-engine context (Windows CryptoAPI / macOS Security.framework)."""
    for mod_name in ("truststore", "pip._vendor.truststore"):
        try:
            mod = __import__(mod_name, fromlist=["SSLContext"])
            return mod.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except Exception:
            continue
    return None


_HARMLESS_HEADERS = frozenset({"user-agent", "accept", "accept-encoding", "accept-language"})


def _headers_after_redirect(url: str, target: str, headers: Mapping[str, str]) -> Optional[Dict[str, str]]:
    """What a GET takes along to the address it is redirected to: no key or token to another host, ``None`` without https."""
    old, new = urllib.parse.urlsplit(url), urllib.parse.urlsplit(target)
    if new.scheme.lower() != "https":
        return None
    same_host = new.netloc.lower() == old.netloc.lower()
    return {name: value for name, value in headers.items() if same_host or name.lower() in _HARMLESS_HEADERS}


class _CarefulRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect of a GET, over https only, and takes no key or token along to another host."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        allowed = _headers_after_redirect(req.full_url, newurl, {})
        if allowed is None:
            raise urllib.error.HTTPError(req.full_url, code, "redirect to an address without https refused", headers, fp)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.headers = _headers_after_redirect(req.full_url, newurl, new.headers)
        return new


def _read_urlopen(request: urllib.request.Request, timeout: float, context: ssl.SSLContext) -> bytes:
    opener = urllib.request.build_opener(_CarefulRedirects(), urllib.request.HTTPSHandler(context=context))
    with opener.open(request, timeout=timeout) as response:
        payload = response.read()
        if (response.headers.get("Content-Encoding") or "").lower() == "gzip":
            payload = gzip.decompress(payload)
    return payload


def _requests_transport(url: str, headers: Mapping[str, str], timeout: float) -> bytes:
    """The same GET through ``requests``, with the same rule for redirects."""
    import requests

    sent: Dict[str, str] = dict(headers)
    for _ in range(10):
        answer = requests.get(url, headers=sent, timeout=timeout, verify=True, allow_redirects=False)
        if answer.status_code >= 400:
            raise urllib.error.HTTPError(url, answer.status_code, answer.reason, answer.headers, None)
        if not answer.is_redirect:
            return answer.content
        target = urllib.parse.urljoin(url, answer.headers["location"])
        allowed = _headers_after_redirect(url, target, sent)
        if allowed is None:
            raise urllib.error.HTTPError(url, answer.status_code, "redirect to an address without https refused", answer.headers, None)
        url, sent = target, allowed
    raise urllib.error.HTTPError(url, answer.status_code, "too many redirects", answer.headers, None)


def _urllib_transport(url: str, headers: Mapping[str, str], timeout: float) -> bytes:
    request = urllib.request.Request(url, headers=dict(headers))
    try:
        return _read_urlopen(request, timeout=timeout, context=_default_ssl_context())
    except urllib.error.URLError as exc:
        if not _is_ssl_cert_error(exc):
            raise
        native_ctx = _native_truststore_context()
        if native_ctx is not None:
            try:
                return _read_urlopen(request, timeout=timeout, context=native_ctx)
            except urllib.error.URLError as native_exc:
                if not _is_ssl_cert_error(native_exc):
                    raise
        # Final strictly verified fallback via requests (honors certifi & system/proxy settings, verify=True)
        try:
            return _requests_transport(url, headers, timeout)
        except urllib.error.HTTPError:
            raise
        except Exception:
            raise exc


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """A POST carries a credential or a query: it is not repeated at another address the server names."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _urllib_post_transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> Tuple[bytes, Dict[str, str]]:
    def send(context: ssl.SSLContext) -> Tuple[bytes, Dict[str, str]]:
        request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        opener = urllib.request.build_opener(_NoRedirects(), urllib.request.HTTPSHandler(context=context))
        with opener.open(request, timeout=timeout) as response:
            payload = response.read()
            if (response.headers.get("Content-Encoding") or "").lower() == "gzip":
                payload = gzip.decompress(payload)
            return payload, {str(name).lower(): str(value) for name, value in response.headers.items()}

    try:
        return send(_default_ssl_context())
    except urllib.error.URLError as exc:
        native = _native_truststore_context() if _is_ssl_cert_error(exc) else None
        if native is None:
            raise
        return send(native)


class HttpClient:
    """
    Cached, rate-limited, retrying HTTP client: :meth:`get`, and :meth:`post` without a cache.

    Parameters
    ----------
    user_agent : str, optional
        Sent as the ``User-Agent`` header. Some sources (SEC EDGAR) refuse
        requests without one that identifies the caller.
    cache_dir : str, Path, False or None
        Where responses are stored. ``None`` uses :func:`default_cache_dir`;
        ``False`` disables the cache.
    min_interval : float
        Minimum number of seconds between two network requests.
    timeout : float
        Per-request timeout in seconds.
    max_retries : int
        Attempts made on transient failures (HTTP 429/5xx, connection errors, an
        answer that breaks off before its end).
    backoff : float
        Base of the exponential backoff between attempts, in seconds.
    rate_limit : (int, float), optional
        ``(n, seconds)``: at most ``n`` network requests in any window of
        ``seconds``. The client sleeps until the oldest request leaves the
        window. Suits allowances stated per minute, where a fixed
        ``min_interval`` would slow down the first few requests for nothing.
    transport : callable, optional
        ``transport(url, headers, timeout) -> bytes``. Replaces the network,
        which is how the test-suite runs offline.
    post_transport : callable, optional
        ``post_transport(url, headers, body, timeout) -> (bytes, response
        headers)``. The same for :meth:`post`.
    """

    _RETRY_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        user_agent: Optional[str] = None,
        cache_dir: Union[str, Path, bool, None] = None,
        min_interval: float = 0.0,
        timeout: float = 60.0,
        max_retries: int = 4,
        backoff: float = 1.0,
        transport: Optional[Transport] = None,
        rate_limit: Optional[Tuple[int, float]] = None,
        post_transport: Optional[PostTransport] = None,
    ):
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1.")
        if min_interval < 0:
            raise ValueError("min_interval must be >= 0.")
        if rate_limit is not None and (int(rate_limit[0]) < 1 or float(rate_limit[1]) <= 0):
            raise ValueError("rate_limit must be (requests >= 1, seconds > 0).")
        self.user_agent = user_agent
        if cache_dir is False:
            self.cache_dir: Optional[Path] = None
        elif cache_dir is None or cache_dir is True:
            self.cache_dir = default_cache_dir()
        else:
            self.cache_dir = Path(cache_dir).expanduser()
        self.min_interval = float(min_interval)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.backoff = float(backoff)
        self.rate_limit = (int(rate_limit[0]), float(rate_limit[1])) if rate_limit is not None else None
        self._transport: Transport = transport or _urllib_transport
        self._post_transport: PostTransport = post_transport or _urllib_post_transport
        self._lock = threading.Lock()
        self._last_request = 0.0
        self._recent: Deque[float] = deque()  # times of the requests inside the rate-limit window
        self.n_requests = 0  # network requests actually made (cache hits excluded)

    # ------------------------------------------------------------------ cache
    def cache_path(self, url: str) -> Optional[Path]:
        """File a response for ``url`` is cached in, or ``None`` when caching is off."""
        if self.cache_dir is None:
            return None
        parsed = urllib.parse.urlsplit(url)
        host = parsed.netloc.replace(":", "_") or "local"
        stem = Path(parsed.path).name or "index"
        stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem)[:80]
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / host / f"{digest}_{stem}"

    @staticmethod
    def _is_fresh(path: Path, max_age: Optional[float]) -> bool:
        if not path.is_file():
            return False
        if max_age is None:
            return True
        return (time.time() - path.stat().st_mtime) <= float(max_age)

    # ---------------------------------------------------------------- network
    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            if self.rate_limit is not None:
                limit, window = self.rate_limit
                now = time.monotonic()
                while self._recent and now - self._recent[0] >= window:
                    self._recent.popleft()
                if len(self._recent) >= limit:
                    time.sleep(max(window - (now - self._recent[0]), 0.0))
                    self._recent.popleft()
                self._recent.append(time.monotonic())
            self._last_request = time.monotonic()
            self.n_requests += 1

    def _fetch(self, url: str, headers: Mapping[str, str], send: Optional[Callable[[], Any]] = None) -> Any:
        last_error: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                return self._transport(url, headers, self.timeout) if send is None else send()
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    raise _with_status(DataNotFoundError(f"Nothing found at {url} (HTTP 404)."), 404) from exc
                if exc.code == 403:
                    raise _with_status(DataSourceError(
                        f"{url} refused the request (HTTP 403). The host may be blocked by your network, "
                        "or the source wants an identifying User-Agent (SEC EDGAR does: set SEC_USER_AGENT)."
                    ), 403) from exc
                if exc.code not in self._RETRY_STATUS:
                    raise _with_status(DataSourceError(f"{url} answered HTTP {exc.code}."), exc.code) from exc
                last_error = exc
            except (urllib.error.URLError, OSError, http.client.HTTPException, EOFError, zlib.error) as exc:
                # The last three: a body that was cut on its way.
                if _is_ssl_cert_error(exc):
                    raise DataSourceError(
                        f"TLS certificate verification failed for {url}: {exc!r}. "
                        "Ensure 'certifi' is installed or set SSL_CERT_FILE / REQUESTS_CA_BUNDLE to your CA bundle."
                    ) from exc
                last_error = exc
            if attempt < self.max_retries - 1 and self.backoff > 0:
                time.sleep(self.backoff * (2 ** attempt))
        raise _with_status(
            DataSourceError(f"Could not reach {url} after {self.max_retries} attempts: {last_error!r}"),
            getattr(last_error, "code", None),
        ) from last_error

    # ----------------------------------------------------------------- public
    def get(
        self,
        url: str,
        headers: Optional[Mapping[str, str]] = None,
        max_age: Optional[float] = None,
        refresh: bool = False,
        cache: bool = True,
    ) -> bytes:
        """
        GET ``url`` and return the body as bytes.

        Parameters
        ----------
        max_age : float, optional
            Seconds a cached copy stays valid. ``None`` means it never expires,
            which is right for files that cannot change (a finished quarter's
            filing index); pass a value for anything that is still updated.
        refresh : bool
            Force a download and overwrite the cached copy.
        cache : bool
            ``False`` bypasses the cache for this call, both ways. Used for
            large raw files the caller stores in a smaller, parsed form.
        """
        if not url.lower().startswith("https://"):
            raise ValueError(f"Only https:// URLs are fetched, got {url!r}.")
        path = self.cache_path(url) if cache else None
        if not refresh and path is not None and self._is_fresh(path, max_age):
            return path.read_bytes()

        request_headers: Dict[str, str] = {"Accept-Encoding": "gzip"}
        if self.user_agent:
            request_headers["User-Agent"] = self.user_agent
        if headers:
            request_headers.update(headers)
        payload = self._fetch(url, request_headers)

        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, path)  # atomic, so a crash never leaves a half-written cache file
        return payload

    def post(
        self,
        url: str,
        data: bytes = b"",
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[bytes, Dict[str, str]]:
        """
        POST ``data`` to ``url`` and return the body and the response headers (names in lower case).

        For queries that travel in the request body, so a repeated attempt is harmless. The pacing, the
        retries and the errors are those of :meth:`get`. Nothing is cached (the caller knows what the answer
        is worth keeping as) and a redirect is refused, because the request may carry a credential.
        """
        if not url.lower().startswith("https://"):
            raise ValueError(f"Only https:// URLs are fetched, got {url!r}.")
        request_headers: Dict[str, str] = {"Accept-Encoding": "gzip"}
        if self.user_agent:
            request_headers["User-Agent"] = self.user_agent
        if headers:
            request_headers.update(headers)
        body, answered = self._fetch(url, request_headers, lambda: self._post_transport(url, request_headers, data, self.timeout))
        return body, {str(name).lower(): str(value) for name, value in answered.items()}

    def get_text(self, url: str, encoding: str = "utf-8", errors: str = "replace", **kwargs: Any) -> str:
        return self.get(url, **kwargs).decode(encoding, errors=errors)

    def get_json(self, url: str, **kwargs: Any) -> Any:
        payload = self.get(url, **kwargs)
        try:
            return json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            path = self.cache_path(url)
            if path is not None and path.is_file():
                path.unlink()  # do not keep serving a corrupt cached body
            raise DataSourceError(f"{url} did not return valid JSON.") from exc
