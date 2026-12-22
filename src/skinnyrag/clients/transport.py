"""JSON over HTTP with kept-alive connections and retries, shared by every network client.

Only the standard library is used for HTTP. Retries follow the configuration in ``skinnyrag.defaults``,
and request bodies are compact JSON, resent with exactly the same bytes on every attempt.
"""

import gzip
import json
import logging
import os
import socket
import ssl
import threading
import time
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPException, HTTPSConnection, RemoteDisconnected
from types import TracebackType
from typing import ClassVar, Self
from urllib.parse import urlsplit, urlunsplit

from skinnyrag import defaults
from skinnyrag.errors import ConfigurationError, ServiceError

__all__ = ["ConnectionPool", "HttpSettings", "JsonHttpClient", "RequestThrottle", "RetryPolicy", "read_api_key"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """When and how long to wait before sending a failed request again.

    :param max_attempts: Attempts per request, the first one included.
    :param base_delay_sec: Wait before the second attempt; it doubles at each attempt.
    :param max_delay_sec: Upper bound on one wait, ``Retry-After`` included.
    :param retry_statuses: HTTP statuses that allow a new attempt. Network errors always do.
    """

    max_attempts: int = defaults.RETRY_MAX_ATTEMPTS
    base_delay_sec: float = defaults.RETRY_BASE_DELAY_SEC
    max_delay_sec: float = defaults.RETRY_MAX_DELAY_SEC
    retry_statuses: frozenset[int] = defaults.RETRY_STATUSES

    def __post_init__(self) -> None:
        """Refuse values that would never send a request or never wait."""
        # Refuse an attempt count that would never send a request.
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")

        # Refuse a negative base delay, or a cap below the base delay.
        if self.base_delay_sec < 0 or self.max_delay_sec < self.base_delay_sec:
            raise ValueError("delays must satisfy 0 <= base_delay_sec <= max_delay_sec")

    def delay_sec(self, attempt_number: int, retry_after_sec: float | None) -> float:
        """Return the wait before attempt ``attempt_number + 1``, honouring ``Retry-After`` up to the cap.

        :param attempt_number: Number of the attempt that just failed, starting at 1.
        :param retry_after_sec: Value of the ``Retry-After`` header in seconds, if the server sent one.
        :return: Seconds to wait.
        """
        # Refuse an attempt number below 1, which the delay formula does not define.
        if attempt_number < 1:
            raise ValueError(f"attempt_number starts at 1, got {attempt_number}")

        # Honour a server Retry-After hint, capped; otherwise double the base delay each attempt.
        if retry_after_sec is not None:
            return float(min(max(float(retry_after_sec), 0.0), self.max_delay_sec))
        return float(min(self.base_delay_sec * 2 ** (attempt_number - 1), self.max_delay_sec))


def read_api_key(variable: str | None, *, required: bool = True) -> str | None:
    """Read an API key from the environment. API keys are read here and nowhere else in the library.

    :param variable: Name of the environment variable, or ``None`` when the endpoint needs no key.
    :param required: Whether an unset variable is an error. ``False`` is for an endpoint that takes a key
        only when it has one, such as a Decider server: an unset variable then means no key.
    :return: The key, or ``None`` when ``variable`` is ``None``, or when it is unset and not required.
    :raises ConfigurationError: The variable is required but unset or empty. The message names the variable,
        never its value.
    """
    # A missing key variable name means the endpoint needs no key.
    if variable is None:
        return None

    # Read the only environment variable this library reads.
    value = os.environ.get(variable)
    if not value and not required:
        return None
    if not value:
        raise ConfigurationError(
            f"environment variable {variable} is not set or empty: "
            f"export {variable} with your API key (do not print its value)"
        )
    return value


@dataclass(frozen=True, slots=True)
class HttpSettings:
    """Where and how one client sends its requests.

    :param base_url: Endpoint root; request paths are appended to its path.
    :param route: Short service name used in error messages and logs, for example ``"embeddings/nim"``.
    :param timeout_sec: Socket timeout per request.
    :param retry: Retry policy.
    :param pool_size: Number of kept-alive connections (requests in flight at once).
    :param extra_headers: Additional headers, for example OpenRouter attribution headers.
    :param requests_per_minute: Most requests started per minute, for a free tier with a rate limit;
        ``None`` sends without waiting. Every attempt counts, retries included.
    """

    base_url: str
    route: str
    timeout_sec: float
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    pool_size: int = 1
    extra_headers: tuple[tuple[str, str], ...] = ()
    requests_per_minute: int | None = None

    def __post_init__(self) -> None:
        """Refuse a rate limit below one request per minute."""
        if self.requests_per_minute is not None and self.requests_per_minute < 1:
            raise ValueError(f"requests_per_minute must be at least 1, got {self.requests_per_minute}")


class RequestThrottle:
    """Start requests at least ``60 / requests_per_minute`` seconds apart, across every thread of one client.

    A free tier refuses the requests above its rate limit with HTTP 429. Spacing the requests avoids
    those refusals and their retry waits, which matters when several requests run in parallel.
    """

    def __init__(
        self,
        requests_per_minute: int,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start with no request sent, so the first request leaves at once.

        :param requests_per_minute: Most requests started per minute, at least 1.
        :param sleep: Function used to wait; tests pass one that records the waits.
        :param clock: Monotonic clock in seconds; tests pass a fake clock.
        """
        self._interval_sec = 60.0 / requests_per_minute
        self._sleep = sleep
        self._clock = clock
        self._next_start: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Wait for the next free start time. The time is reserved under the lock; the wait is outside it."""
        # Reserve the earliest free start time, so parallel threads get distinct times in call order.
        with self._lock:
            now = self._clock()
            start = now if self._next_start is None else max(now, self._next_start)
            self._next_start = start + self._interval_sec

        # Wait until the reserved time, without holding the lock.
        if start > now:
            self._sleep(start - now)


class ConnectionPool:
    """A fixed number of kept-alive connections to one host, each used by one request at a time.

    ``http.client`` connections are not thread-safe, so parallel requests take one connection each.
    The TLS context is built once and shared, so TLS state is reused. ``TCP_NODELAY`` is set.
    Plain ``http://`` is allowed only to a loopback host (127.0.0.1, localhost, ::1).
    """

    _LOOPBACK_HOSTS: ClassVar[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})

    def __init__(self, base_url: str, *, size: int, timeout_sec: float) -> None:
        """Check the URL; connections are opened lazily, on first use.

        :param base_url: Scheme, host, optional port and path prefix, for example ``https://api.deepinfra.com/v1/openai``.
        :param size: Number of connections, equal to the number of requests in flight at once.
        :param timeout_sec: Socket timeout of each connection.
        :raises ValueError: The URL is not https, or http to a host that is not loopback.
        """
        # Check the URL: credentials first (keys belong in the environment variable, never in a URL that
        # errors quote), then HTTPS anywhere with plain HTTP only on this machine, so a key never travels clear.
        parts = urlsplit(base_url)
        if parts.username is not None or parts.password is not None:
            raise ValueError(
                "base_url must not contain credentials: put the API key in the environment "
                "variable named by the settings, not in the URL"
            )
        # Errors quote the URL without its query and fragment, where a key could hide.
        shown_url = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
        is_loopback_http = parts.scheme == "http" and parts.hostname in self._LOOPBACK_HOSTS
        if not parts.netloc or (parts.scheme != "https" and not is_loopback_http):
            raise ValueError(
                "base_url must be an https URL, or an http URL to 127.0.0.1, localhost or ::1 for a local server; "
                f"got {shown_url!r}"
            )
        if parts.query or parts.fragment or base_url.endswith("/"):
            raise ValueError(
                f"base_url must have no query, fragment or trailing slash: remove them from the URL of {shown_url!r}"
            )

        # Refuse a pool size or timeout that could never run a request.
        if size < 1:
            raise ValueError(f"pool size must be at least 1, got {size}")
        if timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be positive, got {timeout_sec}")

        # Keep the parsed parts; connections themselves open lazily on first use.
        self._scheme = parts.scheme
        self._host = parts.hostname or ""
        self._port = parts.port
        self._path_prefix = parts.path
        self._size = size
        self._timeout_sec = timeout_sec
        self._context = ssl.create_default_context() if parts.scheme == "https" else None
        self._idle: list[HTTPConnection] = []
        self._created = 0
        self._closed = False
        self._condition = threading.Condition()

    def _open_connection(self) -> HTTPConnection:
        """Create one not-yet-connected HTTP or HTTPS connection to the host."""
        # One shared TLS context for every connection, so TLS state is reused.
        if self._scheme == "https":
            return HTTPSConnection(self._host, port=self._port, timeout=self._timeout_sec, context=self._context)
        return HTTPConnection(self._host, port=self._port, timeout=self._timeout_sec)

    def acquire(self) -> HTTPConnection:
        """Take an idle connection, or open one if fewer than ``size`` exist; block while all are busy."""
        # Reuse an idle connection first, then open new ones up to the pool size, then wait.
        with self._condition:
            while True:
                if self._closed:
                    raise RuntimeError("connection pool is closed")
                if self._idle:
                    return self._idle.pop()
                if self._created < self._size:
                    self._created += 1
                    break
                self._condition.wait()

        # Open the connection outside the lock, so a slow connect does not block other threads.
        try:
            return self._open_connection()
        except (OSError, UnicodeError, ValueError):
            # Give the slot back so another thread can try again.
            with self._condition:
                self._created -= 1
                self._condition.notify()
            raise

    def release(self, connection: HTTPConnection, *, broken: bool) -> None:
        """Give a connection back; a broken one is closed and replaced on the next ``acquire``.

        :param connection: Connection to give back to the pool.
        :param broken: Whether the connection failed and must be closed instead of reused.
        """
        # A broken or post-close connection is closed; a healthy one goes back to the idle list.
        should_close = broken
        with self._condition:
            if self._closed:
                should_close = True
            if should_close:
                self._created -= 1
            else:
                self._idle.append(connection)
            self._condition.notify()
        if should_close:
            connection.close()

    def close(self) -> None:
        """Close every connection."""
        # Mark closed first, so busy connections are closed when they are released.
        with self._condition:
            if self._closed:
                return
            self._closed = True
            idle = self._idle
            self._idle = []
            self._created -= len(idle)
            self._condition.notify_all()
        for connection in idle:
            connection.close()


def _retry_after_sec(headers: object) -> float | None:
    """Read a numeric ``Retry-After`` header in seconds; ignore dates and malformed values.

    :param headers: Response headers, or ``None``.
    :return: Seconds to wait, or ``None`` when the header is absent or not a number.
    """
    # Read the header when the response object provides one.
    get_header = getattr(headers, "get", None)
    if get_header is None:
        return None
    value = get_header("Retry-After")
    if value is None:
        return None

    # Honour only a plain non-negative number of seconds.
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _is_daily_quota(status: int, headers: object, raw: bytes) -> bool:
    """Tell whether a 429 answer marks a usage quota that retries cannot fix.

    Two markers are known: OpenRouter's daily free-model quota (``free-models-per-day``) and OpenCode Go's
    usage limits of 5 hours, a week or a month (``GoUsageLimitError``).

    :param status: HTTP status of the response.
    :param headers: Response headers.
    :param raw: Response body bytes, inspected for one marker and never kept in a message.
    :return: ``True`` only for a 429 whose headers or body carry one of the quota markers.
    """
    # The marker is checked in headers first, then in a bounded slice of the body.
    if status != 429:
        return False
    markers = ("free-models-per-day", "gousagelimiterror")
    items = getattr(headers, "items", None)
    if callable(items):
        for _name, value in items():
            if any(marker in str(value).casefold() for marker in markers):
                return True

    # Check a bounded slice of the body when the headers carry no marker, decompressed first when gzipped.
    body_slice = raw[:8192]
    get_header = getattr(headers, "get", None)
    encoding = str(get_header("Content-Encoding", "") or "") if callable(get_header) else ""
    if encoding.casefold() == "gzip":
        # At most 8 KiB are decompressed. A body that is not valid gzip has no readable marker, so the 429
        # goes on to the usual retry rules.
        try:
            body_slice = zlib.decompressobj(wbits=31).decompress(raw, 8192)
        except zlib.error:
            return False
    lowered = body_slice.lower()
    return any(marker.encode() in lowered for marker in markers)


def _provider_reason(headers: object, raw: bytes, api_key: str | None) -> str | None:
    """Return the provider's own reason for a refused request, short and safe to show, or ``None``.

    Only the ``error`` object of a JSON body is read (``type``, ``code`` and ``message``), never the rest of the
    body. The text is cut to one line of at most 300 characters, and the API key is masked if it appears.

    :param headers: Response headers, to know whether the body is gzipped.
    :param raw: Response body bytes.
    :param api_key: Key of this client, masked in the reason; ``None`` when no key is sent.
    :return: For example ``"MissingSessionID: Request is missing x-opencode-session ..."``, or ``None``.
    """
    # Read at most 64 KiB of the body, decompressed first when gzipped.
    get_header = getattr(headers, "get", None)
    encoding = str(get_header("Content-Encoding", "") or "") if callable(get_header) else ""
    body = raw[:65536]
    try:
        if encoding.casefold() == "gzip":
            body = zlib.decompressobj(wbits=31).decompress(raw, 65536)
        decoded = json.loads(body)
    except (zlib.error, UnicodeDecodeError, json.JSONDecodeError):
        return None

    # Keep only the fields of the error object that name the reason.
    error = decoded.get("error") if isinstance(decoded, dict) else None
    if isinstance(error, str):
        parts = [error]
    elif isinstance(error, dict):
        parts = [str(error[name]) for name in ("type", "code", "message") if error.get(name) not in (None, "")]
    else:
        return None
    reason = " ".join(": ".join(parts).split())
    if api_key:
        reason = reason.replace(api_key, "***")
    return reason[:300] or None


@dataclass(frozen=True, slots=True)
class _ExchangeOutcome:
    """Result of one try on one connection: a response, or the network error that stopped it.

    :param status: HTTP status, or ``None`` when no response arrived.
    :param headers: Response headers, or ``None``.
    :param raw: Response body bytes.
    :param will_close: Whether the server closes this connection after the response.
    :param reused: Whether the connection was already open before this request.
    :param error: The network or protocol error, or ``None`` on a response.
    """

    status: int | None
    headers: object
    raw: bytes
    will_close: bool
    reused: bool
    error: BaseException | None


class JsonHttpClient:
    """Send JSON requests to one base URL and decode JSON responses, with retries.

    - Request bodies are compact JSON; responses may be gzip-compressed (``Accept-Encoding: gzip``).
    - A stale kept-alive connection (``RemoteDisconnected``, ``BrokenPipeError``, ``ConnectionResetError``
      on reuse) is reopened and the request sent again once, without counting as a retry.
    - Redirects are refused.
    - Errors raise :class:`~skinnyrag.errors.ServiceError` with the route name and status, never the body
      or the key.
    """

    _STALE_CONNECTION_ERRORS: ClassVar[tuple[type[OSError], ...]] = (
        RemoteDisconnected,
        BrokenPipeError,
        ConnectionResetError,
    )

    def __init__(
        self,
        settings: HttpSettings,
        *,
        api_key: str | None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Prepare headers and the connection pool. No connection is opened here.

        :param settings: Endpoint, timeout, retries and pool size.
        :param api_key: Bearer token, or ``None``. Kept out of ``repr`` and of every message.
        :param sleep: Function used to wait between attempts; tests pass a function that does not sleep.
        """
        # Build the connection pool and the shared headers; no connection opens here.
        self._settings = settings
        self._sleep = sleep
        self._throttle = (
            RequestThrottle(settings.requests_per_minute, sleep=sleep)
            if settings.requests_per_minute is not None
            else None
        )
        self._pool = ConnectionPool(settings.base_url, size=settings.pool_size, timeout_sec=settings.timeout_sec)
        self._path_prefix = urlsplit(settings.base_url).path
        headers: dict[str, str] = {
            "Accept-Encoding": "gzip",
            "Connection": "keep-alive",
            "User-Agent": "skinnyrag",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._api_key = api_key
        headers.update(dict(settings.extra_headers))
        self._headers = headers

    def post(self, path: str, payload: Mapping[str, object]) -> object:
        """POST ``payload`` as JSON to ``base_url + path`` and return the decoded JSON response.

        :param path: Request path, appended to the base URL path.
        :param payload: JSON body to send.
        :return: The decoded JSON response.
        :raises ServiceError: All attempts failed, or the status is not retryable. A 429 whose body marks
            a daily quota (OpenRouter) fails at once instead of retrying.
        """
        return self._request("POST", path, payload)

    def get(self, path: str) -> object:
        """GET ``base_url + path`` and return the decoded JSON response, with the same retry rules.

        :param path: Request path, appended to the base URL path.
        :return: The decoded JSON response.
        :raises ServiceError: All attempts failed, or the status is not retryable.
        """
        return self._request("GET", path, None)

    def _exchange(self, method: str, full_path: str, body: bytes | None) -> _ExchangeOutcome:
        """Send one request on one pooled connection and read the whole response.

        :param method: HTTP method, ``"GET"`` or ``"POST"``.
        :param full_path: Base URL path prefix plus the request path.
        :param body: Compact JSON body, or ``None`` for a GET.
        :return: The response, or the network error with whether the connection was reused.
        """
        # Take one connection (a reused one is told apart by its already open socket), prepare headers,
        # then connect a fresh socket below so TCP_NODELAY is set before the first request.
        connection = self._pool.acquire()
        reused = connection.sock is not None
        headers = dict(self._headers)
        if body is not None:
            headers["Content-Type"] = "application/json"
        outcome: _ExchangeOutcome | None = None
        try:
            sock = connection.sock
            if sock is None:
                connection.connect()
                sock = connection.sock
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.request(method, full_path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read()
            outcome = _ExchangeOutcome(
                status=response.status,
                headers=response.headers,
                raw=raw,
                will_close=response.will_close,
                reused=reused,
                error=None,
            )
        except (OSError, HTTPException) as error:
            # A socket, TLS or protocol failure: the connection cannot be reused, stale or not.
            # The caller tells a stale connection apart from the error type it passed on.
            outcome = _ExchangeOutcome(status=None, headers=None, raw=b"", will_close=True, reused=reused, error=error)
        finally:
            # Give the connection back in every case, so no error leaves the pool one slot short.
            # It is dropped after a failure, including one raised past this method, or when the server closes it.
            self._pool.release(connection, broken=outcome is None or outcome.will_close)
        return outcome

    def _request(self, method: str, path: str, payload: Mapping[str, object] | None) -> object:
        """Send one request with retries, a stale-connection replay, and a decoded JSON answer.

        :param method: HTTP method.
        :param path: Path appended to the base URL path.
        :param payload: JSON body for a POST, or ``None`` for a GET.
        :return: The decoded JSON response.
        :raises ServiceError: All attempts failed, or the status is not retryable.
        """
        # Prepare the compact body and the full path once; retries resend the same bytes.
        body = (
            None if payload is None else json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
        full_path = self._path_prefix + (path if path.startswith("/") else "/" + path)
        route = self._settings.route
        retry = self._settings.retry
        attempt_number = 1
        stale_replayed = False

        while True:
            # Send the request once.
            logger.debug("%s %s attempt %s of %s", route, path, attempt_number, retry.max_attempts)
            if self._throttle is not None:
                self._throttle.wait()
            outcome = self._exchange(method, full_path, body)

            # A stale reused connection is replayed once on a fresh one, without counting as a retry.
            if isinstance(outcome.error, self._STALE_CONNECTION_ERRORS) and outcome.reused and not stale_replayed:
                stale_replayed = True
                logger.debug("%s stale kept-alive connection for %s: replaying once", route, path)
                continue

            # A successful answer is decoded and returned.
            if outcome.error is None and outcome.status is not None:
                logger.debug("%s %s -> HTTP %s (attempt %s)", route, path, outcome.status, attempt_number)
                if 200 <= outcome.status < 300:
                    return self._decode_success(route, path, outcome.status, outcome)

            # Any other outcome either waits and retries, or raises.
            self._sleep(self._retry_delay(path, outcome, attempt_number))
            attempt_number += 1

    def _retry_delay(self, path: str, outcome: _ExchangeOutcome, attempt_number: int) -> float:
        """Return how long to wait before retrying a failed attempt, or raise when no retry can help.

        :param path: Request path, for messages.
        :param outcome: The failed attempt: a network error or a status outside 2xx.
        :param attempt_number: Number of the attempt that failed, from 1.
        :return: Seconds to wait before the next attempt.
        :raises ServiceError: No attempt is left, or the failure cannot be fixed by retrying.
        """
        # Read the route and retry settings shared by every branch below.
        route = self._settings.route
        retry = self._settings.retry

        # A network error is retried while attempts remain.
        if outcome.error is not None:
            if attempt_number >= retry.max_attempts:
                raise ServiceError(
                    f"{route} request to {self._settings.base_url}{path} failed: "
                    f"{type(outcome.error).__name__} after {attempt_number} attempt(s): "
                    "check that the server is reachable at that base URL",
                    route=route,
                    status=None,
                ) from None
            # Log each wait at INFO, so a CLI user sees why the command is silent before the final error.
            wait_sec = retry.delay_sec(attempt_number, None)
            logger.info(
                "%s %s%s: %s on attempt %s of %s, retrying in %.0f s",
                route,
                self._settings.base_url,
                path,
                type(outcome.error).__name__,
                attempt_number,
                retry.max_attempts,
                wait_sec,
            )
            return wait_sec

        # An outcome without an error always has a status.
        status = outcome.status
        if status is None:  # pragma: no cover
            raise ServiceError(
                f"{route} request to {self._settings.base_url}{path} failed without a response",
                route=route,
                status=None,
            )

        # Redirects are refused, so a key is never forwarded to another host.
        if 300 <= status < 400:
            raise ServiceError(
                f"{route} request to {self._settings.base_url}{path} answered HTTP {status} (redirect): "
                "redirects are refused; use the final endpoint as the base URL",
                route=route,
                status=status,
            )

        # A usage quota (a daily free-model quota, a 5-hour plan limit) cannot be fixed by retrying.
        if _is_daily_quota(status, outcome.headers, outcome.raw):
            reason = _provider_reason(outcome.headers, outcome.raw, self._api_key)
            raise ServiceError(
                f"{route} request failed: HTTP 429 daily quota or usage limit exhausted for "
                f"{self._settings.base_url}{path}: retrying cannot help; "
                "wait for the quota reset or use another key or route"
                + (f" (the provider says {reason!r})" if reason else ""),
                route=route,
                status=status,
            )

        # Retry only the configured statuses, and only while attempts remain.
        if status in retry.retry_statuses and attempt_number < retry.max_attempts:
            wait_sec = retry.delay_sec(attempt_number, _retry_after_sec(outcome.headers))
            logger.info(
                "%s %s%s: HTTP %s on attempt %s of %s, retrying in %.0f s",
                route,
                self._settings.base_url,
                path,
                status,
                attempt_number,
                retry.max_attempts,
                wait_sec,
            )
            return wait_sec

        # Every other failure status stops here. Only the provider's short reason from the body is shown.
        # A 5xx is a failure inside a server that was reached, so the URL is not the thing to check.
        if status == 429:
            hint = "the endpoint is rate limited: wait, or lower requests_per_minute for this client"
        elif status >= 500:
            hint = "the server failed while handling the request: read its log for the cause"
        else:
            hint = "check the server URL, the model name and the API key for this route"
        reason = _provider_reason(outcome.headers, outcome.raw, self._api_key)
        if reason is not None:
            hint = f"the provider says {reason!r}; {hint}"
        raise ServiceError(
            f"{route} request to {self._settings.base_url}{path} failed: HTTP {status} "
            f"after {attempt_number} attempt(s): {hint}",
            route=route,
            status=status,
        )

    def _decode_success(self, route: str, path: str, status: int, outcome: _ExchangeOutcome) -> object:
        """Decode a successful JSON response, decompressing gzip when the server sent it.

        :param route: Service name for error messages.
        :param path: Request path, for error messages.
        :param status: HTTP status of the response.
        :param outcome: The exchange outcome carrying headers and body.
        :return: The decoded JSON value, or ``None`` for an empty body.
        :raises ServiceError: The body is not valid JSON.
        """
        # Decompress only when the server says it did.
        raw = outcome.raw
        encoding = ""
        get_header = getattr(outcome.headers, "get", None)
        if callable(get_header):
            encoding = str(get_header("Content-Encoding", "") or "")
        if encoding.casefold() == "gzip" and raw:
            try:
                raw = gzip.decompress(raw)
            except (OSError, EOFError, zlib.error):
                raise ServiceError(
                    f"{route} request to {self._settings.base_url}{path} answered HTTP {status} "
                    "with a body that is not valid gzip: check that the base URL names this service",
                    route=route,
                    status=status,
                ) from None

        # An empty successful body decodes to None.
        if not raw:
            return None

        # Decode the body as UTF-8 JSON.
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ServiceError(
                f"{route} request to {self._settings.base_url}{path} answered HTTP {status} "
                "with a body that is not JSON: check that the base URL names this service",
                route=route,
                status=status,
            ) from None

    def close(self) -> None:
        """Close every pooled connection."""
        self._pool.close()

    def __enter__(self) -> Self:
        """Return the client itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the client."""
        self.close()
