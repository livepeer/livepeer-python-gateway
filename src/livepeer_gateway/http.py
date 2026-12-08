from __future__ import annotations

import json
from typing import Any
from urllib.parse import ParseResult, urlparse

import aiohttp

from .runner_payload import RunnerPayload, _StreamState, _UploadBody, _cancel_writer
from .errors import (
    LivepeerHTTPError,
    LivepeerGatewayError,
    SignerRefreshRequired,
    SkipPaymentCycle,
)


def _truncate(s: str, max_len: int = 2000) -> str:
    if len(s) <= max_len:
        return s
    return s[:max_len] + f"...(+{len(s) - max_len} chars)"


def _extract_error_message_from_body(body: str) -> str:
    """
    Best-effort extraction of a useful error message from an HTTP error body.

    If the body is JSON and matches {"error": {"message": "..."}}, return that message.
    Otherwise return the full body.

    Always truncates the returned value for readability.
    """
    s = body.strip()
    if not s:
        return ""

    try:
        data = json.loads(s)
    except Exception:
        return _truncate(body)

    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            if isinstance(msg, str) and msg:
                return _truncate(msg)

    return _truncate(body)


def _request_parts(
    url: str,
    *,
    method: str | None = None,
    payload: RunnerPayload | _StreamState = None,
    headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, str], bytes | _UploadBody | None]:
    req_headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "livepeer-python-gateway/0.1",
    }
    body: bytes | _UploadBody | None = None
    if payload is not None:
        req_headers["Content-Type"] = "application/json" if isinstance(payload, dict) else "application/octet-stream"
    if isinstance(payload, dict):
        body = json.dumps(payload).encode("utf-8")
    elif isinstance(payload, _StreamState):
        payload.require_replayable()
        body = _UploadBody(payload)
    elif payload is not None:
        if isinstance(payload, str):
            body = payload.encode("utf-8")
        elif isinstance(payload, (bytes, bytearray, memoryview)):
            body = bytes(payload)
        else:
            raise TypeError(f"Unsupported runner payload: {type(payload).__name__}")
    if headers:
        req_headers.update(headers)

    resolved_method = method.upper() if method else ("POST" if payload is not None else "GET")
    return resolved_method, req_headers, body


def _request_failed(status: int, *, allow_redirects: bool) -> bool:
    return status >= 400 or (
        not allow_redirects and status in (301, 302, 303, 307, 308)
    )


def _raise_http_json_error(
    status: int,
    url: str,
    body: str = "",
) -> None:
    message = _extract_error_message_from_body(body)
    body_part = f"; body={message!r}" if message else ""
    if status == 480:
        raise SignerRefreshRequired(
            f"Signer returned HTTP 480 (refresh session required) (url={url}){body_part}"
        )
    if status == 482:
        raise SkipPaymentCycle(
            f"Signer returned HTTP 482 (skip payment cycle) (url={url}){body_part}"
        )
    raise LivepeerHTTPError(
        status,
        url,
        body,
        f"HTTP {status} from endpoint (url={url}){body_part}",
    )


def _ensure_json_object(data: Any, *, url: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise LivepeerGatewayError(
            f"HTTP JSON error: expected JSON object, got {type(data).__name__} (url={url})"
        )
    return data


async def _close_response(response: aiohttp.ClientResponse) -> None:
    """Stop and join an attempt's writer before another attempt borrows its state."""
    writer = response._writer
    response.close()
    await _cancel_writer(writer)


async def _request_body(
    url: str,
    *,
    method: str | None = None,
    payload: RunnerPayload | _StreamState = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
    allow_redirects: bool = True,
    refuse_redirects: bool = False,
    read_response_body: bool = True,
) -> tuple[bytes, str]:
    """
    Make an HTTP request and return the raw response body.

    Returns ``(body, content_type)`` without assuming the response is JSON;
    request semantics and error mapping match request_json.

    If method is None, defaults to POST when payload is provided, otherwise GET.

    Raises LivepeerGatewayError on HTTP/network errors.
    """
    try:
        session, resp = await _open_request(
            url, method=method, payload=payload, headers=headers,
            timeout=aiohttp.ClientTimeout(total=timeout), allow_redirects=allow_redirects,
            refuse_redirects=refuse_redirects,
        )
        async with session:
            try:
                raw = b""
                if read_response_body:
                    raw = await resp.content.read() if isinstance(payload, _StreamState) else await resp.read()
                content_type = resp.content_type or ""
            finally:
                await _close_response(resp)
    except (SignerRefreshRequired, SkipPaymentCycle, LivepeerGatewayError):
        raise
    except ConnectionRefusedError as e:
        raise LivepeerGatewayError(
            f"HTTP JSON error: connection refused (is the server running? is the host/port correct?) (url={url})"
        ) from e
    except getattr(aiohttp, "ClientConnectorError", ()) as e:
        os_error = getattr(e, "os_error", None)
        if isinstance(os_error, ConnectionRefusedError):
            raise LivepeerGatewayError(
                f"HTTP JSON error: connection refused (is the server running? is the host/port correct?) (url={url})"
            ) from e
        raise LivepeerGatewayError(
            f"HTTP JSON error: failed to reach endpoint: {getattr(e, 'message', e)} (url={url})"
        ) from e
    except (TimeoutError, aiohttp.ClientError) as e:
        raise LivepeerGatewayError(
            f"HTTP JSON error: failed to reach endpoint: {getattr(e, 'message', e)} (url={url})"
        ) from e
    except Exception as e:
        raise LivepeerGatewayError(
            f"HTTP JSON error: unexpected error: {e.__class__.__name__}: {e} (url={url})"
        ) from e
    finally:
        if isinstance(payload, _StreamState):
            await payload.finish_attempt()

    return raw, content_type


async def request_json(
    url: str,
    *,
    method: str | None = None,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
    refuse_redirects: bool = False,
) -> Any:
    """
    Make an async JSON HTTP request and parse the JSON response.

    If method is None, defaults to POST when payload is provided, otherwise GET.

    Raises LivepeerGatewayError on HTTP/network/JSON parsing errors.
    """
    raw, _ = await _request_body(
        url,
        method=method,
        payload=payload,
        headers=headers,
        timeout=timeout,
        refuse_redirects=refuse_redirects,
    )
    try:
        return json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise LivepeerGatewayError(
            f"HTTP JSON error: endpoint did not return valid JSON: {e} (url={url})"
        ) from e


async def open_stream(
    url: str,
    *,
    method: str | None = None,
    payload: RunnerPayload | _StreamState = None,
    headers: dict[str, str] | None = None,
    connect_timeout: float = 10.0,
    refuse_redirects: bool = False,
) -> tuple[aiohttp.ClientSession, aiohttp.ClientResponse]:
    """
    Open an HTTP request and return the live (session, response) without reading the
    body, for streaming responses (SSE, chunked). The caller owns both and must close
    them.

    No total/read timeout; bounds connection establishment only.
    Raises LivepeerHTTPError on >= 400 (e.g. the 402 payment retry).
    """
    try:
        return await _open_request(
            url, method=method, payload=payload, headers=headers,
            refuse_redirects=refuse_redirects,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=connect_timeout, sock_read=None),
        )
    except (TimeoutError, aiohttp.ClientError) as e:
        raise LivepeerGatewayError(
            f"HTTP stream error: failed to reach endpoint: {getattr(e, 'message', e)} (url={url})"
        ) from e


async def _open_request(
    url: str,
    *,
    method: str | None,
    payload: RunnerPayload | _StreamState,
    headers: dict[str, str] | None,
    timeout: aiohttp.ClientTimeout,
    allow_redirects: bool = True,
    refuse_redirects: bool = False,
) -> tuple[aiohttp.ClientSession, aiohttp.ClientResponse]:
    method, headers, body = _request_parts(url, method=method, payload=payload, headers=headers)
    session = aiohttp.ClientSession(timeout=timeout)
    if refuse_redirects:
        allow_redirects = False
    if isinstance(payload, _StreamState):
        allow_redirects = False
        # aiohttp >= 3.10 may silently retry idempotent requests after disconnect.
        # Stream resends are controlled by the SDK's replay state instead.
        if hasattr(session, "_retry_connection"):
            session._retry_connection = False
    resp = None
    try:
        resp = await session.request(
            method, url, data=body, headers=headers, allow_redirects=allow_redirects,
            # aiohttp otherwise adds application/octet-stream even for an empty POST.
            skip_auto_headers={"Content-Type"} if payload is None else None,
        )
        if refuse_redirects and 300 <= resp.status < 400:
            _raise_http_json_error(resp.status, url)
        if _request_failed(resp.status, allow_redirects=allow_redirects):
            # Read before cancelling the writer: aiohttp 3.13 closes the socket
            # on cancellation, which can discard a fragmented payment challenge.
            raw = (await resp.content.read()).decode(errors="replace")
            _raise_http_json_error(resp.status, url, raw)
        return session, resp
    except BaseException:
        try:
            if resp is not None:
                await _close_response(resp)
        finally:
            await session.close()
            if isinstance(payload, _StreamState):
                await payload.finish_attempt()
        raise


async def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
    refuse_redirects: bool = False,
) -> dict[str, Any]:
    """
    POST JSON to `url` and parse a JSON object response.
    """
    data = await request_json(
        url,
        payload=payload,
        headers=headers,
        timeout=timeout,
        refuse_redirects=refuse_redirects,
    )
    return _ensure_json_object(data, url=url)


async def get_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> Any:
    """
    GET JSON from `url` and parse the response.
    """
    return await request_json(url, headers=headers, timeout=timeout)


async def _post_empty(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
    refuse_redirects: bool = False,
) -> None:
    """POST an empty body to ``url`` and discard the response."""
    await _request_body(
        url,
        method="POST",
        headers=headers,
        timeout=timeout,
        refuse_redirects=refuse_redirects,
    )


def _parse_http_url(url: str, *, context: str = "URL") -> ParseResult:
    """
    Normalize a URL for HTTP(S) endpoints.

    Accepts:
    - "host:port" (implicitly https://host:port)
    - "http://host:port[/...]"
    - "https://host:port[/...]"
    """
    url = url.strip()
    normalized = url if "://" in url else f"https://{url}"
    parsed = urlparse(normalized)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Only http:// or https:// {context}s are supported (got {parsed.scheme!r})")
    if not parsed.netloc:
        raise ValueError(f"Invalid {context}: {url!r}")
    return parsed


def _http_origin(url: str) -> str:
    """
    Normalize a URL (possibly with a path) into a scheme:// origin (scheme + host:port).

    Accepts:
    - "host:port" (implicitly https://host:port)
    - "http://host:port[/...]" (path/query/fragment are ignored)
    - "https://host:port[/...]" (path/query/fragment are ignored)
    """
    parsed = _parse_http_url(url)
    return f"{parsed.scheme}://{parsed.netloc}"
