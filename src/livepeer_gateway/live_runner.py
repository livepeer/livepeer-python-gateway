from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError, version as distribution_version
from typing import (
    Any,
    Literal,
    NotRequired,
    Protocol,
    TypedDict,
    cast,
    overload,
)
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from urllib.parse import quote, urlparse, urlunparse

import aiohttp
from aiohttp.helpers import parse_mimetype

from .channel_reader import ChannelReader
from .errors import LivepeerGatewayError, LivepeerHTTPError, SignerRefreshRequired
from .http import _close_response, _post_empty, _request_body, open_stream, post_json, request_json
from .remote_signer import (
    LivePaymentChallenge,
    LivePaymentSession,
    _freeze_headers,
    get_signer_info,
)
from .runner_payload import RunnerPayload, _StreamState, _stream_state

_LOG = logging.getLogger(__name__)

_DEFAULT_HEARTBEAT_INTERVAL_S = 5.0
_LIVE_RUNNER_PAYER_ADDRESS_HEADER = "Livepeer-Payer-Address"
_LIVE_RUNNER_PAYER_METADATA_HEADER = "Livepeer-Payer-Metadata"
_LIVE_RUNNER_MODES = frozenset({"persistent", "single-shot"})
_APP_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
_RUNNER_PAYMENT_TYPES_BY_UNIT = {
    "hour": "live",
    "seconds": "live",
    "fixed": "fixed",
}
# golang format duration, eg "10s"
_DURATION_RE = re.compile(r"^\s*(?P<value>[0-9]+(?:\.[0-9]+)?)(?P<unit>ns|us|\u00b5s|ms|s|m|h)\s*$")


class LiveRunnerTrickleChannelRequest(TypedDict):
    name: str
    mime_type: str


class LiveRunnerTrickleChannel(TypedDict):
    name: str
    channel_name: str
    # Public/external trickle URL.
    url: str
    # Optional private-network URL for runner-to-orchestrator traffic. When the
    # runner and orchestrator share a network, such as Docker, this can bypass
    # public TLS/routing, but it is only present when the orchestrator is
    # configured to return one.
    internal_url: NotRequired[str]
    mime_type: str


class LiveRunnerSessionHeaders(Protocol):
    def get(self, key: str, default: str = "") -> str:
        pass


class LiveRunnerSessionRequest(Protocol):
    headers: LiveRunnerSessionHeaders


@dataclass(frozen=True)
class LiveRunnerSessionEvent:
    session_id: str
    event: Literal["reserved", "released"]
    timestamp: str | None
    raw: dict[str, Any]
    session_token: str = ""
    app_id: str = ""


LiveRunnerSessionCallback = Callable[[LiveRunnerSessionEvent], None | Awaitable[None]]
LivePaymentSessionCallback = Callable[[LivePaymentSession], None | Awaitable[None]]


@dataclass(frozen=True)
class LiveRunnerInstance:
    """A normalized live runner discovered from an orchestrator entry."""

    url: str
    app: str
    runner_id: str
    mode: str
    orchestrator_url: str
    raw: dict[str, Any]
    price_info: LiveRunnerPriceInfo | None = None


@dataclass
class LiveRunnerSession:
    """A reserved live runner session."""

    session_id: str
    app_url: str
    runner_url: str
    control_url: str
    runner: LiveRunnerInstance | None = None
    # True once the orchestrator reported this session gone.
    released: bool = False
    _payment_task: asyncio.Task[None] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.control_url, str) or not self.control_url.strip():
            raise LivepeerGatewayError("Live runner session requires control_url")
        self.control_url = self.control_url.strip()
        _ = _join_endpoint(self.control_url, "stop")

    def _start_payments(self, payment_session: LivePaymentSession) -> None:
        if self._payment_task is not None:
            return
        self._payment_task = _start_funding(
            payment_session,
            lambda: setattr(self, "released", True),
        )

    async def stop_payments(self) -> None:
        """Stop funding this session without releasing it.

        Useful to hand funding to something else, or to let a session lapse
        deliberately. Closing the session stops payments too.
        """
        await _stop_funding(self._payment_task)
        self._payment_task = None

    async def aclose(self) -> None:
        await stop_runner_session(self)

    async def __aenter__(self) -> LiveRunnerSession:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


@dataclass(frozen=True)
class LiveRunnerProxy:
    proxy_id: str
    url: str


@dataclass(frozen=True)
class LiveRunnerCallResult:
    data: dict[str, Any]
    runner_url: str
    runner: LiveRunnerInstance | None = None
    session_id: str = ""
    payment_session: LivePaymentSession | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    # Non-JSON responses (an image, say) arrive unparsed in `content`; `data` stays empty.
    content: bytes | None = field(default=None, repr=False)
    content_type: str = ""


@dataclass
class LiveRunnerCallStream:
    """A streaming live-runner response (SSE / chunked).

    Returned by ``call_runner(..., stream=True)``. It owns the underlying HTTP session
    and response, so use it as an async context manager (or call ``aclose()``) to
    release the connection.
    """

    status: int
    headers: Mapping[str, str]
    runner_url: str
    runner: LiveRunnerInstance | None
    payment_session: LivePaymentSession | None
    _session: aiohttp.ClientSession = field(repr=False, compare=False)
    _response: aiohttp.ClientResponse = field(repr=False, compare=False)
    _payload_state: _StreamState | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # True once the orchestrator reported the backing session gone.
    released: bool = False
    _payment_task: asyncio.Task[None] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def content_type(self) -> str:
        return self._response.content_type

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        async for chunk in self._response.content.iter_any():
            yield chunk

    async def aiter_lines(self) -> AsyncIterator[str]:
        async for line in self._response.content:
            yield line.decode(errors="replace").rstrip("\n")

    def _start_payments(
        self,
        payment_session: LivePaymentSession,
    ) -> None:
        if self._payment_task is not None:
            return
        self._payment_task = _start_funding(
            payment_session,
            lambda: setattr(self, "released", True),
        )

    async def aclose(self) -> None:
        # Stop funding first: don't pay for a stream we are about to drop.
        try:
            await _stop_funding(self._payment_task)
        finally:
            self._payment_task = None
            try:
                await _close_response(self._response)
            finally:
                await self._session.close()
                if self._payload_state is not None:
                    await self._payload_state.aclose()

    async def __aenter__(self) -> LiveRunnerCallStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


@dataclass(frozen=True)
class LiveRunnerGPU:
    id: str = ""
    name: str = ""
    vram_mb: int = 0

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.id:
            data["id"] = self.id
        if self.name:
            data["name"] = self.name
        if self.vram_mb > 0:
            data["vram_mb"] = self.vram_mb
        return data


@dataclass(frozen=True)
class LiveRunnerPriceInfo:
    price: int | float | str
    currency: str = "usd"
    unit: str = "hour"

    def to_json(self) -> dict[str, Any]:
        return {
            "price": self.price,
            "currency": str(self.currency or "usd").strip().lower(),
            "unit": str(self.unit or "hour").strip().lower(),
        }


@dataclass(frozen=True)
class LiveRunnerAppOptions:
    """Configure an app registered by a live runner."""

    app: str
    runner_url: str
    id: str = ""
    version: str = ""
    metadata: str = ""
    mode: str = "persistent"
    proxy: bool = False
    capacity: int = 1
    status: str = "ready"
    gpu: LiveRunnerGPU | None = None
    price_info: LiveRunnerPriceInfo = LiveRunnerPriceInfo(0)

    def _payload(self, session_ids: Iterable[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "runner_url": self.runner_url,
            "app": self.app,
            "mode": self.mode,
            "capacity": self.capacity,
            "price_info": self.price_info.to_json(),
            "session_ids": list(session_ids),
        }
        for key in ("id", "version", "metadata", "status"):
            if value := getattr(self, key):
                payload[key] = value
        if self.proxy:
            payload["proxy"] = True
        if self.gpu is not None and (gpu := self.gpu.to_json()):
            payload["gpu"] = gpu
        return payload


def _normalize_app_options(options: LiveRunnerAppOptions) -> LiveRunnerAppOptions:
    if not isinstance(options, LiveRunnerAppOptions):
        raise TypeError("apps must contain LiveRunnerAppOptions")
    if not isinstance(options.id, str):
        raise ValueError("Live runner app ID must be a string")
    app_id = options.id.strip()
    if app_id and not _APP_ID_RE.fullmatch(app_id):
        raise ValueError(f"Invalid live runner app ID {app_id!r}")
    app = options.app.strip()
    if not app:
        raise ValueError("Live runner app name is required")
    runner_url = options.runner_url.strip()
    parsed = urlparse(runner_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Live runner app runner_url must be an absolute HTTP(S) URL")
    return replace(
        options,
        id=app_id,
        app=app,
        runner_url=runner_url,
        mode=_normalize_runner_mode(options.mode),
        status=options.status or "ready",
        capacity=max(1, options.capacity),
    )


class LiveRunnerRegistration:
    def __init__(
        self,
        *,
        orchestrator_url: str,
        secret: str,
        runner_url: str | None = None,
        app: str | None = None,
        price_info: LiveRunnerPriceInfo | None = None,
        apps: Sequence[LiveRunnerAppOptions] | None = None,
        runner_id: str = "",
        mode: str = "persistent",
        proxy: bool = False,
        version: str = "",
        metadata: str = "",
        status: str = "ready",
        capacity: int = 1,
        gpu: LiveRunnerGPU | None = None,
        timeout: float = 5.0,
        heartbeat_interval_s: float | None = None,
        unregister_on_close: bool = True,
        on_session_reserve: LiveRunnerSessionCallback | None = None,
        on_session_release: LiveRunnerSessionCallback | None = None,
    ) -> None:
        self.orchestrator_url = _normalize_http_base(orchestrator_url)
        self.runner_id = runner_id
        self.heartbeat_interval_s = heartbeat_interval_s or _DEFAULT_HEARTBEAT_INTERVAL_S
        self.heartbeat_ttl_s: float | None = None

        self._bootstrap_secret = secret
        self._heartbeat_secret: str | None = None
        self._use_app_snapshot = apps is not None
        self._sdk_version = ""
        self._apps: tuple[LiveRunnerAppOptions, ...]
        if apps is None:
            if runner_url is None or app is None or price_info is None:
                raise TypeError("Single-app registration requires runner_url, app, and price_info")
            self._apps = (LiveRunnerAppOptions(
                app, runner_url, price_info=price_info, mode=_normalize_runner_mode(mode),
                proxy=proxy, version=version, metadata=metadata, status=status, capacity=capacity, gpu=gpu,
            ),)
        else:
            if (
                runner_url is not None or app is not None or price_info is not None
                or mode != "persistent" or proxy or version or metadata
                or status != "ready" or capacity != 1 or gpu is not None
            ):
                raise ValueError("Configure app settings in apps when registering an app snapshot")
            self.runner_id = runner_id.strip()
            self._apps = tuple(_normalize_app_options(options) for options in apps)
            if not self._apps:
                raise ValueError("Live runner registration requires at least one app")
            ids = [options.id for options in self._apps if options.id]
            if len(set(ids)) != len(ids):
                raise ValueError("Live runner registration contains duplicate app IDs")
            with contextlib.suppress(PackageNotFoundError):
                self._sdk_version = distribution_version("livepeer-gateway")

        self._timeout = timeout
        self._heartbeat_interval_override = heartbeat_interval_s
        self._unregister_on_close = unregister_on_close
        self._on_session_reserve = on_session_reserve
        self._on_session_release = on_session_release
        self._active_sessions: dict[str, str] = {}
        self._app_sessions: dict[str, dict[str, str]] = {}
        self.o2r_channel: LiveRunnerTrickleChannel | None = None
        self._o2r_reader: ChannelReader | None = None
        self._startup_lock = asyncio.Lock()
        self._start_attempted = False
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None

    async def start(self) -> LiveRunnerRegistration:
        if self._close_task is not None:
            raise LivepeerGatewayError("Live runner registration is closed")
        async with self._startup_lock:
            if self._heartbeat_task is None:
                if self._close_task is not None:
                    raise LivepeerGatewayError("Live runner registration is closed")
                if self._use_app_snapshot and self._start_attempted:
                    raise LivepeerGatewayError("Live runner snapshot startup already attempted")
                self._start_attempted = True
                await self._send_heartbeat()
                self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        return self

    @property
    def app_ids(self) -> tuple[str, ...]:
        """App route IDs in configuration order. Unassigned IDs are empty strings."""
        if self._use_app_snapshot:
            return tuple(options.id for options in self._apps)
        return (self.runner_id,)

    @property
    def active_session_ids(self) -> tuple[str, ...]:
        if self._use_app_snapshot:
            return tuple(session_id for sessions in self._app_sessions.values() for session_id in sessions)
        return tuple(self._active_sessions)

    def active_session_ids_for(self, app_id: str) -> tuple[str, ...]:
        """Return active session IDs for the given app route."""
        return tuple(self._sessions_for_app(app_id.strip()) or ())

    def _sessions_for_app(self, app_id: str) -> dict[str, str] | None:
        if self._use_app_snapshot:
            return self._app_sessions.get(app_id)
        return self._active_sessions if app_id == self.runner_id else None

    async def close(self) -> None:
        caller = asyncio.current_task()
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close(caller))
        elif self._o2r_reader is not None and self._o2r_reader.callback_task() is caller:
            # Cleanup may be waiting for this callback to exit.
            return
        await asyncio.shield(self._close_task)

    async def _close(self, caller: asyncio.Task[Any] | None) -> None:
        async with self._startup_lock:
            heartbeat_task, self._heartbeat_task = self._heartbeat_task, None
        if heartbeat_task is not None:
            heartbeat_task.cancel()

        o2r_reader = self._o2r_reader
        if o2r_reader is not None and o2r_reader.callback_task() is not caller:
            try:
                await o2r_reader.close(wait_callback=False)
            except Exception:
                _LOG.exception("Live runner O2R reader failed during shutdown")
        self._o2r_reader = None

        if heartbeat_task is not None:
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                _LOG.debug("Live runner heartbeat task cancelled during shutdown")
            except Exception:
                _LOG.exception("Live runner heartbeat task failed during shutdown")

        if self._unregister_on_close and self.runner_id:
            secret = self._heartbeat_secret
            if not secret:
                _LOG.warning("Skipping live runner unregister without heartbeat secret")
                return
            try:
                await _post_empty(
                    _join_endpoint(self.orchestrator_url, f"/runners/{quote(self.runner_id, safe='')}/unregister"),
                    headers={"Authorization": secret},
                    timeout=self._timeout,
                )
            except Exception:
                _LOG.debug("Live runner unregister failed", exc_info=True)

    async def __aenter__(self) -> LiveRunnerRegistration:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def stop_session(self, session_id: str, *, app_id: str = "") -> None:
        """Stop a reserved session using its cached token. Snapshots require app_id."""
        app_id = self._session_route(app_id)
        if self._use_app_snapshot and not app_id:
            raise LivepeerGatewayError("Live runner session stop requires app_id")
        session_id = session_id.strip()
        sessions = self._sessions_for_app(app_id)
        token = sessions.get(session_id) if sessions is not None else None
        if not token:
            raise LivepeerGatewayError(f"Live runner session {session_id!r} has no session token")
        endpoint, headers = _session_request(
            session_id, self.orchestrator_url, "stop", route_id=app_id, session_token=token,
        )
        await _post_empty(endpoint, headers=headers, timeout=self._timeout)
        if sessions is not None and sessions.get(session_id) == token:
            del sessions[session_id]

    def _session_route(self, app_id: str) -> str:
        return app_id.strip() or ("" if self._use_app_snapshot else self.runner_id)

    async def create_trickle_channels(
        self,
        session: str | LiveRunnerSessionRequest,
        channels: list[LiveRunnerTrickleChannelRequest],
        *,
        session_token: str = "",
        app_id: str = "",
    ) -> list[LiveRunnerTrickleChannel]:
        """Create channels from an incoming request or a session ID and app route."""
        return await create_trickle_channels(
            session,
            channels,
            orchestrator_url=self.orchestrator_url,
            app_id=self._session_route(app_id),
            session_token=session_token,
            timeout=self._timeout,
        )

    async def remove_trickle_channels(
        self,
        session: str | LiveRunnerSessionRequest,
        channels: list[str],
        *,
        session_token: str = "",
        app_id: str = "",
    ) -> list[str]:
        """Remove channels from an incoming request or a session ID and app route."""
        return await remove_trickle_channels(
            session,
            channels,
            orchestrator_url=self.orchestrator_url,
            app_id=self._session_route(app_id),
            session_token=session_token,
            timeout=self._timeout,
        )

    async def create_proxy(
        self,
        session: str | LiveRunnerSessionRequest,
        target_url: str | None = None,
        *,
        session_token: str = "",
        app_id: str = "",
        timeout: float | None = None,
    ) -> LiveRunnerProxy:
        """Create a public proxy URL. Pass app_id with a snapshot app's session ID."""
        return await create_proxy(
            session,
            target_url,
            orchestrator_url=self.orchestrator_url,
            app_id=self._session_route(app_id),
            session_token=session_token,
            timeout=self._timeout if timeout is None else timeout,
        )

    def _payload(self) -> dict[str, Any]:
        if self._use_app_snapshot:
            payload: dict[str, Any] = {
                "apps": [app._payload(self._app_sessions.get(app.id, ())) for app in self._apps],
            }
            if self._sdk_version:
                payload["version"] = self._sdk_version
        else:
            payload = self._apps[0]._payload(self._active_sessions)
        if self.runner_id:
            payload["runner_id"] = self.runner_id
        return payload

    async def _heartbeat_loop(self) -> None:
        while self._close_task is None:
            await asyncio.sleep(self.heartbeat_interval_s)
            if self._close_task is not None:
                return
            try:
                await self._send_heartbeat()
            except LivepeerGatewayError as exc:
                _LOG.warning("Live runner heartbeat failed; retrying on next interval: %s", exc)
            except Exception:
                _LOG.warning("Live runner heartbeat failed; retrying on next interval", exc_info=True)

    async def _send_heartbeat(self) -> None:
        is_initial_heartbeat = self._heartbeat_secret is None
        auth = self._heartbeat_secret or self._bootstrap_secret
        request_orchestrator_url = self.orchestrator_url
        if is_initial_heartbeat:
            _LOG.info(
                "Registering live runner with orchestrator %s",
                request_orchestrator_url,
            )
        try:
            data = await self._post_heartbeat(auth)
        except LivepeerGatewayError as exc:
            if is_initial_heartbeat or not _is_invalid_authorization_error(exc):
                raise
            _LOG.info("Live runner heartbeat authorization expired; resetting heartbeat auth")
            self._heartbeat_secret = None
            is_initial_heartbeat = True
            data = await self._post_heartbeat(self._bootstrap_secret)

        runner_id = data.get("runner_id")
        if not isinstance(runner_id, str) or not runner_id.strip():
            raise LivepeerGatewayError("Live runner heartbeat response missing runner_id")
        runner_id = runner_id.strip()
        if self._use_app_snapshot and self.runner_id and runner_id != self.runner_id:
            raise LivepeerGatewayError("Live runner heartbeat response changed runner_id")
        app_ids = self._heartbeat_app_ids(data.get("apps")) if self._use_app_snapshot else ()
        orchestrator = data.get("orchestrator")
        orchestrator_url = self.orchestrator_url
        if isinstance(orchestrator, str) and orchestrator.strip():
            orchestrator_url = _normalize_http_base(orchestrator)
        heartbeat_secret = data.get("heartbeat_secret")
        heartbeat_secret = heartbeat_secret.strip() if isinstance(heartbeat_secret, str) else ""
        if is_initial_heartbeat and not heartbeat_secret:
            raise LivepeerGatewayError("Live runner heartbeat response missing heartbeat_secret")

        self.runner_id = runner_id
        self.orchestrator_url = orchestrator_url
        if app_ids and is_initial_heartbeat:
            self._apps = tuple(
                replace(app, id=app_id) for app, app_id in zip(self._apps, app_ids, strict=True)
            )
            self._app_sessions = {app_id: {} for app_id in app_ids}
            self._retire_o2r()
        if is_initial_heartbeat:
            if self.orchestrator_url != request_orchestrator_url:
                _LOG.info(
                    "Live runner registration using orchestrator %s returned by %s",
                    self.orchestrator_url,
                    request_orchestrator_url,
                )
            else:
                _LOG.info(
                    "Live runner registration using orchestrator %s",
                    self.orchestrator_url,
                )

        if self._heartbeat_interval_override is None:
            self.heartbeat_interval_s = _parse_go_duration_s(
                data.get("heartbeat_interval"),
                default=_DEFAULT_HEARTBEAT_INTERVAL_S,
            )
        self.heartbeat_ttl_s = _parse_go_duration_s(data.get("heartbeat_ttl"), default=None)

        if heartbeat_secret:
            self._heartbeat_secret = heartbeat_secret

        if is_initial_heartbeat or self._use_app_snapshot:
            self._start_o2r(data.get("o2r"))

    def _heartbeat_app_ids(self, value: object) -> list[str]:
        if not isinstance(value, list) or len(value) < len(self._apps):
            raise LivepeerGatewayError("Live runner heartbeat response missing apps")
        ids: list[str] = []
        for entry in value:
            app_id = entry.get("id") if isinstance(entry, dict) else None
            if not isinstance(app_id, str) or not _APP_ID_RE.fullmatch(app_id):
                raise LivepeerGatewayError("Live runner heartbeat response contains an invalid app ID")
            ids.append(app_id)
        if len(set(ids)) != len(ids):
            raise LivepeerGatewayError("Live runner heartbeat response contains duplicate app IDs")
        configured_ids = ids[:len(self._apps)]
        for options, app_id in zip(self._apps, configured_ids, strict=True):
            if options.id and options.id != app_id:
                raise LivepeerGatewayError(f"Live runner heartbeat response changed app ID {options.id!r}")
        return configured_ids

    async def _post_heartbeat(self, auth: str) -> dict[str, Any]:
        return await post_json(
            _join_endpoint(self.orchestrator_url, "/runners/heartbeat"),
            self._payload(),
            headers={"Authorization": auth},
            timeout=self._timeout,
        )

    def _start_o2r(self, value: object) -> None:
        if self._close_task is not None:
            return
        if not _is_trickle_channel_response(value):
            if value is not None:
                _LOG.warning("Ignoring malformed live runner O2R channel: %r", value)
            return
        channel = cast(LiveRunnerTrickleChannel, value)
        url = channel.get("url", "").strip()
        if not url:
            return
        start_seq = 0
        if (old_reader := self._o2r_reader) and old_reader.events_url.rstrip("/") == url.rstrip("/"):
            # A snapshot callback can keep running after its prefetch fails.
            task, sub = old_reader.callback_task(), old_reader._subscriber
            if task and not task.done() and (
                self._use_app_snapshot or sub is None
                or not (sub._closing or sub._errored or sub._pending_get and "Lp-Trickle-Closed" in sub._pending_get.headers)
            ):
                self.o2r_channel = channel
                return
            if self._use_app_snapshot:
                start_seq = old_reader._next_seq

        self._retire_o2r()

        async def on_event(message: dict[str, Any]) -> None:
            if self._o2r_reader is reader:
                await self._handle_o2r_message(message)
            if (
                self._close_task is not None or self._o2r_reader is not reader
            ) and reader.callback_task() is asyncio.current_task():
                raise asyncio.CancelledError

        reader = ChannelReader(url, start_seq=start_seq, on_event=on_event)
        self.o2r_channel = channel
        self._o2r_reader = reader

    def _retire_o2r(self) -> None:
        reader, self._o2r_reader = self._o2r_reader, None
        self.o2r_channel = None
        if reader is not None and (task := reader.callback_task()) and not task.done():
            if reader._subscriber is None or not reader._subscriber._closing:
                task.cancel()

    async def _handle_o2r_message(self, message: dict[str, Any]) -> None:
        if self._close_task is not None or message.get("keep") == "alive":
            return

        event = message.get("event")
        session_id = message.get("session")
        if event not in ("reserved", "released") or not isinstance(session_id, str) or not session_id.strip():
            _LOG.warning("Ignoring unknown live runner O2R message: %r", message)
            return

        session_id = session_id.strip()
        typed_event = cast(Literal["reserved", "released"], event)
        app_id = message.get("app_id")
        app_id = app_id.strip() if isinstance(app_id, str) else ""
        if self._use_app_snapshot:
            sessions = self._app_sessions.get(app_id)
            if sessions is None:
                _LOG.warning("Ignoring live runner O2R message for unknown app ID %r", app_id)
                return
        else:
            app_id = app_id or self.runner_id
            sessions = self._active_sessions
        session_token = ""
        if typed_event == "reserved":
            token = message.get("session_token")
            session_token = token.strip() if isinstance(token, str) else ""
            if session_token or session_id not in sessions:
                sessions[session_id] = session_token
        elif sessions.pop(session_id, None) is None:
            _LOG.debug("Live runner session %s was already released", session_id)

        timestamp = message.get("timestamp")
        callback = self._on_session_reserve if typed_event == "reserved" else self._on_session_release
        if callback is None:
            return

        session_event = LiveRunnerSessionEvent(
            session_id=session_id,
            event=typed_event,
            timestamp=timestamp if isinstance(timestamp, str) else None,
            raw=message,
            session_token=session_token,
            app_id=app_id,
        )
        try:
            result = callback(session_event)
            if inspect.isawaitable(result):
                await result
        except Exception:
            _LOG.exception("Live runner %s callback failed for session %s", typed_event, session_id)


async def register_runner(
    orchestrator_url: str,
    *,
    secret: str,
    runner_url: str | None = None,
    app: str | None = None,
    apps: Sequence[LiveRunnerAppOptions] | None = None,
    price: int | float | str = 0,
    currency: str = "usd",
    unit: str = "hour",
    runner_id: str = "",
    mode: str = "persistent",
    proxy: bool = False,
    version: str = "",
    metadata: str = "",
    status: str = "ready",
    capacity: int = 1,
    gpu: LiveRunnerGPU | None = None,
    auto_detect_gpu: bool = True,
    timeout: float = 5.0,
    heartbeat_interval_s: float | None = None,
    unregister_on_close: bool = True,
    on_session_reserve: LiveRunnerSessionCallback | None = None,
    on_session_release: LiveRunnerSessionCallback | None = None,
) -> LiveRunnerRegistration:
    """Register a runner using scalar app settings or an app snapshot."""
    price_info = None
    if apps is None or (price, currency, unit) != (0, "usd", "hour"):
        price_info = LiveRunnerPriceInfo(price, currency, unit)
    registration = LiveRunnerRegistration(
        orchestrator_url=orchestrator_url,
        secret=secret,
        runner_url=runner_url,
        app=app,
        price_info=price_info,
        apps=apps,
        runner_id=runner_id,
        mode=mode,
        proxy=proxy,
        version=version,
        metadata=metadata,
        status=status,
        capacity=capacity,
        gpu=gpu,
        timeout=timeout,
        heartbeat_interval_s=heartbeat_interval_s,
        unregister_on_close=unregister_on_close,
        on_session_reserve=on_session_reserve,
        on_session_release=on_session_release,
    )
    if auto_detect_gpu and any(options.gpu is None for options in registration._apps):
        if (detected_gpu := detect_process_gpu()) is not None:
            registration._apps = tuple(
                replace(options, gpu=detected_gpu) if options.gpu is None else options
                for options in registration._apps
            )
    return await registration.start()


async def create_trickle_channels(
    session: str | LiveRunnerSessionRequest,
    channels: list[LiveRunnerTrickleChannelRequest],
    *,
    orchestrator_url: str = "",
    runner_id: str = "",
    app_id: str = "",
    session_token: str = "",
    timeout: float = 5.0,
) -> list[LiveRunnerTrickleChannel]:
    """Create trickle channels for a live runner app session."""
    endpoint, headers = _session_request(
        session, orchestrator_url, "channels",
        route_id=app_id.strip() or runner_id,
        session_token=session_token,
    )
    _validate_trickle_channel_requests(channels)
    data = await post_json(endpoint, {"channels": channels}, headers=headers, timeout=timeout)
    response_channels = data.get("channels")
    if not isinstance(response_channels, list) or not all(
        _is_trickle_channel_response(channel) for channel in response_channels
    ):
        raise LivepeerGatewayError("Live runner trickle channel create response missing channels")
    return cast(list[LiveRunnerTrickleChannel], response_channels)


async def remove_trickle_channels(
    session: str | LiveRunnerSessionRequest,
    channels: list[str],
    *,
    orchestrator_url: str = "",
    runner_id: str = "",
    app_id: str = "",
    session_token: str = "",
    timeout: float = 5.0,
) -> list[str]:
    """Remove trickle channels for a live runner app session."""
    endpoint, headers = _session_request(
        session, orchestrator_url, "channels",
        route_id=app_id.strip() or runner_id,
        session_token=session_token,
    )
    data = await request_json(
        endpoint,
        method="DELETE",
        payload={"channels": channels},
        headers=headers,
        timeout=timeout,
    )
    if not isinstance(data, dict):
        raise LivepeerGatewayError(
            f"Live runner trickle channel remove expected JSON object, got {type(data).__name__}"
        )
    deleted = data.get("deleted")
    if not isinstance(deleted, list) or not all(isinstance(channel, str) for channel in deleted):
        raise LivepeerGatewayError("Live runner trickle channel remove response missing deleted")
    return deleted


async def create_proxy(
    session: str | LiveRunnerSessionRequest,
    target_url: str | None = None,
    *,
    orchestrator_url: str = "",
    runner_id: str = "",
    app_id: str = "",
    session_token: str = "",
    timeout: float = 5.0,
) -> LiveRunnerProxy:
    """Create a public proxy URL for a live runner app session or target."""
    endpoint, headers = _session_request(
        session, orchestrator_url, "proxy",
        route_id=app_id.strip() or runner_id,
        session_token=session_token,
    )
    payload: dict[str, str] = {}
    if target_url is not None:
        if not isinstance(target_url, str):
            raise LivepeerGatewayError("Live runner proxy request target_url must be a string")
        if target_url.strip():
            payload["target_url"] = target_url.strip()
    data = await post_json(endpoint, payload, headers=headers, timeout=timeout)
    if not isinstance(data, dict):
        raise LivepeerGatewayError(
            f"Live runner proxy create expected JSON object, got {type(data).__name__}"
        )
    proxy_id = data.get("proxy_id")
    proxy_url = data.get("url")
    if not isinstance(proxy_id, str) or not proxy_id.strip() or not isinstance(proxy_url, str) or not proxy_url.strip():
        raise LivepeerGatewayError("Live runner proxy create response missing proxy_id or url")
    return LiveRunnerProxy(proxy_id=proxy_id.strip(), url=proxy_url.strip())


@overload
async def call_runner(
    runner_url: str = ...,
    *,
    runner: LiveRunnerInstance | None = ...,
    payload: RunnerPayload = ...,
    content_type: str | None = ...,
    method: str = ...,
    signer_url: str | None = ...,
    signer_headers: dict[str, str] | None = ...,
    payment_unit: str | None = ...,
    timeout: float = ...,
    max_payment_challenge_retries: int = ...,
    on_payment_session: LivePaymentSessionCallback | None = ...,
    validate_url: Callable[[str], None] | None = ...,
    stream: Literal[False] = False,
) -> LiveRunnerCallResult:
    pass


@overload
async def call_runner(
    runner_url: str = ...,
    *,
    runner: LiveRunnerInstance | None = ...,
    payload: RunnerPayload = ...,
    content_type: str | None = ...,
    method: str = ...,
    signer_url: str | None = ...,
    signer_headers: dict[str, str] | None = ...,
    payment_unit: str | None = ...,
    timeout: float = ...,
    max_payment_challenge_retries: int = ...,
    on_payment_session: LivePaymentSessionCallback | None = ...,
    validate_url: Callable[[str], None] | None = ...,
    stream: Literal[True],
) -> LiveRunnerCallStream:
    pass


async def call_runner(
    runner_url: str = "",
    *,
    runner: LiveRunnerInstance | None = None,
    payload: RunnerPayload | _StreamState = None,
    content_type: str | None = None,
    method: str = "POST",
    signer_url: str | None = None,
    signer_headers: dict[str, str] | None = None,
    payment_unit: str | None = None,
    timeout: float = 5.0,
    max_payment_challenge_retries: int = 3,
    on_payment_session: LivePaymentSessionCallback | None = None,
    validate_url: Callable[[str], None] | None = None,
    stream: bool = False,
) -> LiveRunnerCallResult | LiveRunnerCallStream:
    """Call a runner once and return its result (or a live stream if ``stream=True``).

    With ``signer_url`` set, payment is automatic and **per call**: a 402 challenge is
    paid via the signer and retried (up to ``max_payment_challenge_retries``), one job,
    one upfront payment. Raises ``LivepeerHTTPError`` on non-402 errors.

    After a new payment session is obtained, `on_payment_session` is called.
    Metered renewals do not invoke it. The callback may be sync or
    async. Its exceptions propagate and abort the call.

    ``application/json`` and ``+json`` types parse into ``result.data``; anything else
    (an image, ndjson) comes back unparsed in ``result.content`` + ``result.content_type``.

    With ``validate_url``, the synchronous callback must raise to reject a runner or payment URL.
    Redirects from these endpoints are rejected before following them.

    The request asks for no particular format, so the app picks what it returns.

    Dictionaries serialize to JSON; strings encode as UTF-8; bytes and streams
    send raw data. ``content_type`` overrides the default ``application/json``
    for dictionaries or ``application/octet-stream`` for other bodies.
    Omitted/None payloads send an empty body. Bare files and async byte iterables
    use StreamPayload defaults (bounded replay buffering). For single-shot,
    on-chain runners, an empty request acquires the payment challenge before
    the source is read. A rejected on-chain upload may still consume input, so
    retries require replayability.
    """
    state = _stream_state(payload)
    owned = state is not None and not isinstance(payload, _StreamState)
    payload = state if state is not None else payload
    try:
        runner_url = runner_url.strip() or (runner.url.strip() if runner is not None else "")
        if not runner_url:
            raise LivepeerGatewayError("Live runner call requires runner_url")
        if validate_url is not None:
            validate_url(runner_url)
        redirect_options = {"refuse_redirects": True} if validate_url is not None else {}
        payment_type = _runner_payment_type(runner, payment_unit) if signer_url else ""
        probe_for_payment = state is not None and _is_onchain_single_shot(runner)
        max_price: LiveRunnerPriceInfo | None = None
        if signer_url and runner is not None and runner.price_info is not None:
            max_price = _pad_runner_price(runner.price_info)
        payer_headers: dict[str, str] = {}
        if signer_url:
            signer = await get_signer_info(signer_url, _freeze_headers(signer_headers))
            payer_headers[_LIVE_RUNNER_PAYER_ADDRESS_HEADER] = cast(str, signer.address)
            if signer.metadata is not None:
                payer_headers[_LIVE_RUNNER_PAYER_METADATA_HEADER] = signer.metadata
        challenge: LivePaymentChallenge | None = None
        attempts = (max(0, int(max_payment_challenge_retries)) + 1) * 2
        for attempt in range(attempts):
            payment_session: LivePaymentSession | None = None
            session_id = ""
            needs_ongoing_funding = False
            # No preferred format: the app, or the upstream it fronts, picks. Only
            # control-plane calls ask for JSON.
            request_headers = {"Accept": "*/*", **payer_headers}
            if content_type is not None:
                request_headers["Content-Type"] = content_type
            # Pending challenge means payment is needed.
            if challenge is not None:
                payment_session = LivePaymentSession(
                    signer_url=signer_url or "",
                    signer_headers=signer_headers,
                    type=payment_type,
                    challenge=challenge,
                    app=runner.app if runner is not None else None,
                    max_price=max_price.to_json() if max_price is not None else None,
                    **({"validate_url": validate_url} if validate_url is not None else {}),
                )
                try:
                    payment = await payment_session.get_payment()
                except SignerRefreshRequired as e:
                    if attempt + 1 >= attempts:
                        raise
                    # Could happen if embedded payment params expire; just retry in this case.
                    _LOG.info(
                        "Live runner reservation payment challenge needs refresh; retrying with a fresh challenge: %s",
                        e,
                    )
                    challenge = None
                    continue
                if on_payment_session is not None:
                    result = on_payment_session(payment_session)
                    if inspect.isawaitable(result):
                        await result
                request_headers["Livepeer-Payment"] = payment.payment
                request_headers["Livepeer-Segment"] = payment.seg_creds
                session_id = challenge.manifest_id

                # Metered pricing bills for as long as the work runs.
                needs_ongoing_funding = payment_type == "live"

            try:
                if probe_for_payment and challenge is None:
                    state.require_replayable()
                    # A complete empty request can traverse tunnels without an
                    # early continuation response releasing the upload source.
                    await _request_body(
                        runner_url,
                        method=method,
                        headers=request_headers,
                        timeout=timeout,
                        allow_redirects=False,
                        read_response_body=False,
                        **redirect_options,
                    )
                    raise LivepeerGatewayError(
                        f"Live runner payment challenge request expected HTTP 402 (url={runner_url})"
                    )
                if stream:
                    # Payment challenges are handled before returning a live response.
                    session, resp = await open_stream(
                        runner_url,
                        method=method,
                        payload=payload,
                        headers=request_headers or None,
                        connect_timeout=timeout,
                        **redirect_options,
                    )
                    call_stream = LiveRunnerCallStream(
                        resp.status,
                        resp.headers,
                        runner_url,
                        runner,
                        None if payment_type == "fixed" else payment_session,
                        session,
                        resp,
                    )
                    # The stream outlives this call, so it owns the funding.
                    if needs_ongoing_funding:
                        call_stream._start_payments(cast(LivePaymentSession, payment_session))
                    if owned:
                        call_stream._payload_state = state
                        owned = False
                    return call_stream

                # The request ends with this call, so the funding ends with it.
                pay_task = (
                    _start_funding(cast(LivePaymentSession, payment_session))
                    if needs_ongoing_funding
                    else None
                )
                try:
                    body, response_content_type = await _request_body(
                        runner_url,
                        method=method,
                        payload=payload,
                        headers=request_headers,
                        timeout=timeout,
                        **redirect_options,
                    )
                finally:
                    await _stop_funding(pay_task)
                # Non-JSON bodies (an image, ndjson) are handed back unparsed in `content`.
                is_json = _is_json_content_type(response_content_type)
                data: dict[str, Any] = {}
                if is_json:
                    try:
                        data = json.loads(body)
                    except (UnicodeDecodeError, json.JSONDecodeError) as e:
                        raise LivepeerGatewayError(
                            f"HTTP JSON error: endpoint did not return valid JSON: {e} "
                            f"(url={runner_url}, content_type={response_content_type})"
                        ) from e
                    if not isinstance(data, dict):
                        raise LivepeerGatewayError(
                            f"Live runner call expected JSON object, got {type(data).__name__}"
                        )
                return LiveRunnerCallResult(
                    data,
                    runner_url=runner_url,
                    runner=runner,
                    session_id=(
                        session_id
                        or (data["session_id"].strip() if isinstance(data.get("session_id"), str) else "")
                    ),
                    payment_session=None if payment_type == "fixed" else payment_session,
                    content=None if is_json else body,
                    content_type=response_content_type,
                )
            except LivepeerHTTPError as e:
                if e.status_code != 402:
                    raise
                if not signer_url:
                    raise LivepeerGatewayError("Live runner on-chain call requires signer_url") from e
                if state is not None:
                    state.require_replayable(e)
                challenge = _parse_runner_payment_challenge(e)
                continue

        raise LivepeerGatewayError("Live runner call exhausted payment challenge retries")
    finally:
        if owned:
            await state.aclose()


def _parse_runner_payment_challenge(error: LivepeerHTTPError) -> LivePaymentChallenge:
    try:
        data = json.loads(error.body)
    except json.JSONDecodeError as e:
        raise LivepeerGatewayError("Live runner payment challenge response was not valid JSON") from e
    if not isinstance(data, dict):
        raise LivepeerGatewayError("Live runner payment challenge response must be a JSON object")

    payment_params = data.get("payment_params")
    manifest_id = data.get("manifest_id")
    payment_url = data.get("payment_url")
    if not isinstance(payment_params, str) or not payment_params:
        raise LivepeerGatewayError("Live runner payment challenge missing payment_params")
    if not isinstance(manifest_id, str) or not manifest_id:
        raise LivepeerGatewayError("Live runner payment challenge missing manifest_id")
    if not isinstance(payment_url, str) or not payment_url:
        raise LivepeerGatewayError("Live runner payment challenge missing payment_url")

    return LivePaymentChallenge(
        payment_params=payment_params,
        manifest_id=manifest_id,
        payment_url=payment_url,
    )


def _start_funding(
    payment_session: LivePaymentSession,
    on_released: Callable[[], None] | None = None,
) -> asyncio.Task[None]:
    """Run payments in the background for as long as the caller keeps the task."""

    async def _fund() -> None:
        released = await payment_session.run_payments()
        if released and on_released is not None:
            on_released()

    return asyncio.create_task(_fund())


async def _stop_funding(task: asyncio.Task[None] | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _is_onchain_single_shot(runner: LiveRunnerInstance | None) -> bool:
    if runner is None or runner.mode != "single-shot" or runner.price_info is None:
        return False
    try:
        price = Decimal(str(runner.price_info.price).strip())
    except InvalidOperation:
        return False
    return price.is_finite() and price > 0


def _runner_payment_type(
    runner: LiveRunnerInstance | None,
    payment_unit: str | None = None,
) -> str:
    # Discovery supplies price_info.unit; direct calls may supply payment_unit instead.
    # If both are present, they must agree.
    explicit_unit = str(payment_unit or "").strip().lower()
    discovered_unit = (
        str(runner.price_info.unit or "").strip().lower()
        if runner is not None and runner.price_info is not None
        else ""
    )
    if explicit_unit and discovered_unit and explicit_unit != discovered_unit:
        raise LivepeerGatewayError(
            "payment_unit conflicts with runner price metadata"
        )
    unit = discovered_unit or explicit_unit
    if unit:
        payment_type = _RUNNER_PAYMENT_TYPES_BY_UNIT.get(unit)
        if payment_type is None:
            supported = ", ".join(sorted(_RUNNER_PAYMENT_TYPES_BY_UNIT))
            raise LivepeerGatewayError(
                f"Unsupported live runner payment unit {unit!r}; expected one of {supported}"
            )
        return payment_type

    return "live"


def _pad_runner_price(
    price_info: LiveRunnerPriceInfo,
) -> LiveRunnerPriceInfo:
    price = Decimal(str(price_info.price).strip())
    # Signer is strict about discovery price being less than actual price. Handle
    # fluctuations between discovery price and actual price; 1.2% should cover 95%
    # of hourly ETH-USD price changes.
    return replace(price_info, price=float(price * Decimal("1.012")))


def _live_runner_price_info_from_json(value: object) -> LiveRunnerPriceInfo | None:
    if not isinstance(value, dict):
        return None
    price = value.get("price")
    if isinstance(price, bool) or not isinstance(price, (int, float, str)):
        return None
    currency = value.get("currency")
    unit = value.get("unit")
    return LiveRunnerPriceInfo(
        price=price,
        currency=currency.strip().lower() if isinstance(currency, str) else "",
        unit=unit.strip().lower() if isinstance(unit, str) else "",
    )


async def stop_runner_session(
    session: LiveRunnerSession | LiveRunnerSessionRequest,
    *,
    timeout: float = 5.0,
    validate_url: Callable[[str], None] | None = None,
) -> None:
    """Stop a session. A URL validator also disables redirects for the stop request."""
    request_headers: dict[str, str] = {}
    if isinstance(session, LiveRunnerSession):
        # This helper is also the public cleanup path, so callers that do not
        # use aclose() still stop local funding before the remote reservation.
        await session.stop_payments()
        if session.released:
            return
        url = _join_endpoint(session.control_url, "stop")
    else:
        headers = getattr(session, "headers", None)
        get = getattr(headers, "get", None)
        control_url = get("Livepeer-Session-Control", "") if callable(get) else ""
        token = get("Livepeer-Session-Token", "") if callable(get) else ""
        if not isinstance(control_url, str) or not control_url.strip():
            raise LivepeerGatewayError("Live runner session stop requires session_control")
        url = _join_endpoint(control_url, "stop")
        if isinstance(token, str) and token.strip():
            request_headers = {"Livepeer-Session-Token": token}
    if validate_url is not None:
        validate_url(url)
    await _post_empty(
        url,
        headers=request_headers,
        timeout=timeout,
        **({"refuse_redirects": True} if validate_url is not None else {}),
    )
    if isinstance(session, LiveRunnerSession):
        session.released = True


def detect_process_gpu() -> LiveRunnerGPU | None:
    for detector in (_detect_gpu_pynvml, _detect_gpu_torch, _detect_gpu_nvidia_smi):
        try:
            gpu = detector()
        except Exception:
            _LOG.debug("GPU auto-discovery detector failed: %s", detector.__name__, exc_info=True)
            continue
        if gpu is not None:
            return gpu
    return None


def _normalize_http_base(url: str) -> str:
    url = url.strip()
    normalized = url if "://" in url else f"https://{url}"
    parsed = urlparse(normalized)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise LivepeerGatewayError(f"Invalid orchestrator URL: {url!r}")
    path = parsed.path.rstrip("/")
    return urlunparse((parsed.scheme, parsed.netloc, path, "", parsed.query, ""))


def _join_endpoint(base_url: str, suffix: str) -> str:
    parsed = urlparse(_normalize_http_base(base_url))
    suffix_path = suffix if suffix.startswith("/") else f"/{suffix}"
    path = f"{parsed.path.rstrip('/')}{suffix_path}"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", parsed.query, ""))


def _parse_go_duration_s(value: object, *, default: float | None) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return default
    match = _DURATION_RE.match(value)
    if not match:
        return default
    number = float(match.group("value"))
    unit = match.group("unit")
    scale = {
        "ns": 1e-9,
        "us": 1e-6,
        "\u00b5s": 1e-6,
        "ms": 1e-3,
        "s": 1.0,
        "m": 60.0,
        "h": 3600.0,
    }[unit]
    return number * scale


def _normalize_runner_mode(mode: str) -> str:
    normalized = mode.strip()
    if normalized not in _LIVE_RUNNER_MODES:
        raise ValueError(f"live runner mode must be one of {sorted(_LIVE_RUNNER_MODES)}")
    return normalized


def _is_invalid_authorization_error(exc: LivepeerGatewayError) -> bool:
    return isinstance(exc, LivepeerHTTPError) and exc.status_code == 401


def _session_request(
    session: str | LiveRunnerSessionRequest,
    orchestrator_url: str,
    operation: str,
    *,
    route_id: str,
    session_token: str = "",
) -> tuple[str, dict[str, str]]:
    get = getattr(getattr(session, "headers", None), "get", None)

    def header(name: str) -> str:
        value = get(name, "") if callable(get) else ""
        return value.strip() if isinstance(value, str) else ""

    control_url = header("Livepeer-Session-Control")
    session_id = session.strip() if isinstance(session, str) else header("Livepeer-Session-Id")
    token = session_token.strip() or header("Livepeer-Session-Token")
    if not session_id and not control_url:
        raise LivepeerGatewayError("Live runner session request requires session_id")
    if not token:
        raise LivepeerGatewayError("Live runner session request requires session_token")
    headers = {"Livepeer-Session-Token": token}
    if control_url:
        return _join_endpoint(control_url, operation), headers
    if not orchestrator_url:
        raise LivepeerGatewayError("Live runner session request requires session_control")
    route = header("Livepeer-Runner-Route") or route_id.strip()
    if not route:
        raise LivepeerGatewayError("Live runner session request requires app_id or Livepeer-Runner-Route")
    path = f"/runner/{quote(route, safe='')}/session/{quote(session_id, safe='')}/{operation}"
    return _join_endpoint(orchestrator_url, path), headers


def _validate_trickle_channel_requests(channels: list[LiveRunnerTrickleChannelRequest]) -> None:
    for channel in channels:
        if not isinstance(channel, dict):
            raise TypeError(f"trickle channel must be dict, got {type(channel).__name__}")
        if not isinstance(channel.get("name"), str):
            raise TypeError("trickle channel name must be str")
        if not isinstance(channel.get("mime_type"), str):
            raise TypeError("trickle channel mime_type must be str")


def _is_json_content_type(content_type: str) -> bool:
    mime = parse_mimetype(content_type)
    return mime.subtype == "json" or mime.suffix == "json"


def _is_trickle_channel_response(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    return all(
        isinstance(value.get(key), str)
        for key in ("name", "channel_name", "url", "mime_type")
    ) and ("internal_url" not in value or isinstance(value.get("internal_url"), str))


def _detect_gpu_pynvml() -> LiveRunnerGPU | None:
    try:
        import pynvml  # type: ignore[import-not-found]
    except Exception:
        return None

    pynvml.nvmlInit()
    try:
        index = _pynvml_process_device_index(pynvml)
        if index is None:
            index = _first_visible_cuda_index()
        if index is None:
            return None
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        uuid = _decode_maybe_bytes(pynvml.nvmlDeviceGetUUID(handle))
        name = _decode_maybe_bytes(pynvml.nvmlDeviceGetName(handle))
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return LiveRunnerGPU(id=uuid, name=name, vram_mb=int(getattr(mem, "total", 0)) // (1024 * 1024))
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _pynvml_process_device_index(pynvml: Any) -> int | None:
    pid = os.getpid()
    count = int(pynvml.nvmlDeviceGetCount())
    for index in range(count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        processes: list[Any] = []
        for name in ("nvmlDeviceGetComputeRunningProcesses_v2", "nvmlDeviceGetComputeRunningProcesses"):
            fn = getattr(pynvml, name, None)
            if fn is None:
                continue
            try:
                processes = list(fn(handle))
                break
            except Exception:
                continue
        if any(int(getattr(proc, "pid", -1)) == pid for proc in processes):
            return index
    return None


def _detect_gpu_torch() -> LiveRunnerGPU | None:
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        index = int(torch.cuda.current_device())
        props = torch.cuda.get_device_properties(index)
        name = str(getattr(props, "name", "") or torch.cuda.get_device_name(index))
        total = int(getattr(props, "total_memory", 0) or 0)
        return LiveRunnerGPU(id=str(index), name=name, vram_mb=total // (1024 * 1024))
    except Exception:
        _LOG.debug("torch.cuda GPU discovery failed", exc_info=True)
        return None


def _detect_gpu_nvidia_smi() -> LiveRunnerGPU | None:
    if shutil.which("nvidia-smi") is None:
        return None
    uuid = _nvidia_smi_process_gpu_uuid()
    rows = _nvidia_smi_gpu_rows()
    if not rows:
        return None
    if uuid:
        for row in rows:
            if row.get("uuid") == uuid:
                return _gpu_from_nvidia_smi_row(row)
    index = _first_visible_cuda_index()
    if index is not None:
        for row in rows:
            if row.get("index") == str(index):
                return _gpu_from_nvidia_smi_row(row)
    return _gpu_from_nvidia_smi_row(rows[0])


def _nvidia_smi_process_gpu_uuid() -> str:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except Exception:
        return ""
    pid = str(os.getpid())
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2 and parts[0] == pid:
            return parts[1]
    return ""


def _nvidia_smi_gpu_rows() -> list[dict[str, str]]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except Exception:
        return []
    rows = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",", maxsplit=3)]
        if len(parts) != 4:
            continue
        rows.append({"index": parts[0], "uuid": parts[1], "name": parts[2], "vram_mb": parts[3]})
    return rows


def _gpu_from_nvidia_smi_row(row: dict[str, str]) -> LiveRunnerGPU:
    try:
        vram_mb = int(float(row.get("vram_mb", "0")))
    except ValueError:
        vram_mb = 0
    return LiveRunnerGPU(id=row.get("uuid", ""), name=row.get("name", ""), vram_mb=vram_mb)


def _first_visible_cuda_index() -> int | None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return 0
    first = visible.split(",")[0].strip()
    if not first or first == "-1":
        return None
    if first.isdigit():
        return int(first)
    return 0


def _decode_maybe_bytes(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "")
