"""Register many Live Runner apps through a few runners.

`register_runner` registers one app per runner. Node limits each orchestrator to
256 runners, so a host with hundreds of apps runs out of runners long before it
runs out of apps (1,024 per orchestrator). Since livepeer/node v1.0.7 a runner
heartbeat may carry an ``apps`` list instead of one scalar app; this module
packs a host's apps into as few runners as the heartbeat body limit and the
node's per-runner app limit allow, keeps them alive, and unregisters them on
close.

Restarts: every runner created here can be written to a small state file
(``state_path``). On the next start, runners left behind by a process that died
without unregistering are unregistered first, so their apps stop counting
against the orchestrator's 1,024-app limit at once instead of after the
heartbeat TTL. Without this, a restart that registers ~900 apps while the old
~900 are still counted is refused "app capacity reached" until the TTL expires.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import signal
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast
from urllib.parse import quote, urlsplit

from .channel_reader import ChannelReader
from .errors import LivepeerGatewayError, LivepeerHTTPError
from .http import _post_empty, post_json
from .live_runner import (
    _DEFAULT_HEARTBEAT_INTERVAL_S,
    LiveRunnerGPU,
    LiveRunnerPriceInfo,
    LiveRunnerProxy,
    LiveRunnerSessionCallback,
    LiveRunnerSessionEvent,
    LiveRunnerSessionRequest,
    LiveRunnerTrickleChannel,
    LiveRunnerTrickleChannelRequest,
    _is_trickle_channel_response,
    _join_endpoint,
    _normalize_http_base,
    _normalize_runner_mode,
    _parse_go_duration_s,
    create_proxy,
    create_trickle_channels,
    detect_process_gpu,
    remove_trickle_channels,
)

_LOG = logging.getLogger(__name__)

# livepeer/node reads at most 1 MiB of a control request body (orchestrator/http.go maxControlBody).
NODE_MAX_CONTROL_BODY = 1 << 20
# Leave room under that limit: session ids are added to an app entry while it runs.
DEFAULT_MAX_HEARTBEAT_BYTES = 768 * 1024
# Node v1.0.7-v1.0.11 accept 512 apps in one runner heartbeat; v1.0.12 and later accept 1,024.
# 512 works on both; pass 1024 only when every orchestrator is v1.0.12 or later.
DEFAULT_MAX_APPS_PER_RUNNER = 512
NODE_MAX_APPS_PER_RUNNER = 1024
# Space kept per capacity slot for one session id in the app's `session_ids` list. A paid session's id is the
# caller's segment manifest id, any route-safe id up to 128 bytes (registry.go validRouteID), so the worst case
# is 128 bytes, two quotes and the ", " separator.
SESSION_ID_RESERVE_BYTES = 128 + 4
# Node app ids are at most 128 bytes (validRouteID).
_APP_ID_RESERVE_BYTES = len(', "id": ""') + 128
_ENVELOPE_RESERVE_BYTES = 512
_DEFAULT_TIMEOUT_S = 10.0

# Node older than v1.0.7 ignores `apps` and validates the empty scalar app instead.
_LEGACY_HEARTBEAT_ERRORS = (
    "app and capacity between 1 and 10000 are required",
    "runner_url must be an absolute",
)


class LiveRunnerAppsUnsupported(LivepeerGatewayError):
    """The orchestrator does not accept multi-app heartbeats (livepeer/node older than v1.0.7)."""


class LiveRunnerTooManyApps(LivepeerGatewayError):
    """The orchestrator refused the heartbeat because it carries more apps than one runner may hold."""


@dataclass(frozen=True)
class LiveRunnerApp:
    """One app to register. `key` identifies it locally (default: `app`) and must be unique in a group."""

    app: str
    runner_url: str
    price_info: LiveRunnerPriceInfo
    mode: str = "persistent"
    proxy: bool = False
    openapi_url: str = ""
    version: str = ""
    metadata: str = ""
    status: str = "ready"
    capacity: int = 1
    gpu: LiveRunnerGPU | None = None
    key: str = ""
    on_session_reserve: LiveRunnerSessionCallback | None = None
    on_session_release: LiveRunnerSessionCallback | None = None

    def __post_init__(self) -> None:
        _validate_app(self)

    @property
    def name(self) -> str:
        return self.key or self.app

    def entry(self, *, app_id: str = "", session_ids: Sequence[str] = (), gpu: LiveRunnerGPU | None = None) -> dict[str, Any]:
        """The app's element of a heartbeat's `apps` list."""
        entry: dict[str, Any] = {
            "runner_url": self.runner_url,
            "app": self.app,
            "mode": _normalize_runner_mode(self.mode),
            "capacity": self.capacity,
            "price_info": self.price_info.to_json(),
            "session_ids": list(session_ids),
            "status": self.status,
            "version": self.version,
            "metadata": self.metadata,
            "proxy": self.proxy,
        }
        if app_id:
            entry["id"] = app_id
        if self.openapi_url:
            entry["openapi_url"] = self.openapi_url
        gpu_json = (self.gpu or gpu).to_json() if (self.gpu or gpu) is not None else {}
        if gpu_json:
            entry["gpu"] = gpu_json
        return entry


def _is_absolute_http_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


def _validate_app(app: LiveRunnerApp) -> None:
    """Refuse locally what livepeer/node refuses (orchestrator/registry.go validateApp).

    Node v1.0.7+ answers an invalid app entry with the same messages an older node gives for the scalar app it
    expects, so an invalid app must never reach the node: it would read as "node older than v1.0.7".
    """
    if not app.app:
        raise ValueError("live runner app name is required")
    if not 0 <= app.capacity <= 10000:
        raise ValueError(f"app {app.name!r}: capacity must be between 0 (meaning 1) and 10000")
    if not _is_absolute_http_url(app.runner_url):
        raise ValueError(f"app {app.name!r}: runner_url must be an absolute HTTP or HTTPS URL")
    if app.openapi_url and not _is_absolute_http_url(app.openapi_url):
        raise ValueError(f"app {app.name!r}: openapi_url must be an absolute HTTP or HTTPS URL")
    _normalize_runner_mode(app.mode)
    unit = str(app.price_info.unit or "hour").strip().lower()
    if unit not in ("hour", "fixed"):
        raise ValueError(f"app {app.name!r}: price_info.unit must be hour or fixed")
    if app.gpu is not None and app.gpu.vram_mb < 0:
        raise ValueError(f"app {app.name!r}: GPU VRAM must be nonnegative")


def _json_size(value: object) -> int:
    # Serialised exactly as the request body is (http._request_parts: json.dumps with its default separators).
    return len(json.dumps(value).encode("utf-8"))


def app_entry_budget(app: LiveRunnerApp, *, gpu: LiveRunnerGPU | None = None) -> int:
    """Worst-case bytes `app` adds to a heartbeat body: its entry, its node id and a session id per slot."""
    return _json_size(app.entry(gpu=gpu)) + 2 + _APP_ID_RESERVE_BYTES + max(app.capacity, 1) * SESSION_ID_RESERVE_BYTES


def plan_runner_batches(
    apps: Sequence[LiveRunnerApp],
    *,
    max_body_bytes: int = DEFAULT_MAX_HEARTBEAT_BYTES,
    max_apps_per_runner: int = DEFAULT_MAX_APPS_PER_RUNNER,
    gpu: LiveRunnerGPU | None = None,
) -> list[list[LiveRunnerApp]]:
    """Split `apps`, in order, into the fewest runners whose heartbeats fit both limits.

    Order is kept, so the apps a caller lists first land in the first runners, which are registered first.
    """
    if max_body_bytes > NODE_MAX_CONTROL_BODY:
        raise ValueError(f"max_body_bytes must not exceed the node's {NODE_MAX_CONTROL_BODY}-byte control body limit")
    if not 1 <= max_apps_per_runner <= NODE_MAX_APPS_PER_RUNNER:
        raise ValueError(f"max_apps_per_runner must be between 1 and {NODE_MAX_APPS_PER_RUNNER}")
    batches: list[list[LiveRunnerApp]] = []
    current: list[LiveRunnerApp] = []
    used = _ENVELOPE_RESERVE_BYTES
    for app in apps:
        size = app_entry_budget(app, gpu=gpu)
        if _ENVELOPE_RESERVE_BYTES + size > max_body_bytes:
            raise ValueError(f"app {app.name!r} alone needs {size} bytes, over the {max_body_bytes}-byte heartbeat budget")
        if current and (len(current) >= max_apps_per_runner or used + size > max_body_bytes):
            batches.append(current)
            current, used = [], _ENVELOPE_RESERVE_BYTES
        current.append(app)
        used += size
    if current:
        batches.append(current)
    return batches


def _http_error_message(exc: LivepeerHTTPError) -> str:
    try:
        data = json.loads(exc.body)
    except (TypeError, ValueError):
        return exc.body or ""
    if isinstance(data, dict) and isinstance(data.get("error"), str):
        return data["error"]
    return exc.body or ""


def _seq_conflict(exc: LivepeerHTTPError) -> int | None:
    if exc.status_code != 409:
        return None
    try:
        data = json.loads(exc.body)
    except (TypeError, ValueError):
        return None
    seq = data.get("seq") if isinstance(data, dict) else None
    return seq if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0 else None


class LiveRunnerAppHandle:
    """One registered app. `runner_id` is the node's app id: the route id used for session calls.

    It has the session methods of `LiveRunnerRegistration`, so code written for one app per runner keeps working.
    """

    def __init__(self, spec: LiveRunnerApp, runner: LiveRunnerAppsRegistration) -> None:
        self.spec = spec
        self.app_id = ""
        self._runner = runner
        self._active_sessions: dict[str, str] = {}

    @property
    def app(self) -> str:
        return self.spec.app

    @property
    def runner_id(self) -> str:
        return self.app_id

    @property
    def owner_runner_id(self) -> str:
        return self._runner.runner_id

    @property
    def orchestrator_url(self) -> str:
        return self._runner.orchestrator_url

    @property
    def active_session_ids(self) -> tuple[str, ...]:
        return tuple(self._active_sessions)

    async def stop_session(self, session_id: str) -> None:
        """Stop a reserved session using its cached token."""
        session_id = session_id.strip()
        token = self._active_sessions.get(session_id)
        if not token:
            raise LivepeerGatewayError(f"Live runner session {session_id!r} has no session token")
        await _post_empty(
            _join_endpoint(
                self.orchestrator_url,
                f"/runner/{quote(self.app_id, safe='')}/session/{quote(session_id, safe='')}/stop",
            ),
            headers={"Livepeer-Session-Token": token},
            timeout=self._runner.timeout,
        )
        if self._active_sessions.get(session_id) == token:
            self._active_sessions.pop(session_id, None)

    async def create_trickle_channels(
        self,
        session: str | LiveRunnerSessionRequest,
        channels: list[LiveRunnerTrickleChannelRequest],
        *,
        session_token: str = "",
    ) -> list[LiveRunnerTrickleChannel]:
        return await create_trickle_channels(
            session, channels, orchestrator_url=self.orchestrator_url, runner_id=self.app_id,
            session_token=session_token, timeout=self._runner.timeout,
        )

    async def remove_trickle_channels(
        self,
        session: str | LiveRunnerSessionRequest,
        channels: list[str],
        *,
        session_token: str = "",
    ) -> list[str]:
        return await remove_trickle_channels(
            session, channels, orchestrator_url=self.orchestrator_url, runner_id=self.app_id,
            session_token=session_token, timeout=self._runner.timeout,
        )

    async def create_proxy(
        self,
        session: str | LiveRunnerSessionRequest,
        target_url: str | None = None,
        *,
        session_token: str = "",
        timeout: float | None = None,
    ) -> LiveRunnerProxy:
        return await create_proxy(
            session, target_url, orchestrator_url=self.orchestrator_url, runner_id=self.app_id,
            session_token=session_token, timeout=self._runner.timeout if timeout is None else timeout,
        )

    async def close(self) -> None:
        """Apps share their runner; closing one app is a no-op. Close the group (or runner) instead."""


class LiveRunnerAppsRegistration:
    """One runner carrying many apps in each heartbeat (livepeer/node v1.0.7+)."""

    def __init__(
        self,
        *,
        orchestrator_url: str,
        secret: str,
        apps: Sequence[LiveRunnerApp],
        version: str = "",
        gpu: LiveRunnerGPU | None = None,
        timeout: float = _DEFAULT_TIMEOUT_S,
        heartbeat_interval_s: float | None = None,
        unregister_on_close: bool = True,
        on_registered: Any = None,
    ) -> None:
        if not apps:
            raise ValueError("a runner needs at least one app")
        names = [app.name for app in apps]
        if len(set(names)) != len(names):
            raise ValueError("app keys must be unique within a runner")
        self.orchestrator_url = _normalize_http_base(orchestrator_url)
        self.requested_orchestrator_url = self.orchestrator_url
        self.runner_id = ""
        self.timeout = timeout
        self.heartbeat_interval_s = heartbeat_interval_s or _DEFAULT_HEARTBEAT_INTERVAL_S
        self.heartbeat_ttl_s: float | None = None
        self.last_body_bytes = 0
        self.apps: dict[str, LiveRunnerAppHandle] = {app.name: LiveRunnerAppHandle(app, self) for app in apps}
        self._by_app_id: dict[str, LiveRunnerAppHandle] = {}
        self._bootstrap_secret = secret
        self._heartbeat_secret: str | None = None
        self._seq = 0
        self._version = version
        self._gpu = gpu
        self._heartbeat_interval_override = heartbeat_interval_s
        self._unregister_on_close = unregister_on_close
        self._on_registered = on_registered
        self._lock = asyncio.Lock()
        self._closed = False
        self._task: asyncio.Task[None] | None = None
        self._o2r_reader: ChannelReader | None = None
        self._o2r_task: asyncio.Task[None] | None = None
        self.o2r_channel: LiveRunnerTrickleChannel | None = None

    @property
    def credential(self) -> str | None:
        return self._heartbeat_secret

    @property
    def registered(self) -> bool:
        return bool(self.runner_id and self._heartbeat_secret)

    async def start(self) -> LiveRunnerAppsRegistration:
        await self._send_heartbeat()
        # Node lists a new runner's apps in discovery only after a second, confirming heartbeat; send it now
        # instead of one interval later so a restart is served again as soon as possible.
        try:
            await self._send_heartbeat()
        except LivepeerGatewayError as exc:
            _LOG.warning("Live runner %s confirming heartbeat failed; retrying on next interval: %s", self.runner_id, exc)
        self._task = asyncio.create_task(self._heartbeat_loop())
        return self

    async def close(self) -> None:
        self._closed = True
        reader, self._o2r_reader, self._o2r_task = self._o2r_reader, None, None
        if reader is not None:
            try:
                await reader.close(wait_callback=False)
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOG.exception("Live runner O2R reader failed during shutdown")
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self._unregister_on_close and self.registered:
            await self.unregister()

    async def unregister(self) -> bool:
        """Remove this runner and all its apps from the orchestrator now. True when the node confirmed it."""
        secret = self._heartbeat_secret
        if not self.runner_id or not secret:
            return False
        ok = await unregister_runner(self.orchestrator_url, self.runner_id, secret, timeout=self.timeout)
        if ok:
            self._heartbeat_secret = None
        return ok

    async def __aenter__(self) -> LiveRunnerAppsRegistration:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def handle_for_app_id(self, app_id: str) -> LiveRunnerAppHandle | None:
        return self._by_app_id.get(app_id)

    def _payload(self) -> dict[str, Any]:
        self._seq += 1
        payload: dict[str, Any] = {
            "seq": self._seq,
            "version": self._version,
            "apps": [
                handle.spec.entry(app_id=handle.app_id, session_ids=handle.active_session_ids, gpu=self._gpu)
                for handle in self.apps.values()
            ],
        }
        if self.runner_id:
            payload["runner_id"] = self.runner_id
        return payload

    async def _heartbeat_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(self.heartbeat_interval_s)
            if self._closed:
                return
            try:
                if await self._send_heartbeat() and not self._closed:
                    # Registered again (the node expired or forgot the runner): node lists the apps in discovery
                    # only after a confirming heartbeat, so send it now rather than one interval later.
                    await self._send_heartbeat()
            except LivepeerGatewayError as exc:
                _LOG.warning("Live runner %s heartbeat failed; retrying on next interval: %s", self.runner_id, exc)
            except Exception:
                _LOG.warning("Live runner %s heartbeat failed; retrying on next interval", self.runner_id, exc_info=True)

    async def _send_heartbeat(self) -> bool:
        """Send one heartbeat. True when it registered the runner (first heartbeat or registered again)."""
        async with self._lock:
            initial = self._heartbeat_secret is None
            try:
                data = await self._post_heartbeat(self._heartbeat_secret or self._bootstrap_secret, initial=initial)
            except LivepeerHTTPError as exc:
                if initial or exc.status_code != 401:
                    raise
                # The node no longer knows this runner (it expired or the node restarted): register it again.
                _LOG.warning("Live runner %s credential refused; registering its %d apps again", self.runner_id, len(self.apps))
                self._heartbeat_secret = None
                self._seq = 0
                initial = True
                data = await self._post_heartbeat(self._bootstrap_secret, initial=True)
            self._apply_response(data, initial=initial)
        if initial and self._on_registered is not None:
            self._on_registered(self)
        return initial

    async def _post_heartbeat(self, auth: str, *, initial: bool) -> dict[str, Any]:
        url = _join_endpoint(self.orchestrator_url, "/runners/heartbeat")
        for attempt in range(2):
            payload = self._payload()
            self.last_body_bytes = _json_size(payload)
            if self.last_body_bytes > NODE_MAX_CONTROL_BODY:
                _LOG.error(
                    "Live runner %s heartbeat is %d bytes, over the node's %d-byte limit; it will be refused",
                    self.runner_id or "(new)", self.last_body_bytes, NODE_MAX_CONTROL_BODY,
                )
            try:
                return await post_json(url, payload, headers={"Authorization": auth}, timeout=self.timeout)
            except LivepeerHTTPError as exc:
                message = _http_error_message(exc)
                if exc.status_code == 400 and initial and any(m in message for m in _LEGACY_HEARTBEAT_ERRORS):
                    raise LiveRunnerAppsUnsupported(
                        f"orchestrator {self.orchestrator_url} does not accept multi-app heartbeats "
                        f"(livepeer/node older than v1.0.7?): {message}"
                    ) from exc
                if exc.status_code == 400 and "too many apps in heartbeat" in message:
                    raise LiveRunnerTooManyApps(
                        f"orchestrator {self.orchestrator_url} refused {len(self.apps)} apps in one runner: {message}"
                    ) from exc
                seq = _seq_conflict(exc)
                if seq is not None and attempt == 0:
                    _LOG.info("Live runner %s seq behind the node's %d; resending", self.runner_id, seq)
                    self._seq = seq
                    continue
                raise
        raise AssertionError("unreachable")

    def _apply_response(self, data: dict[str, Any], *, initial: bool) -> None:
        runner_id = data.get("runner_id")
        if not isinstance(runner_id, str) or not runner_id.strip():
            raise LivepeerGatewayError("Live runner heartbeat response missing runner_id")
        self.runner_id = runner_id.strip()
        orchestrator = data.get("orchestrator")
        if isinstance(orchestrator, str) and orchestrator.strip():
            self.orchestrator_url = _normalize_http_base(orchestrator)
        if self._heartbeat_interval_override is None:
            self.heartbeat_interval_s = cast(
                float, _parse_go_duration_s(data.get("heartbeat_interval"), default=_DEFAULT_HEARTBEAT_INTERVAL_S)
            )
        self.heartbeat_ttl_s = _parse_go_duration_s(data.get("heartbeat_ttl"), default=None)
        seq = data.get("seq")
        if isinstance(seq, int) and not isinstance(seq, bool) and seq > self._seq:
            self._seq = seq
        secret = data.get("heartbeat_secret")
        if isinstance(secret, str) and secret.strip():
            self._heartbeat_secret = secret.strip()
        elif initial:
            raise LivepeerGatewayError("Live runner heartbeat response missing heartbeat_secret")

        # Node answers the requested apps first, in request order, then any app it is still draining.
        apps = data.get("apps")
        handles = list(self.apps.values())
        if not isinstance(apps, list) or len(apps) < len(handles):
            raise LivepeerGatewayError(
                f"Live runner heartbeat response lists {len(apps) if isinstance(apps, list) else 0} apps; sent {len(handles)}"
            )
        by_id: dict[str, LiveRunnerAppHandle] = {}
        for handle, entry in zip(handles, apps, strict=False):
            app_id = entry.get("id") if isinstance(entry, dict) else None
            if not isinstance(app_id, str) or not app_id.strip():
                raise LivepeerGatewayError("Live runner heartbeat response app is missing its id")
            if handle.app_id and handle.app_id != app_id and not initial:
                _LOG.warning("Live runner app %s changed id %s -> %s", handle.spec.name, handle.app_id, app_id)
            handle.app_id = app_id.strip()
            by_id[handle.app_id] = handle
        self._by_app_id = by_id
        if initial:
            _LOG.info(
                "Registered live runner %s with %d apps at %s (%d-byte heartbeat)",
                self.runner_id, len(handles), self.orchestrator_url, self.last_body_bytes,
            )
            self._start_o2r(data.get("o2r"))

    def _start_o2r(self, value: object) -> None:
        if self._closed or not _is_trickle_channel_response(value):
            if value is not None and not self._closed:
                _LOG.warning("Ignoring malformed live runner O2R channel: %r", value)
            return
        channel = cast(LiveRunnerTrickleChannel, value)
        url = channel.get("url", "").strip()
        if not url:
            return
        self.o2r_channel = channel
        old_task = self._o2r_task
        if old_task is not None and not old_task.done():
            old_task.cancel()
        reader = ChannelReader(url, start_seq=0, on_event=self._handle_o2r_message)
        self._o2r_reader = reader
        self._o2r_task = reader.callback_task()

    async def _handle_o2r_message(self, message: dict[str, Any]) -> None:
        if message.get("keep") == "alive":
            return
        event = message.get("event")
        session_id = message.get("session")
        if event not in ("reserved", "released") or not isinstance(session_id, str) or not session_id.strip():
            _LOG.debug("Ignoring live runner O2R message: %r", {k: v for k, v in message.items() if k != "session_token"})
            return
        session_id = session_id.strip()
        app_id = message.get("app_id")
        handle = self._by_app_id.get(app_id) if isinstance(app_id, str) else None
        if handle is None and len(self.apps) == 1:
            handle = next(iter(self.apps.values()))
        if handle is None:
            _LOG.warning("Live runner %s O2R %s for unknown app %r (session %s)", self.runner_id, event, app_id, session_id)
            return
        typed_event = cast(Literal["reserved", "released"], event)
        token = ""
        if typed_event == "reserved":
            raw_token = message.get("session_token")
            token = raw_token.strip() if isinstance(raw_token, str) else ""
            if token or session_id not in handle._active_sessions:
                handle._active_sessions[session_id] = token
        else:
            handle._active_sessions.pop(session_id, None)
        callback = handle.spec.on_session_reserve if typed_event == "reserved" else handle.spec.on_session_release
        if callback is None:
            return
        timestamp = message.get("timestamp")
        session_event = LiveRunnerSessionEvent(
            session_id=session_id,
            event=typed_event,
            timestamp=timestamp if isinstance(timestamp, str) else None,
            raw=message,
            session_token=token,
        )
        try:
            result = callback(session_event)
            if inspect.isawaitable(result):
                await result
        except Exception:
            _LOG.exception("Live runner %s callback failed for app %s session %s", typed_event, handle.spec.name, session_id)


async def unregister_runner(orchestrator_url: str, runner_id: str, credential: str, *, timeout: float = _DEFAULT_TIMEOUT_S) -> bool:
    """Unregister `runner_id` with its heartbeat credential. True when the node removed it or no longer knows it."""
    try:
        await _post_empty(
            _join_endpoint(_normalize_http_base(orchestrator_url), f"/runners/{quote(runner_id, safe='')}/unregister"),
            headers={"Authorization": credential},
            timeout=timeout,
        )
        return True
    except LivepeerHTTPError as exc:
        if exc.status_code in (401, 404):
            # 404: already gone. 401: the node holds another credential for that id, so ours is gone too.
            return True
        _LOG.warning("Live runner %s unregister failed: %s", runner_id, exc)
    except Exception as exc:
        _LOG.warning("Live runner %s unregister failed: %s", runner_id, exc)
    return False


class LiveRunnerAppGroup:
    """All the runners that carry one host's apps.

    `apps` maps each registered app's key to its handle; `pending` lists the keys whose runner the orchestrator
    refused (for example "app capacity reached"). Call `retry_pending()` to try those again.
    """

    def __init__(
        self,
        *,
        orchestrator_url: str,
        secret: str,
        apps: Sequence[LiveRunnerApp],
        version: str = "",
        gpu: LiveRunnerGPU | None = None,
        max_body_bytes: int = DEFAULT_MAX_HEARTBEAT_BYTES,
        max_apps_per_runner: int = DEFAULT_MAX_APPS_PER_RUNNER,
        timeout: float = _DEFAULT_TIMEOUT_S,
        heartbeat_interval_s: float | None = None,
        unregister_on_close: bool = True,
        state_path: str | os.PathLike[str] | None = None,
    ) -> None:
        duplicates = sorted(name for name, n in Counter(app.name for app in apps).items() if n > 1)
        if duplicates:
            raise ValueError(f"app keys must be unique: {duplicates}")
        self.orchestrator_url = _normalize_http_base(orchestrator_url)
        self.runners: list[LiveRunnerAppsRegistration] = []
        self.last_errors: dict[str, str] = {}
        self._secret = secret
        self._version = version
        self._gpu = gpu
        self._max_body_bytes = max_body_bytes
        self._max_apps_per_runner = max_apps_per_runner
        self._timeout = timeout
        self._heartbeat_interval_s = heartbeat_interval_s
        self._unregister_on_close = unregister_on_close
        self._state_path = os.fspath(state_path) if state_path is not None else None
        self._pending: list[list[LiveRunnerApp]] = plan_runner_batches(
            apps, max_body_bytes=max_body_bytes, max_apps_per_runner=max_apps_per_runner, gpu=gpu,
        )
        self._closed = False
        self._signal_task: asyncio.Task[None] | None = None
        self._handles: dict[str, LiveRunnerAppHandle] = {}
        # Runners a previous process left that could not be unregistered yet: kept in the state file.
        self._unreclaimed: list[dict[str, Any]] = []
        # True once the node accepted a multi-app heartbeat from this group: it is v1.0.7+ from then on.
        self._multi_app_accepted = False
        self._state_lock: Any = None

    @property
    def apps(self) -> dict[str, LiveRunnerAppHandle]:
        return {name: handle for runner in self.runners for name, handle in runner.apps.items()}

    @property
    def pending(self) -> list[str]:
        return [app.name for batch in self._pending for app in batch]

    async def start(self) -> LiveRunnerAppGroup:
        """Reclaim runners a previous process left behind, then register every batch, in order.

        Raises `LiveRunnerAppsUnsupported` when the orchestrator is older than livepeer/node v1.0.7.
        """
        await self.reclaim_stale_runners()
        await self.retry_pending(raise_unsupported=True)
        return self

    async def retry_pending(self, *, raise_unsupported: bool = False) -> list[str]:
        """Register the batches still pending, in order; returns the keys that are still pending.

        No app is ever dropped: a batch that fails for any reason, or that was not tried because this call was
        cancelled or raised, stays pending.
        """
        if self._closed:
            return self.pending
        batches, self._pending = self._pending, []
        self.last_errors = {}
        runner: LiveRunnerAppsRegistration | None = None
        try:
            while batches:
                batch = batches[0]
                runner = LiveRunnerAppsRegistration(
                    orchestrator_url=self.orchestrator_url,
                    secret=self._secret,
                    apps=batch,
                    version=self._version,
                    gpu=self._gpu,
                    timeout=self._timeout,
                    heartbeat_interval_s=self._heartbeat_interval_s,
                    unregister_on_close=self._unregister_on_close,
                    on_registered=self._on_registered,
                )
                try:
                    await runner.start()
                except LiveRunnerAppsUnsupported as exc:
                    if not self._multi_app_accepted:
                        if raise_unsupported:
                            raise
                        break
                    # This node already took a multi-app runner from this group, so it is not too old: the
                    # refusal is about this batch. Keep it pending like any other refusal.
                    self._refused(batches.pop(0), str(exc))
                    continue
                except LiveRunnerTooManyApps as exc:
                    batches.pop(0)
                    if len(batch) == 1:
                        self._refused(batch, str(exc))
                        continue
                    half = len(batch) // 2
                    _LOG.warning("%s; splitting into runners of %d and %d apps", exc, half, len(batch) - half)
                    batches[:0] = [batch[:half], batch[half:]]
                    continue
                except LivepeerGatewayError as exc:
                    batches.pop(0)
                    message = _http_error_message(exc) if isinstance(exc, LivepeerHTTPError) else str(exc)
                    # A refused runner leaves nothing registered, but it may have been created before the response
                    # was lost; it expires after the node's heartbeat TTL.
                    self._refused(batch, message)
                    continue
                batches.pop(0)
                started, runner = runner, None
                if self._closed:
                    # close() ran while this runner was registering, so it did not unregister it: do it here.
                    await started.close()
                    self._save_state()
                    break
                self.runners.append(started)
                self._save_state()
        finally:
            # Cancelled or raised while `runner` was registering: if the node already accepted it, adopt it so
            # close() unregisters it (and the state file keeps it). Every batch not registered stays pending.
            if runner is not None and runner.registered and runner not in self.runners and batches:
                batches.pop(0)
                if self._closed:
                    with contextlib.suppress(Exception):
                        await runner.close()
                else:
                    self.runners.append(runner)
            self._pending.extend(batches)
        return self.pending

    def _refused(self, batch: list[LiveRunnerApp], message: str) -> None:
        _LOG.warning(
            "Live runner with %d apps (%s .. %s) refused by %s: %s",
            len(batch), batch[0].name, batch[-1].name, self.orchestrator_url, message,
        )
        for app in batch:
            self.last_errors[app.name] = message
        self._pending.append(batch)

    async def reclaim_stale_runners(self) -> int:
        """Unregister the runners recorded in `state_path` by a process that did not unregister them.

        Their apps would otherwise count against the orchestrator's app limit until the heartbeat TTL expires.
        """
        if not self._state_path or not self._lock_state():
            return 0
        state = _read_state(self._state_path)
        if state and state.get("version") != _STATE_VERSION:
            _LOG.warning("Ignoring live runner state %s: version %r, expected %d", self._state_path, state.get("version"), _STATE_VERSION)
            state = {}
        stale = [
            r for r in state.get("runners", [])
            if isinstance(r, dict) and isinstance(r.get("runner_id"), str) and r["runner_id"]
            and isinstance(r.get("credential"), str) and r["credential"]
        ]
        if not stale:
            self._unreclaimed = []
            self._write_state([])
            return 0
        done = await asyncio.gather(*(
            unregister_runner(
                str(r.get("orchestrator_url") or self.orchestrator_url), r["runner_id"], r["credential"],
                timeout=self._timeout,
            )
            for r in stale
        ))
        # A runner that could not be unregistered now (node unreachable) stays in the state file for the next start;
        # it expires on its own after the node's heartbeat TTL.
        self._unreclaimed = [r for r, ok in zip(stale, done, strict=True) if not ok]
        _LOG.info("Unregistered %d of %d runners left by a previous process", sum(done), len(done))
        self._write_state([])
        return sum(done)

    def _lock_state(self) -> bool:
        """Hold an exclusive lock on the state file for this group's life; False when another process holds it.

        Two live processes sharing one state file would unregister each other's runners at start and overwrite each
        other's entries, so the second one runs without the state file instead.
        """
        if self._state_lock is not None or not self._state_path:
            return self._state_lock is not None
        try:
            import fcntl
        except ImportError:  # pragma: no cover - not POSIX: no lock, single writer assumed
            self._state_lock = True
            return True
        lock_path = self._state_path + ".lock"
        try:
            os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            _LOG.warning("Cannot open live runner state lock %s: %s; running without a state file", lock_path, exc)
            self._state_path = None
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            _LOG.error(
                "Live runner state %s is in use by another process; this group runs without it (no reclaim at start)",
                self._state_path,
            )
            self._state_path = None
            return False
        self._state_lock = fd
        return True

    def _unlock_state(self) -> None:
        # After the lock is released another process may own the file: never write it again.
        self._state_path = None
        fd, self._state_lock = self._state_lock, None
        if isinstance(fd, int) and not isinstance(fd, bool):
            with contextlib.suppress(OSError):
                os.close(fd)

    async def close(self) -> None:
        """Stop every heartbeat and unregister every runner (in parallel)."""
        if self._closed and not self.runners:
            return
        self._closed = True
        runners, self.runners = self.runners, []
        results = await asyncio.gather(*(runner.close() for runner in runners), return_exceptions=True)
        for runner, result in zip(runners, results, strict=True):
            if isinstance(result, BaseException):
                _LOG.warning("Live runner %s close failed: %s", runner.runner_id, result)
        # Keep a runner that could not be unregistered in the state file, so the next start reclaims it.
        leftover = [runner for runner in runners if runner.registered and self._unregister_on_close]
        self._write_state([_state_entry(runner) for runner in leftover])
        self._unlock_state()
        if leftover:
            _LOG.warning("%d live runners were not unregistered; the next start will reclaim them", len(leftover))

    def add_signal_handlers(self, signals: Iterable[signal.Signals] = (signal.SIGTERM, signal.SIGINT)) -> None:
        """On these signals, unregister every runner, then stop the running event loop.

        For apps with their own lifespan (aiohttp, ASGI) call `close()` from the lifespan end instead.
        """
        loop = asyncio.get_running_loop()

        def _on_signal() -> None:
            if self._signal_task is None:
                self._signal_task = loop.create_task(self._close_and_stop(loop))

        for sig in signals:
            loop.add_signal_handler(sig, _on_signal)

    async def _close_and_stop(self, loop: asyncio.AbstractEventLoop) -> None:
        try:
            await self.close()
        finally:
            loop.stop()

    async def __aenter__(self) -> LiveRunnerAppGroup:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def handle(self, key: str) -> LiveRunnerAppHandle | None:
        """The handle of app `key` once its runner has registered (also during that runner's start), else None."""
        return self._handles.get(key)

    def _on_registered(self, runner: LiveRunnerAppsRegistration) -> None:
        self._multi_app_accepted = True
        self._handles.update(runner.apps)
        self._save_state(runner)

    def _save_state(self, registering: LiveRunnerAppsRegistration | None = None) -> None:
        runners = [*self.runners, *([registering] if registering is not None and registering not in self.runners else [])]
        self._write_state([_state_entry(r) for r in runners if r.registered])

    def _write_state(self, runners: list[dict[str, Any]]) -> None:
        if not self._state_path or not self._lock_state():
            return
        runners = [*runners, *self._unreclaimed]
        try:
            _write_state(self._state_path, {"version": _STATE_VERSION, "orchestrator": self.orchestrator_url, "runners": runners})
        except OSError as exc:
            _LOG.warning("Cannot write live runner state %s: %s", self._state_path, exc)


_STATE_VERSION = 1


def _state_entry(runner: LiveRunnerAppsRegistration) -> dict[str, Any]:
    return {"runner_id": runner.runner_id, "credential": runner.credential, "orchestrator_url": runner.orchestrator_url}


def _read_state(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        _LOG.warning("Ignoring unreadable live runner state %s: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def _write_state(path: str, data: dict[str, Any]) -> None:
    """Write atomically, readable by the owner only: the file holds runner credentials."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".runner-state-", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


async def register_apps(
    orchestrator_url: str,
    *,
    secret: str,
    apps: Sequence[LiveRunnerApp],
    version: str = "",
    gpu: LiveRunnerGPU | None = None,
    auto_detect_gpu: bool = True,
    max_body_bytes: int = DEFAULT_MAX_HEARTBEAT_BYTES,
    max_apps_per_runner: int = DEFAULT_MAX_APPS_PER_RUNNER,
    timeout: float = _DEFAULT_TIMEOUT_S,
    heartbeat_interval_s: float | None = None,
    unregister_on_close: bool = True,
    state_path: str | os.PathLike[str] | None = None,
) -> LiveRunnerAppGroup:
    """Register `apps` through the fewest runners, in the order given.

    Apps whose runner is refused stay in `group.pending`; call `group.retry_pending()` later. Raises
    `LiveRunnerAppsUnsupported` when the orchestrator is older than livepeer/node v1.0.7: register those apps one
    per runner with `register_runner` instead.
    """
    if gpu is None and auto_detect_gpu:
        gpu = detect_process_gpu()
    group = LiveRunnerAppGroup(
        orchestrator_url=orchestrator_url,
        secret=secret,
        apps=apps,
        version=version,
        gpu=gpu,
        max_body_bytes=max_body_bytes,
        max_apps_per_runner=max_apps_per_runner,
        timeout=timeout,
        heartbeat_interval_s=heartbeat_interval_s,
        unregister_on_close=unregister_on_close,
        state_path=state_path,
    )
    return await group.start()
