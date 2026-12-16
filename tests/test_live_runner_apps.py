from __future__ import annotations

import json
import os
import stat
from typing import Any
from unittest import mock

import pytest

from livepeer_gateway import live_runner_apps
from livepeer_gateway.errors import LivepeerHTTPError
from livepeer_gateway.live_runner import LiveRunnerPriceInfo
from livepeer_gateway.live_runner_apps import (
    DEFAULT_MAX_APPS_PER_RUNNER,
    NODE_MAX_CONTROL_BODY,
    LiveRunnerApp,
    LiveRunnerAppsUnsupported,
    plan_runner_batches,
    register_apps,
)

ORCH = "http://orch.test:8935"
SECRET = "bootstrap-secret"

_SCALAR_FIELDS = {"app", "runner_url", "openapi_url", "mode", "proxy", "capacity", "price_info", "status", "metadata", "gpu", "session_ids"}


class FakeNode:
    """The parts of livepeer/node v1.0.13 orchestrator/registry.go Heartbeat and Unregister these tests rely on."""

    def __init__(self, *, max_runners: int = 256, max_apps_per_runner: int = 1024, max_apps: int = 1024, legacy: bool = False) -> None:
        self.max_runners = max_runners
        self.max_apps_per_runner = max_apps_per_runner
        self.max_apps = max_apps
        self.legacy = legacy
        self.runners: dict[str, dict[str, Any]] = {}
        self.heartbeats: list[tuple[dict[str, Any], str, int]] = []
        self.unregistered: list[str] = []
        self._next = 0

    def _id(self, prefix: str) -> str:
        self._next += 1
        return f"{prefix}{self._next:05d}"

    @property
    def app_count(self) -> int:
        return sum(len(r["apps"]) for r in self.runners.values())

    def expire_all(self) -> None:
        self.runners.clear()

    def _fail(self, url: str, status: int, error: str, **extra: Any) -> LivepeerHTTPError:
        return LivepeerHTTPError(status, url, json.dumps({"error": error, **extra}))

    async def post_json(self, url: str, payload: dict[str, Any], *, headers: dict[str, str], timeout: float) -> dict[str, Any]:
        assert url == f"{ORCH}/runners/heartbeat"
        body = json.dumps(payload).encode()
        auth = headers["Authorization"]
        self.heartbeats.append((json.loads(body), auth, len(body)))
        if len(body) > NODE_MAX_CONTROL_BODY:
            raise self._fail(url, 400, "invalid heartbeat JSON")
        if self.legacy:
            raise self._fail(url, 400, "app and capacity between 1 and 10000 are required")
        if "apps" in payload and _SCALAR_FIELDS & set(payload):
            raise self._fail(url, 400, "apps cannot be mixed with scalar fields")
        apps = payload["apps"]
        if len(apps) > self.max_apps_per_runner:
            raise self._fail(url, 400, "too many apps in heartbeat")
        current = self.runners.get(payload.get("runner_id", ""))
        confirm = current is not None
        resp: dict[str, Any] = {"heartbeat_interval": "5s", "heartbeat_ttl": "30s", "orchestrator": ORCH}
        if current is None:
            if auth != SECRET:
                raise self._fail(url, 401, "invalid runner credential")
            if len(self.runners) >= self.max_runners:
                raise self._fail(url, 503, "runner capacity reached")
            rid = payload.get("runner_id") or self._id("run-")
            current = {"id": rid, "credential": f"cred-{rid}-{self._next}", "seq": None, "apps": {}}
            resp["heartbeat_secret"] = current["credential"]
        else:
            if auth != current["credential"]:
                raise self._fail(url, 401, "invalid runner credential")
            if current["seq"] is not None and (payload.get("seq") is None or payload["seq"] <= current["seq"]):
                raise self._fail(url, 409, "seq must increase after owner opt-in", seq=current["seq"])
        if self.app_count - len(current["apps"]) + len(apps) > self.max_apps:
            raise self._fail(url, 503, "app capacity reached")
        if confirm and payload.get("seq") is not None:
            current["seq"] = payload["seq"]
        self.runners[current["id"]] = current
        out = []
        new_apps = {}
        for entry in apps:
            app_id = entry.get("id") or self._id("app-")
            new_apps[app_id] = entry
            out.append({"id": app_id, "status": "ready", "session_ids": []})
        current["apps"] = new_apps
        resp.update(runner_id=current["id"], apps=out, seq=current["seq"])
        return resp

    async def post_empty(self, url: str, *, headers: dict[str, str], timeout: float) -> None:
        prefix = f"{ORCH}/runners/"
        assert url.startswith(prefix) and url.endswith("/unregister"), url
        rid = url[len(prefix):-len("/unregister")]
        current = self.runners.get(rid)
        if current is None:
            raise self._fail(url, 404, "runner not found")
        if headers.get("Authorization") != current["credential"]:
            raise self._fail(url, 401, "invalid runner credential")
        del self.runners[rid]
        self.unregistered.append(rid)

    def patch(self):
        return mock.patch.multiple(
            live_runner_apps,
            post_json=mock.AsyncMock(side_effect=self.post_json),
            _post_empty=mock.AsyncMock(side_effect=self.post_empty),
        )


def _apps(n: int, *, capacity: int = 4, prefix: str = "storyboard/fal-model-") -> list[LiveRunnerApp]:
    return [
        LiveRunnerApp(
            app=f"{prefix}{i:04d}--1080p-10s",
            runner_url="http://fal-app:8990",
            price_info=LiveRunnerPriceInfo("0.123456", "usd", "fixed"),
            capacity=capacity,
        )
        for i in range(n)
    ]


def _crash(group: Any) -> None:
    """The process dies without unregistering: the OS releases its state-file lock, nothing else happens."""
    fd, group._state_lock, group._state_path = group._state_lock, None, None
    if isinstance(fd, int):
        os.close(fd)
    for runner in group.runners:
        if runner._task is not None:
            runner._task.cancel()


async def _register(node: FakeNode, apps: list[LiveRunnerApp], **kwargs: Any):
    kwargs.setdefault("auto_detect_gpu", False)
    kwargs.setdefault("heartbeat_interval_s", 3600)
    with node.patch():
        return await register_apps(ORCH, secret=SECRET, apps=apps, **kwargs)


class TestPlan:
    def test_860_apps_take_two_runners_by_default_and_fewer_apps_per_runner_cap_at_node_v1_0_12(self) -> None:
        apps = _apps(860)
        assert [len(b) for b in plan_runner_batches(apps)] == [512, 348]
        wide = plan_runner_batches(apps, max_apps_per_runner=1024)
        assert len(wide) == 2 and len(wide[0]) > 512

    def test_worst_case_heartbeat_on_the_wire_fits_the_budget(self) -> None:
        # Every slot holds a 128-byte session id (a paid session's id is the caller's manifest id) and every app a
        # 128-byte node id; the body is serialised exactly as http.post_json sends it.
        from livepeer_gateway.http import _request_parts

        apps = _apps(300, capacity=12)
        budget = 256 * 1024
        for batch in plan_runner_batches(apps, max_body_bytes=budget):
            payload = {
                "seq": 2**63, "version": "v" * 64, "runner_id": "r" * 128,
                "apps": [a.entry(app_id="i" * 128, session_ids=["s" * 128] * a.capacity) for a in batch],
            }
            _, _, body = _request_parts(ORCH, payload=payload)
            assert isinstance(body, bytes) and len(body) <= budget

    @pytest.mark.parametrize(
        "change",
        [
            {"app": ""},
            {"capacity": 10001},
            {"capacity": -1},
            {"runner_url": "fal-app:8990"},
            {"runner_url": "ftp://fal-app"},
            {"openapi_url": "/openapi.json"},
            {"mode": "batch"},
            {"price_info": LiveRunnerPriceInfo("1", "usd", "720p")},
        ],
    )
    def test_an_app_the_node_would_refuse_is_refused_locally(self, change: dict[str, Any]) -> None:
        # Node v1.0.7+ answers these with the messages an older node gives every multi-app heartbeat, so one bad
        # app must never reach it: it would be read as "node older than v1.0.7".
        fields: dict[str, Any] = {
            "app": "storyboard/fal-x", "runner_url": "http://fal-app:8990",
            "price_info": LiveRunnerPriceInfo("0.1", "usd", "fixed"),
        }
        with pytest.raises(ValueError):
            LiveRunnerApp(**{**fields, **change})
        LiveRunnerApp(**{**fields, "capacity": 0})  # node reads 0 as 1

    def test_body_budget_splits_before_the_app_limit(self) -> None:
        apps = _apps(100, capacity=50)
        batches = plan_runner_batches(apps, max_body_bytes=64 * 1024)
        assert len(batches) > 1
        assert sum(len(b) for b in batches) == 100
        # Worst case (every slot holding a session id, a 128-byte node id) stays under the budget.
        for batch in batches:
            worst = sum(live_runner_apps.app_entry_budget(a) for a in batch) + 512
            assert worst <= 64 * 1024

    def test_order_is_kept(self) -> None:
        apps = _apps(1100)
        flat = [a for b in plan_runner_batches(apps) for a in b]
        assert flat == apps

    def test_budget_above_node_limit_is_refused(self) -> None:
        with pytest.raises(ValueError):
            plan_runner_batches(_apps(1), max_body_bytes=NODE_MAX_CONTROL_BODY + 1)


class TestRegister:
    async def test_one_runner_carries_every_app_in_one_heartbeat(self) -> None:
        node = FakeNode()
        group = await _register(node, _apps(300))
        assert len(group.runners) == 1 and len(node.runners) == 1
        assert node.app_count == 300 and not group.pending
        first, auth, _ = node.heartbeats[0]
        assert auth == SECRET and "runner_id" not in first
        assert not (_SCALAR_FIELDS & set(first))
        assert len(first["apps"]) == 300
        # Second heartbeat confirms right away, with the runner credential, its id, the node ids and a higher seq.
        confirm, auth2, _ = node.heartbeats[1]
        runner = group.runners[0]
        assert auth2 == runner.credential != SECRET
        assert confirm["runner_id"] == runner.runner_id
        assert confirm["seq"] > first["seq"]
        assert [a["id"] for a in confirm["apps"]] == list(node.runners[runner.runner_id]["apps"])
        handle = group.apps["storyboard/fal-model-0007--1080p-10s"]
        assert group.handle("storyboard/fal-model-0007--1080p-10s") is handle
        assert group.handle("missing") is None
        assert handle.runner_id.startswith("app-") and handle.owner_runner_id == runner.runner_id

    async def test_each_later_heartbeat_raises_seq(self) -> None:
        node = FakeNode()
        group = await _register(node, _apps(3))
        runner = group.runners[0]
        with node.patch():
            for _ in range(3):
                await runner._send_heartbeat()
        seqs = [hb["seq"] for hb, _, _ in node.heartbeats]
        assert seqs == sorted(set(seqs))
        assert node.runners[runner.runner_id]["seq"] == seqs[-1]

    async def test_seq_conflict_resends_above_the_node_seq(self) -> None:
        node = FakeNode()
        group = await _register(node, _apps(3))
        runner = group.runners[0]
        node.runners[runner.runner_id]["seq"] = 10_000
        with node.patch():
            await runner._send_heartbeat()
        assert node.heartbeats[-1][0]["seq"] == 10_001
        assert node.heartbeats[-2][0]["seq"] < 10_000  # the refused attempt

    async def test_expired_runner_registers_again_with_the_same_ids(self) -> None:
        node = FakeNode()
        group = await _register(node, _apps(5))
        runner = group.runners[0]
        ids = [h.app_id for h in runner.apps.values()]
        old_credential = runner.credential
        node.expire_all()
        with node.patch():
            await runner._send_heartbeat()
        assert runner.credential != old_credential
        assert node.heartbeats[-1][1] == SECRET
        assert list(node.runners[runner.runner_id]["apps"]) == ids

    async def test_node_older_than_v1_0_7_is_reported(self) -> None:
        node = FakeNode(legacy=True)
        with pytest.raises(LiveRunnerAppsUnsupported):
            await _register(node, _apps(3))

    async def test_too_many_apps_for_the_node_splits_the_runner(self) -> None:
        node = FakeNode(max_apps_per_runner=200)
        group = await _register(node, _apps(500), max_apps_per_runner=DEFAULT_MAX_APPS_PER_RUNNER)
        assert not group.pending
        assert node.app_count == 500
        assert all(len(r["apps"]) <= 200 for r in node.runners.values())

    async def test_refused_runner_stays_pending_and_retries(self) -> None:
        node = FakeNode(max_apps=600)
        group = await _register(node, _apps(860))
        assert node.app_count == 512
        assert len(group.pending) == 348
        assert "app capacity reached" in group.last_errors[group.pending[0]]
        node.max_apps = 1024
        with node.patch():
            assert await group.retry_pending() == []
        assert node.app_count == 860 and len(group.runners) == 2

    async def test_close_unregisters_every_runner(self, tmp_path) -> None:
        node = FakeNode()
        state = tmp_path / "state.json"
        group = await _register(node, _apps(860), state_path=state)
        assert len(node.runners) == 2
        saved = json.loads(state.read_text())
        assert len(saved["runners"]) == 2
        assert stat.S_IMODE(os.stat(state).st_mode) == 0o600
        with node.patch():
            await group.close()
        assert node.runners == {} and len(node.unregistered) == 2
        assert json.loads(state.read_text())["runners"] == []

    async def test_signal_handler_unregisters(self) -> None:
        import asyncio
        import signal

        node = FakeNode()
        group = await _register(node, _apps(3))
        loop = asyncio.get_running_loop()
        with mock.patch.object(loop, "add_signal_handler") as add, mock.patch.object(loop, "stop") as stop:
            group.add_signal_handlers()
            handler = add.call_args_list[0].args[1]
            assert add.call_args_list[0].args[0] == signal.SIGTERM
            with node.patch():
                handler()
                await group._signal_task
        assert node.runners == {} and stop.called


class TestRestart:
    async def test_crash_restart_without_state_is_refused_until_the_ttl(self) -> None:
        node = FakeNode()
        await _register(node, _apps(860))  # the old process dies without unregistering
        restarted = await _register(node, _apps(860))
        # 860 old + 512 new > 1,024: every new runner is refused "app capacity reached" until the old ones expire.
        assert len(restarted.pending) == 860 and node.app_count == 860
        assert "app capacity reached" in restarted.last_errors[restarted.pending[0]]

    async def test_crash_restart_with_state_reclaims_and_registers_everything(self, tmp_path) -> None:
        node = FakeNode()
        state = tmp_path / "state.json"
        old = await _register(node, _apps(860), state_path=state)
        old_ids = {r.runner_id for r in old.runners}
        # Crash: no close(), the old runners keep counting against the 1,024-app limit.
        _crash(old)
        restarted = await _register(node, _apps(860), state_path=state)
        assert restarted.pending == []
        assert node.app_count == 860
        assert old_ids.isdisjoint(node.runners)
        assert set(node.unregistered) == old_ids

    async def test_graceful_restart_has_no_refusal(self) -> None:
        node = FakeNode()
        old = await _register(node, _apps(860))
        with node.patch():
            await old.close()
        restarted = await _register(node, _apps(860))
        assert restarted.pending == [] and node.app_count == 860

    async def test_stale_state_from_expired_runners_is_harmless(self, tmp_path) -> None:
        node = FakeNode()
        state = tmp_path / "state.json"
        _crash(await _register(node, _apps(10), state_path=state))
        node.expire_all()
        restarted = await _register(node, _apps(10), state_path=state)
        assert restarted.pending == [] and node.app_count == 10


class TestSessions:
    async def test_o2r_events_reach_the_app_they_name(self) -> None:
        node = FakeNode()
        seen: list[tuple[str, str, str]] = []

        def callbacks(name: str):
            return {
                "on_session_reserve": lambda e: seen.append((name, "reserved", e.session_id)),
                "on_session_release": lambda e: seen.append((name, "released", e.session_id)),
            }

        apps = [
            LiveRunnerApp(app=f"storyboard/fal-{n}", runner_url="http://fal-app:8990",
                          price_info=LiveRunnerPriceInfo("0.1", "usd", "fixed"), **callbacks(n))
            for n in ("a", "b")
        ]
        group = await _register(node, apps)
        runner = group.runners[0]
        b = group.apps["storyboard/fal-b"]
        await runner._handle_o2r_message({"event": "reserved", "app_id": b.app_id, "session": "s1", "session_token": "tok"})
        assert seen == [("b", "reserved", "s1")]
        assert b.active_session_ids == ("s1",) and group.apps["storyboard/fal-a"].active_session_ids == ()
        # The next heartbeat reports the session under its app only.
        with node.patch():
            await runner._send_heartbeat()
        sent = {a["app"]: a["session_ids"] for a in node.heartbeats[-1][0]["apps"]}
        assert sent == {"storyboard/fal-a": [], "storyboard/fal-b": ["s1"]}

        stop = mock.AsyncMock()
        with mock.patch.object(live_runner_apps, "_post_empty", stop):
            await b.stop_session("s1")
        url = stop.call_args.args[0]
        assert url == f"{ORCH}/runner/{b.app_id}/session/s1/stop"
        assert stop.call_args.kwargs["headers"] == {"Livepeer-Session-Token": "tok"}
        await runner._handle_o2r_message({"event": "released", "app_id": b.app_id, "session": "s1"})
        assert seen[-1] == ("b", "released", "s1")

    async def test_unknown_app_id_is_ignored(self) -> None:
        node = FakeNode()
        group = await _register(node, _apps(2))
        await group.runners[0]._handle_o2r_message({"event": "reserved", "app_id": "nope", "session": "s1"})
        assert all(h.active_session_ids == () for h in group.apps.values())


class TestRobustness:
    async def test_legacy_message_after_a_multi_app_runner_is_a_refusal_not_an_old_node(self) -> None:
        node = FakeNode()
        real = node.post_json

        async def second_runner_refused(url: str, payload: dict[str, Any], **kw: Any) -> dict[str, Any]:
            if "runner_id" not in payload and node.runners:
                raise node._fail(url, 400, "runner_url must be an absolute HTTP or HTTPS URL")
            return await real(url, payload, **kw)

        node.post_json = second_runner_refused  # type: ignore[method-assign]
        group = await _register(node, _apps(600))
        assert len(group.runners) == 1 and len(group.pending) == 88
        assert "runner_url" in group.last_errors[group.pending[0]]

    async def test_one_app_too_many_stays_pending_and_the_rest_register(self) -> None:
        node = FakeNode()
        real = node.post_json

        async def refuse_first(url: str, payload: dict[str, Any], **kw: Any) -> dict[str, Any]:
            if payload["apps"][0]["app"].endswith("0000--1080p-10s"):
                raise node._fail(url, 400, "too many apps in heartbeat")
            return await real(url, payload, **kw)

        node.post_json = refuse_first  # type: ignore[method-assign]
        group = await _register(node, _apps(4))
        assert group.pending == ["storyboard/fal-model-0000--1080p-10s"]
        assert node.app_count == 3

    async def test_cancelled_registration_keeps_every_app_and_adopts_the_accepted_runner(self, tmp_path) -> None:
        import asyncio

        node = FakeNode()
        real = node.post_json

        async def cancel_on_confirm(url: str, payload: dict[str, Any], **kw: Any) -> dict[str, Any]:
            if "runner_id" in payload:
                raise asyncio.CancelledError
            return await real(url, payload, **kw)

        node.post_json = cancel_on_confirm  # type: ignore[method-assign]
        state = tmp_path / "state.json"
        group = live_runner_apps.LiveRunnerAppGroup(
            orchestrator_url=ORCH, secret=SECRET, apps=_apps(860), heartbeat_interval_s=3600, state_path=state,
        )
        with node.patch(), pytest.raises(asyncio.CancelledError):
            await group.retry_pending()
        # The node accepted the first runner before the cancel: the group adopted it, and kept every other app.
        assert len(node.runners) == 1 and [r.runner_id for r in group.runners] == list(node.runners)
        assert len(group.pending) == 348
        assert [r["runner_id"] for r in json.loads(state.read_text())["runners"]] == list(node.runners)
        node.post_json = real  # type: ignore[method-assign]
        with node.patch():
            await group.close()
        assert node.runners == {}

    async def test_close_during_registration_unregisters_the_runner_it_did_not_see(self) -> None:
        node = FakeNode()
        group = live_runner_apps.LiveRunnerAppGroup(orchestrator_url=ORCH, secret=SECRET, apps=_apps(3), heartbeat_interval_s=3600)
        real = node.post_json

        async def close_mid_start(url: str, payload: dict[str, Any], **kw: Any) -> dict[str, Any]:
            data = await real(url, payload, **kw)
            if "runner_id" in payload:
                await group.close()
            return data

        node.post_json = close_mid_start  # type: ignore[method-assign]
        with node.patch():
            await group.retry_pending()
        assert node.runners == {} and len(node.unregistered) == 1

    async def test_reclaim_that_fails_keeps_the_runner_for_the_next_start(self, tmp_path) -> None:
        node = FakeNode()
        state = tmp_path / "state.json"
        old = await _register(node, _apps(3), state_path=state)
        old_id = old.runners[0].runner_id
        _crash(old)

        async def unreachable(url: str, **kw: Any) -> None:
            raise LivepeerHTTPError(502, url, "")

        node.post_empty = unreachable  # type: ignore[method-assign]
        restarted = await _register(node, _apps(3, prefix="storyboard/other-"), state_path=state)
        saved = {r["runner_id"] for r in json.loads(state.read_text())["runners"]}
        assert saved == {old_id, restarted.runners[0].runner_id}

    async def test_second_live_process_on_the_same_state_file_leaves_the_first_alone(self, tmp_path) -> None:
        node = FakeNode()
        state = tmp_path / "state.json"
        first = await _register(node, _apps(3), state_path=state)
        second = await _register(node, _apps(3, prefix="storyboard/other-"), state_path=state)
        assert node.unregistered == []
        assert first.runners[0].runner_id in node.runners and second.runners[0].runner_id in node.runners
        saved = {r["runner_id"] for r in json.loads(state.read_text())["runners"]}
        assert saved == {first.runners[0].runner_id}
        with node.patch():
            await second.close()
            await first.close()
        assert json.loads(state.read_text())["runners"] == []

    async def test_state_of_another_version_is_ignored(self, tmp_path) -> None:
        node = FakeNode()
        state = tmp_path / "state.json"
        state.write_text(json.dumps({"version": 99, "runners": [{"runner_id": "x", "credential": "y"}]}))
        group = await _register(node, _apps(2), state_path=state)
        assert node.unregistered == [] and not group.pending

    async def test_registered_again_after_expiry_confirms_at_once(self) -> None:
        import asyncio

        node = FakeNode()
        group = await _register(node, _apps(3))
        runner = group.runners[0]
        node.expire_all()
        runner.heartbeat_interval_s = 3600
        with node.patch():
            with mock.patch.object(asyncio, "sleep", mock.AsyncMock(side_effect=[None, asyncio.CancelledError()])):
                with pytest.raises(asyncio.CancelledError):
                    await runner._heartbeat_loop()
        # One loop round: the refused heartbeat, the new registration, then its confirming heartbeat.
        assert [auth == SECRET for _, auth, _ in node.heartbeats[-3:]] == [False, True, False]
        assert node.runners[runner.runner_id]["seq"] is not None
