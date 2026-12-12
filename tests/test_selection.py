from __future__ import annotations

import asyncio
import base64
import json
from unittest import mock

import pytest

from livepeer_gateway import selection
from livepeer_gateway.errors import LivepeerGatewayError, NoRunnerAvailableError
from livepeer_gateway.live_runner import LiveRunnerCallResult, LiveRunnerInstance


def _encode_token(payload: dict[str, object]) -> str:
    return base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")


class TestRunnerSelection:
    async def test_runner_selector_flattens_discovery_entries_in_order(self) -> None:
        calls: list[LiveRunnerInstance] = []

        async def _call_runner(
            *,
            runner: LiveRunnerInstance,
            payload: dict[str, object],
            method: str,
            timeout: float,
        ) -> LiveRunnerCallResult:
            del payload, method, timeout
            calls.append(runner)
            if len(calls) < 3:
                raise LivepeerGatewayError("not this one")
            return LiveRunnerCallResult(
                {"ok": True}, runner_url=runner.url, runner=runner
            )

        with (
            mock.patch.object(
                selection, "discover_runners", return_value=_discovery_entries()
            ),
            mock.patch.object(selection, "call_runner", side_effect=_call_runner),
        ):
            cursor = await selection.runner_selector(
                discovery_url="https://example.com/discovery"
            )
            result = await cursor.next()

        candidate = result.runner
        assert candidate is not None
        assert [candidate.url for candidate in calls] == [
            "https://orch-a/apps/a/session",
            "https://orch-a/apps/b/app",
            "https://orch-b/apps/c/session",
        ]
        assert candidate.url == "https://orch-b/apps/c/session"
        assert candidate.app == "app-c"
        assert candidate.runner_id == "runner-c"
        assert candidate.mode == "persistent"
        assert candidate.orchestrator_url == "https://orch-b"
        assert candidate.raw["metadata"] == "runner-c-metadata"
        assert candidate.price_info is not None
        assert candidate.price_info.price == 25
        assert candidate.price_info.currency == "wei"
        assert candidate.price_info.unit == "fixed"
        assert isinstance(cursor.candidates, tuple)
        assert [candidate.url for candidate in cursor.candidates] == [
            "https://orch-a/apps/a/session",
            "https://orch-a/apps/b/app",
            "https://orch-b/apps/c/session",
        ]
        assert [rejection.url for rejection in cursor.rejections] == [
            "https://orch-a/apps/a/session",
            "https://orch-a/apps/b/app",
        ]

    @pytest.mark.parametrize(
        ("payload", "method", "timeout"),
        [({}, "POST", 9.0), ({"prompt": "hi"}, "PUT", 5.0)],
        ids=["defaults", "explicit"],
    )
    async def test_runner_selector_forwards_default_and_explicit_call_arguments(
        self, payload: dict[str, object], method: str, timeout: float
    ) -> None:
        calls: list[tuple[str, dict[str, object], str, float]] = []

        async def _call_runner(
            *,
            runner: LiveRunnerInstance,
            payload: dict[str, object],
            method: str,
            timeout: float,
        ) -> LiveRunnerCallResult:
            calls.append((runner.url, payload, method, timeout))
            return LiveRunnerCallResult(
                {
                    "session_id": "session-1",
                    "app_url": "https://orch-a/apps/a/app",
                    "control_url": "https://orch-a/apps/a/session/session-1",
                },
                runner_url=runner.url,
                runner=runner,
                session_id="session-1",
            )

        with (
            mock.patch.object(
                selection,
                "discover_runners",
                return_value=[
                    _entry(
                        [
                            {
                                "url": "https://orch-a/apps/a/session",
                                "app": "app-a",
                            }
                        ]
                    )
                ],
            ),
            mock.patch.object(
                selection,
                "call_runner",
                side_effect=_call_runner,
            ),
        ):
            cursor = await selection.runner_selector(
                discovery_url="https://example.com/discovery",
                body=payload,
                method=method,
                timeout=timeout,
            )
            result = await cursor.next()

        candidate = result.runner
        assert candidate is not None
        assert result.session_id == "session-1"
        assert result.data["app_url"] == "https://orch-a/apps/a/app"
        assert result.runner is candidate
        assert calls == [("https://orch-a/apps/a/session", payload, method, timeout)]

    async def test_runner_selector_records_failed_calls_and_tries_next(self) -> None:
        async def _call_runner(
            *,
            runner: LiveRunnerInstance,
            payload: dict[str, object],
            method: str,
            timeout: float,
        ) -> LiveRunnerCallResult:
            del payload, method, timeout
            if runner.url.endswith("/a/session"):
                raise LivepeerGatewayError("capacity exhausted")
            return LiveRunnerCallResult(
                {"session_id": "session-2", "app_url": "https://orch-a/apps/b/app"},
                runner_url=runner.url,
                runner=runner,
                session_id="session-2",
            )

        with (
            mock.patch.object(
                selection,
                "discover_runners",
                return_value=[
                    _entry(
                        [
                            {"url": "https://orch-a/apps/a/session", "app": "app-a"},
                            {"url": "https://orch-a/apps/b/session", "app": "app-b"},
                        ]
                    )
                ],
            ),
            mock.patch.object(selection, "call_runner", side_effect=_call_runner),
        ):
            cursor = await selection.runner_selector(
                discovery_url="https://example.com/discovery"
            )
            result = await cursor.next()

        candidate = result.runner
        assert candidate is not None
        assert candidate.url == "https://orch-a/apps/b/session"
        assert result.session_id == "session-2"
        assert result.runner is candidate
        assert len(cursor.rejections) == 1
        assert cursor.rejections[0].url == "https://orch-a/apps/a/session"
        assert cursor.rejections[0].reason == "capacity exhausted"

    async def test_runner_selector_empty_discovery_raises_no_runner_available(
        self,
    ) -> None:
        with mock.patch.object(selection, "discover_runners", return_value=[]):
            with pytest.raises(NoRunnerAvailableError) as raised:
                await selection.runner_selector(
                    discovery_url="https://example.com/discovery"
                )

        assert raised.value.rejections == []

    async def test_runner_selector_accepts_orchestrator_string_and_preserves_path(
        self,
    ) -> None:
        async def _call_runner(
            *,
            runner: LiveRunnerInstance,
            payload: dict[str, object],
            method: str,
            timeout: float,
        ) -> LiveRunnerCallResult:
            del payload, method, timeout
            return LiveRunnerCallResult(
                {"ok": True}, runner_url=runner.url, runner=runner
            )

        with (
            mock.patch.object(
                selection,
                "discover_orchestrator_runners",
                return_value=[
                    _entry(
                        [
                            {
                                "url": "https://orch-b.example.com/apps/a/session",
                                "app": "app-a",
                            }
                        ]
                    )
                ],
            ) as discover_orchestrator_runners_mock,
            mock.patch.object(selection, "call_runner", side_effect=_call_runner),
        ):
            cursor = await selection.runner_selector(
                orchestrators="https://orch-a.example.com/base/, https://orch-b.example.com",
                app="app-a",
            )
            result = await cursor.next()

        discover_orchestrator_runners_mock.assert_awaited_once()
        assert (
            discover_orchestrator_runners_mock.call_args.args[0]
            == "https://orch-a.example.com/base/, https://orch-b.example.com"
        )
        assert result.runner_url == "https://orch-b.example.com/apps/a/session"

    @pytest.mark.parametrize(
        ("token_fields", "expected_orchestrators"),
        [
            pytest.param(None, ["https://orch.example.com/base"], id="no-token"),
            pytest.param(
                {"orchestrators": None, "discovery": "https://token.example.com/discovery"},
                ["https://orch.example.com/base"],
                id="explicit-orchestrators",
            ),
            pytest.param(
                {
                    "orchestrators": ["https://token-orch.example.com"],
                    "discovery": "https://token.example.com/discovery",
                },
                ["https://token-orch.example.com"],
                id="token-orchestrators",
            ),
        ],
    )
    async def test_runner_selector_orchestrators_take_precedence_over_discovery_url(
        self, token_fields: dict[str, object] | None, expected_orchestrators: list[str]
    ) -> None:
        token = _encode_token(token_fields) if token_fields is not None else None
        with (
            mock.patch.object(
                selection, "discover_orchestrator_runners", return_value=_discovery_entries()
            ) as discover_orchestrators_mock,
            mock.patch.object(selection, "discover_runners") as discover_runners_mock,
        ):
            await selection.runner_selector(
                token=token,
                orchestrators=["https://orch.example.com/base"],
                discovery_url="https://explicit.example.com/discovery",
            )

        discover_orchestrators_mock.assert_awaited_once_with(
            expected_orchestrators,
            app=None,
            gpu=None,
        )
        discover_runners_mock.assert_not_awaited()

    async def test_runner_selector_accepts_orchestrator_list_and_skips_empty_discoveries(
        self,
    ) -> None:
        async def _call_runner(
            *,
            runner: LiveRunnerInstance,
            payload: dict[str, object],
            method: str,
            timeout: float,
        ) -> LiveRunnerCallResult:
            del payload, method, timeout
            return LiveRunnerCallResult(
                {"ok": True}, runner_url=runner.url, runner=runner
            )

        with (
            mock.patch.object(
                selection,
                "discover_orchestrator_runners",
                return_value=[
                    _entry(
                        [
                            {
                                "url": "https://orch-b.example.com/apps/a/session",
                                "app": "app-a",
                            }
                        ]
                    )
                ],
            ) as discover_orchestrator_runners_mock,
            mock.patch.object(selection, "call_runner", side_effect=_call_runner),
        ):
            cursor = await selection.runner_selector(
                orchestrators=[
                    "https://orch-a.example.com",
                    "https://orch-b.example.com",
                ],
                app="app-a",
            )
            result = await cursor.next()

        discover_orchestrator_runners_mock.assert_awaited_once()
        assert discover_orchestrator_runners_mock.call_args.args[0] == [
            "https://orch-a.example.com",
            "https://orch-b.example.com",
        ]
        assert result.runner_url == "https://orch-b.example.com/apps/a/session"

    async def test_runner_selector_rejects_invalid_orchestrator_url(self) -> None:
        with pytest.raises(LivepeerGatewayError):
            await selection.runner_selector(orchestrators="ftp://orch.example.com")

    @pytest.mark.parametrize(
        ("discovery_url", "token"),
        [
            pytest.param("https://example.com/discovery", None, id="explicit-discovery"),
            pytest.param(
                None,
                _encode_token({"discovery": "https://example.com/discovery", "signer": None}),
                id="token-discovery",
            ),
        ],
    )
    async def test_reserve_session_returns_session_from_call_result(
        self, discovery_url: str | None, token: str | None
    ) -> None:
        signer_url = "https://signer.example.com"
        signer_headers = {"Authorization": "Bearer explicit-signer"}

        async def _call_runner(
            *, runner: LiveRunnerInstance, **_: object
        ) -> LiveRunnerCallResult:
            return LiveRunnerCallResult(
                {
                    "session_id": "session-1",
                    "app_url": "https://orch-a/apps/a/app",
                    "control_url": "https://orch-a/apps/a/session/session-1",
                },
                runner_url=runner.url,
                runner=runner,
                session_id="session-1",
            )

        with (
            mock.patch.object(
                selection,
                "discover_runners",
                return_value=[
                    _entry([{"url": "https://orch-a/apps/a/session", "app": "app-a"}])
                ],
            ) as discover_runners_mock,
            mock.patch.object(selection, "call_runner", side_effect=_call_runner),
        ):
            session = await selection.reserve_session(
                token=token,
                discovery_url=discovery_url,
                signer_url=signer_url,
                signer_headers=signer_headers,
                app="app-a",
            )

        discover_runners_mock.assert_awaited_once_with(
            signer_url=signer_url,
            signer_headers=signer_headers,
            discovery_url="https://example.com/discovery",
            discovery_headers=None,
            app="app-a",
            gpu=None,
        )
        assert session.session_id == "session-1"
        assert session.app_url == "https://orch-a/apps/a/app"
        assert session.runner_url == "https://orch-a/apps/a/session"
        assert session.runner is not None
        assert session.runner.app == "app-a"

    async def test_reserve_session_rejects_non_session_json(self) -> None:
        async def _call_runner(
            *,
            runner: LiveRunnerInstance,
            payload: dict[str, object],
            method: str,
            timeout: float,
        ) -> LiveRunnerCallResult:
            del runner, payload, method, timeout
            return LiveRunnerCallResult(
                {"ok": True}, runner_url="https://orch-a/apps/a/app"
            )

        with (
            mock.patch.object(
                selection,
                "discover_runners",
                return_value=[
                    _entry([{"url": "https://orch-a/apps/a/app", "app": "app-a"}])
                ],
            ),
            mock.patch.object(selection, "call_runner", side_effect=_call_runner),
        ):
            with pytest.raises(LivepeerGatewayError):
                await selection.reserve_session(
                    discovery_url="https://example.com/discovery", app="app-a"
                )

    @pytest.mark.parametrize(
        "signer_headers",
        [{"Authorization": "Bearer token-signer"}, {}],
        ids=["token-headers", "empty-token-headers"],
    )
    async def test_runner_selector_uses_token_for_single_shot_call(
        self, signer_headers: dict[str, str]
    ) -> None:
        signer_url = "https://token-signer.example.com"
        discovery_url = "https://token.example.com/discovery"
        discovery_headers = {"Authorization": "Bearer token-discovery"}
        token = _encode_token({
            "signer": signer_url,
            "signer_headers": signer_headers,
            "discovery": discovery_url,
            "discovery_headers": discovery_headers,
        })
        runner_info: dict[str, object] = {
            "url": "https://orch-a/apps/story-runner/app",
            "app": "livepeer/read-story",
            "mode": "single-shot",
        }

        async def _call_runner(
            *, runner: LiveRunnerInstance, **_: object
        ) -> LiveRunnerCallResult:
            return LiveRunnerCallResult(
                {"text": "story"}, runner_url=runner.url, runner=runner
            )

        with (
            mock.patch.object(
                selection, "discover_runners", return_value=[_entry([runner_info])]
            ) as discover_runners_mock,
            mock.patch.object(selection, "call_runner", side_effect=_call_runner) as call_mock,
        ):
            cursor = await selection.runner_selector(
                token=token,
                signer_url="https://explicit-signer.example.com",
                signer_headers={"X-Explicit": "signer"},
                discovery_url="https://explicit.example.com/discovery",
                discovery_headers={"X-Explicit": "discovery"},
                app="livepeer/read-story",
            )
            result = await cursor.next()

        discover_runners_mock.assert_awaited_once_with(
            signer_url=signer_url,
            signer_headers=signer_headers,
            discovery_url=discovery_url,
            discovery_headers=discovery_headers,
            app="livepeer/read-story",
            gpu=None,
        )
        assert call_mock.call_args.kwargs["signer_url"] == signer_url
        assert call_mock.call_args.kwargs["signer_headers"] == signer_headers
        candidate = result.runner
        assert candidate is not None
        assert candidate.mode == "single-shot"
        assert result.data == {"text": "story"}

    @pytest.mark.parametrize("entry_point", ["runner_selector", "reserve_session"])
    @pytest.mark.parametrize("token", ["not-base64", ""], ids=["invalid-token", "empty-token"])
    async def test_malformed_token_fails_before_discovery(
        self, entry_point: str, token: str
    ) -> None:
        with (
            mock.patch.object(selection, "discover_runners") as discover_runners_mock,
            mock.patch.object(selection, "discover_orchestrator_runners") as discover_orch_mock,
            pytest.raises(LivepeerGatewayError, match="Invalid token:"),
        ):
            await getattr(selection, entry_point)(
                token=token,
                orchestrators=["https://orch.example.com"],
                discovery_url="https://example.com/discovery",
            )

        discover_runners_mock.assert_not_awaited()
        discover_orch_mock.assert_not_awaited()

    async def test_runner_selector_call_failures_raise_aggregate_error(self) -> None:
        async def _call_runner(
            *,
            runner: LiveRunnerInstance,
            payload: dict[str, object],
            method: str,
            timeout: float,
        ) -> LiveRunnerCallResult:
            del payload, method, timeout
            raise LivepeerGatewayError(f"{runner.app} failed")

        with (
            mock.patch.object(
                selection, "discover_runners", return_value=_discovery_entries()
            ),
            mock.patch.object(selection, "call_runner", side_effect=_call_runner),
        ):
            cursor = await selection.runner_selector(
                discovery_url="https://example.com/discovery"
            )
            with pytest.raises(NoRunnerAvailableError) as raised:
                await cursor.next()

        assert len(raised.value.rejections) == 3
        assert raised.value.rejections[0].url == "https://orch-a/apps/a/session"
        assert raised.value.rejections[2].reason == "app-c failed"
        assert "https://orch-a/apps/a/session: app-a failed" in str(raised.value)
        assert "https://orch-b/apps/c/session: app-c failed" in str(raised.value)


def _entry(
    runners: list[dict[str, object]], address: str = "https://orch-a"
) -> dict[str, object]:
    return {"address": address, "runners": runners}


def _discovery_entries() -> list[dict[str, object]]:
    return [
        _entry(
            [
                {
                    "url": "https://orch-a/apps/a/session",
                    "app": "app-a",
                    "runner_id": "runner-a",
                },
                {
                    "url": "https://orch-a/apps/b/app",
                    "app": "app-b",
                    "mode": "single-shot",
                },
            ]
        ),
        _entry(
            [
                {
                    "url": "https://orch-b/apps/c/session",
                    "app": "app-c",
                    "runner_id": "runner-c",
                    "mode": "persistent",
                    "metadata": "runner-c-metadata",
                    "price_info": {
                        "price": 25,
                        "currency": "wei",
                        "unit": "fixed",
                    },
                }
            ],
            address="https://orch-b",
        ),
    ]


@pytest.mark.parametrize("body", [123, mock.Mock(read=mock.AsyncMock())])
async def test_invalid_body_fails_before_attempting_candidates(body):
    runner = LiveRunnerInstance("http://unused", "test", "runner", "single-shot", "http://unused", {})
    cursor = selection.RunnerSelectionCursor([runner, runner], body=body)
    with mock.patch.object(selection, "call_runner") as call:
        with pytest.raises(TypeError):
            await cursor.next()
    call.assert_not_called()
    assert cursor.rejections == []


async def test_cursor_cleanup_failure_preserves_original_error():
    cursor = selection.RunnerSelectionCursor([])
    with mock.patch.object(cursor, "aclose", side_effect=RuntimeError("cleanup failed")):
        with pytest.raises(NoRunnerAvailableError):
            await cursor.next()


async def test_overlapping_next_does_not_interrupt_or_advance_cursor():
    runner = LiveRunnerInstance("http://unused", "test", "runner", "single-shot", "http://unused", {})
    result = LiveRunnerCallResult({"ok": True}, runner_url=runner.url, runner=runner)
    started, finish = asyncio.Event(), asyncio.Event()

    async def call(**kwargs):
        started.set()
        await finish.wait()
        return result

    async with selection.RunnerSelectionCursor([runner, runner]) as cursor:
        with mock.patch.object(selection, "call_runner", side_effect=call) as request:
            active = asyncio.create_task(cursor.next())
            try:
                await asyncio.wait_for(started.wait(), 1)
                with pytest.raises(LivepeerGatewayError, match="already running"):
                    await asyncio.wait_for(cursor.next(), 1)
                assert not active.done()
            finally:
                finish.set()
                assert await active is result
            assert await cursor.next() is result
    assert request.await_count == 2


async def test_cursor_cancellation_closes_upload_cache():
    async def source():
        yield b"data"

    started = asyncio.Event()
    cursor = selection.RunnerSelectionCursor([LiveRunnerInstance("http://unused", "test", "runner", "single-shot", "http://unused", {})], body=source())

    async def call(**kwargs):
        assert await anext(kwargs["payload"].chunks()) == b"data"
        started.set()
        await asyncio.Future()

    with mock.patch.object(selection, "call_runner", side_effect=call):
        attempt = asyncio.create_task(cursor.next())
        await asyncio.wait_for(started.wait(), 1)
        cache = cursor._payload_state.cache
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt
    assert cache.closed and cursor._payload_state.closed
