from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from livepeer_gateway import LiveRunnerAppOptions, live_runner
from livepeer_gateway.errors import (
    LivepeerGatewayError,
    LivepeerHTTPError,
    SignerRefreshRequired,
)
from livepeer_gateway.live_runner import (
    call_runner,
    LiveRunnerGPU,
    LiveRunnerInstance,
    LiveRunnerPriceInfo,
    LiveRunnerRegistration,
    LiveRunnerSessionEvent,
    register_runner,
    stop_runner_session,
    create_proxy,
)
from livepeer_gateway.remote_signer import LivePaymentChallenge, LivePaymentSession, SignerMaterial


class TestLiveRunnerHelpers:
    def test_join_endpoint_preserves_base_path(self) -> None:
        assert (
            live_runner._join_endpoint(
                "http://orch.example.com/base/path", "/runners/heartbeat"
            )
            == "http://orch.example.com/base/path/runners/heartbeat"
        )
        assert (
            live_runner._join_endpoint(
                "orch.example.com:8935/base", "/runners/heartbeat"
            )
            == "https://orch.example.com:8935/base/runners/heartbeat"
        )

    def test_payment_challenge_uses_server_supplied_url(self) -> None:
        body = json.dumps(
            {
                "payment_params": "opaque-payment-params",
                "manifest_id": "manifest-1",
                "payment_url": _payment_url("manifest-1"),
            }
        )

        challenge = live_runner._parse_runner_payment_challenge(
            LivepeerHTTPError(402, "https://runner.example.com", body)
        )

        assert challenge == _payment_challenge("manifest-1")

    @pytest.mark.parametrize("payment_url", [None, ""])
    def test_payment_challenge_requires_payment_url(
        self, payment_url: str | None
    ) -> None:
        body = json.dumps(
            {
                "payment_params": "opaque-payment-params",
                "manifest_id": "manifest-1",
                "payment_url": payment_url,
            }
        )

        with pytest.raises(LivepeerGatewayError, match="missing payment_url"):
            live_runner._parse_runner_payment_challenge(
                LivepeerHTTPError(402, "https://runner.example.com", body)
            )

    def test_parse_go_duration(self) -> None:
        assert live_runner._parse_go_duration_s("500ms", default=5.0) == 0.5
        assert live_runner._parse_go_duration_s("5s", default=1.0) == 5.0
        assert live_runner._parse_go_duration_s("1m", default=1.0) == 60.0
        assert live_runner._parse_go_duration_s("nope", default=7.0) == 7.0
        assert live_runner._parse_go_duration_s("", default=None) is None

    @pytest.mark.parametrize(
        ("unit", "expected"),
        [
            ("hour", "live"),
            ("seconds", "live"),
            ("fixed", "fixed"),
        ],
    )
    def test_runner_payment_type_uses_explicit_and_discovered_units(
        self, unit: str, expected: str
    ) -> None:
        assert live_runner._runner_payment_type(None, f" {unit.upper()} ") == expected

        runner = LiveRunnerInstance(
            url="https://service.example.com/apps/runner/session",
            app="livepeer/app",
            runner_id="runner",
            mode="single-shot",
            orchestrator_url="https://service.example.com",
            raw={},
            price_info=LiveRunnerPriceInfo(10, "usd", f" {unit.upper()} "),
        )
        assert live_runner._runner_payment_type(runner) == expected
        assert live_runner._runner_payment_type(runner, unit) == expected
        with pytest.raises(
            LivepeerGatewayError,
            match="payment_unit conflicts with runner price metadata",
        ):
            live_runner._runner_payment_type(
                runner, "hour" if unit == "fixed" else "fixed"
            )

    def test_runner_payment_type_defaults_to_live(self) -> None:
        assert live_runner._runner_payment_type(None) == "live"
        with pytest.raises(LivepeerGatewayError):
            live_runner._runner_payment_type(None, "bogus")

    @pytest.mark.parametrize(
        ("price", "unit", "expected_price"),
        [
            (100, "seconds", 101.2),
            ("2.5", "seconds", 2.53),
            (250, "fixed", 253.0),
        ],
    )
    def test_pad_runner_price_copies_discovery_metadata(
        self,
        price: int | str,
        unit: str,
        expected_price: int | float,
    ) -> None:
        price_info = LiveRunnerPriceInfo(price, " WEI ", f" {unit.upper()} ")

        max_price = live_runner._pad_runner_price(price_info)

        assert max_price is not price_info
        assert max_price.price == expected_price
        assert max_price.currency == price_info.currency
        assert max_price.unit == price_info.unit
        assert max_price.to_json() == {
            "price": expected_price,
            "currency": "wei",
            "unit": unit,
        }

class TestLiveRunnerSession:
    async def test_call_runner_returns_json_and_metadata(self) -> None:
        calls: list[
            tuple[
                str, str | None, dict[str, object] | None, dict[str, str] | None, float
            ]
        ] = []

        def _request_body(
            url: str,
            *,
            method: str | None = None,
            payload: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            timeout: float,
        ) -> tuple[bytes, str]:
            calls.append((url, method, payload, headers, timeout))
            return _json_data({"session_id": "session-1", "ok": "true"})

        with mock.patch.object(live_runner, "_request_body", side_effect=_request_body):
            result = await call_runner(
                "https://service.example.com/apps/runner-1/app",
                payload={"hello": "world"},
                method="PUT",
                timeout=9.0,
            )

        assert calls == [
            (
                "https://service.example.com/apps/runner-1/app",
                "PUT",
                {"hello": "world"},
                {"Accept": "*/*"},
                9.0,
            )
        ]
        assert result.data == {"session_id": "session-1", "ok": "true"}
        assert result.runner_url == "https://service.example.com/apps/runner-1/app"
        assert result.session_id == "session-1"

    async def test_stop_runner_session_uses_discovered_runner_url(self) -> None:
        stopped: list[tuple[str, dict[str, str], float]] = []

        def _post_empty(url: str, headers: dict[str, str], timeout: float) -> None:
            stopped.append((url, headers, timeout))

        session = live_runner.LiveRunnerSession(
            session_id="session-1",
            app_url="https://service.example.com/app",
            runner_url="https://service.example.com/apps/runner-1/session",
            control_url="https://service.example.com/apps/runner-1/session/session-1",
        )

        with mock.patch.object(live_runner, "_post_empty", side_effect=_post_empty):
            await stop_runner_session(session)

        assert stopped == [
            (
                "https://service.example.com/apps/runner-1/session/session-1/stop",
                {},
                5.0,
            )
        ]

    async def test_stop_runner_session_accepts_request_control_header(self) -> None:
        stopped: list[tuple[str, dict[str, str], float]] = []

        def _post_empty(url: str, headers: dict[str, str], timeout: float) -> None:
            stopped.append((url, headers, timeout))

        request = SimpleNamespace(
            headers={
                "Livepeer-Session-Control": "https://service.example.com/api/runner/runner-1/session/session-1",
                "Livepeer-Session-Token": "session-token",
            }
        )

        with mock.patch.object(live_runner, "_post_empty", side_effect=_post_empty):
            await stop_runner_session(request, timeout=12.0)

        assert stopped == [
            (
                "https://service.example.com/api/runner/runner-1/session/session-1/stop",
                {"Livepeer-Session-Token": "session-token"},
                12.0,
            )
        ]

    async def test_stop_runner_session_request_requires_control_header(self) -> None:
        request = SimpleNamespace(
            headers={
                "Livepeer-Session-Id": "session-1",
                "Livepeer-Session-Token": "session-token",
            }
        )

        with pytest.raises(LivepeerGatewayError):
            await stop_runner_session(request)

    async def test_call_runner_can_attach_runner_instance(self) -> None:
        runner = LiveRunnerInstance(
            url="https://service.example.com/apps/runner-1/session",
            app="livepeer-sample/echo",
            runner_id="runner-1",
            mode="persistent",
            orchestrator_url="https://service.example.com",
            raw={"app": "livepeer-sample/echo"},
        )

        def _request_body(
            url: str,
            *,
            method: str | None = None,
            payload: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            timeout: float,
        ) -> tuple[bytes, str]:
            del method, payload, timeout
            assert headers == {"Accept": "*/*"}
            return _json_data(
                {
                    "session_id": "session-1",
                    "app_url": "https://service.example.com/app",
                }
            )

        with mock.patch.object(live_runner, "_request_body", side_effect=_request_body):
            result = await call_runner(runner=runner)

        assert result.runner is runner

    @pytest.mark.parametrize(("advertised_price", "max_price"), [(100, 101.2), (0, 0)])
    async def test_onchain_call_retries_with_payer_and_payment_headers(
        self, advertised_price: int, max_price: float
    ) -> None:
        calls: list[
            tuple[
                str, str | None, dict[str, object] | None, dict[str, str] | None, float
            ]
        ] = []
        sessions: list[dict[str, object]] = []
        payment_sessions: list[object] = []
        runner_url = "https://service.example.com/apps/runner-1/session"
        runner = LiveRunnerInstance(
            url=runner_url,
            app="livepeer/app",
            runner_id="runner-1",
            mode="persistent",
            orchestrator_url="https://service.example.com",
            raw={},
            price_info=LiveRunnerPriceInfo(advertised_price, "wei", "seconds"),
        )

        class _PaymentSession:
            def __init__(self, signer_url: str, **kwargs: object) -> None:
                payment_sessions.append(self)
                sessions.append({"signer_url": signer_url, **kwargs})

            async def get_payment(self) -> object:
                return SimpleNamespace(payment="payment-b64", seg_creds="seg-b64")

        def _request_body(
            url: str,
            *,
            method: str | None = None,
            payload: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            timeout: float,
        ) -> tuple[bytes, str]:
            calls.append((url, method, payload, headers, timeout))
            if len([call for call in calls if call[0] == runner_url]) == 1:
                body = _payment_challenge_body("manifest-1")
                raise LivepeerHTTPError(402, url, body, "payment required")
            return _json_data(
                {
                    "session_id": "session-1",
                    "app_url": "https://service.example.com/app",
                }
            )

        with (
            mock.patch.object(live_runner, "_request_body", side_effect=_request_body),
            mock.patch.object(live_runner, "LivePaymentSession", _PaymentSession),
            mock.patch.object(
                live_runner,
                "get_signer_info",
                new_callable=mock.AsyncMock,
                return_value=SignerMaterial(
                    address="opaque-payer", sig="opaque-signature", metadata="tev=123&bev=456"
                ),
            ) as sig_mock,
        ):
            result = await call_runner(
                runner=runner,
                payload={"prompt": "hi"},
                method="PATCH",
                signer_url="https://signer.example.com",
                signer_headers={"Authorization": "token"},
            )

        assert result.data == {
            "session_id": "session-1",
            "app_url": "https://service.example.com/app",
        }
        assert result.session_id == "manifest-1"
        assert len(calls) == 2
        assert calls[0][1] == "PATCH"
        assert calls[1][1] == "PATCH"
        assert calls[0][2] == {"prompt": "hi"}
        assert calls[1][2] == {"prompt": "hi"}
        assert calls[0][3] == {
            "Accept": "*/*",
            "Livepeer-Payer-Address": "opaque-payer",
            "Livepeer-Payer-Metadata": "tev=123&bev=456",
        }
        assert sessions == [
            {
                "signer_url": "https://signer.example.com",
                "signer_headers": {"Authorization": "token"},
                "type": "live",
                "app": "livepeer/app",
                "challenge": _payment_challenge("manifest-1"),
                "max_price": {
                    "price": max_price,
                    "currency": "wei",
                    "unit": "seconds",
                },
            }
        ]
        assert result.payment_session is payment_sessions[0]
        assert calls[1][3] == {
            "Accept": "*/*",
            "Livepeer-Payer-Address": "opaque-payer",
            "Livepeer-Payer-Metadata": "tev=123&bev=456",
            "Livepeer-Payment": "payment-b64",
            "Livepeer-Segment": "seg-b64",
        }
        assert sig_mock.call_count == 1

    async def test_paid_fixed_runner_retries_with_fresh_payment_and_no_renewal_session(
        self,
    ) -> None:
        sessions: list[dict[str, object]] = []
        runner_url = "https://service.example.com/apps/fixed/session"
        runner = LiveRunnerInstance(
            url=runner_url,
            app="livepeer/fixed-app",
            runner_id="fixed-runner",
            mode="persistent",
            orchestrator_url="https://service.example.com",
            raw={},
            price_info=LiveRunnerPriceInfo(10, "wei", "fixed"),
        )
        runner_calls = 0

        class _PaymentSession:
            def __init__(self, signer_url: str, **kwargs: object) -> None:
                sessions.append({"signer_url": signer_url, **kwargs})

            async def get_payment(self) -> object:
                payment_number = len(sessions)
                return SimpleNamespace(
                    payment=f"fixed-payment-{payment_number}",
                    seg_creds=f"fixed-segment-{payment_number}",
                )

        def _request_body(
            url: str,
            *,
            method: str | None = None,
            payload: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            timeout: float,
        ) -> tuple[bytes, str]:
            nonlocal runner_calls
            del method, payload, timeout
            runner_calls += 1
            if runner_calls < 3:
                raise LivepeerHTTPError(
                    402,
                    url,
                    _payment_challenge_body("fixed-manifest"),
                    "payment required",
                )
            assert headers["Livepeer-Payment"] == "fixed-payment-2"
            return _json_data(
                {
                    "session_id": "fixed-manifest",
                    "app_url": "https://service.example.com/app",
                }
            )

        with (
            mock.patch.object(live_runner, "_request_body", side_effect=_request_body),
            mock.patch.object(live_runner, "LivePaymentSession", _PaymentSession),
            mock.patch.object(
                live_runner,
                "get_signer_info",
                new_callable=mock.AsyncMock,
                return_value=SignerMaterial(
                    address="opaque-payer", sig="opaque-signature"
                ),
            ),
        ):
            result = await call_runner(
                runner=runner, signer_url="https://signer.example.com"
            )

        assert runner_calls == 3
        assert len(sessions) == 2
        assert sessions[0]["type"] == "fixed"
        assert sessions[1]["type"] == "fixed"
        assert sessions[0]["max_price"] == {
            "price": 10.12,
            "currency": "wei",
            "unit": "fixed",
        }
        assert sessions[1]["max_price"] == sessions[0]["max_price"]
        assert sessions[0]["challenge"] == _payment_challenge("fixed-manifest")
        assert sessions[1]["challenge"] == _payment_challenge("fixed-manifest")
        assert result.payment_session is None

    async def test_onchain_call_restarts_challenge_when_signer_requests_refresh(
        self,
    ) -> None:
        calls: list[
            tuple[str, str | None, dict[str, object] | None, dict[str, str] | None]
        ] = []
        sessions: list[dict[str, object]] = []
        payment_sessions: list[object] = []
        payment_attempts = 0
        unpaid_count = 0
        runner_url = "https://service.example.com/apps/runner-1/session"

        class _PaymentSession:
            def __init__(self, signer_url: str, **kwargs: object) -> None:
                payment_sessions.append(self)
                sessions.append({"signer_url": signer_url, **kwargs})

            async def get_payment(self) -> object:
                nonlocal payment_attempts
                payment_attempts += 1
                if payment_attempts == 1:
                    raise SignerRefreshRequired("refresh")
                return SimpleNamespace(payment="payment-2", seg_creds="seg-2")

        def _request_body(
            url: str,
            *,
            method: str | None = None,
            payload: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            timeout: float,
        ) -> tuple[bytes, str]:
            nonlocal unpaid_count
            del timeout
            calls.append((url, method, payload, headers))
            if headers and "Livepeer-Payment" in headers:
                return _json_data(
                    {
                        "session_id": "session-2",
                        "app_url": "https://service.example.com/app",
                    }
                )
            unpaid_count += 1
            raise LivepeerHTTPError(
                402,
                url,
                _payment_challenge_body(f"manifest-{unpaid_count}"),
                "payment required",
            )

        with (
            mock.patch.object(live_runner, "_request_body", side_effect=_request_body),
            mock.patch.object(live_runner, "LivePaymentSession", _PaymentSession),
            mock.patch.object(
                live_runner,
                "get_signer_info",
                new_callable=mock.AsyncMock,
                return_value=SignerMaterial(
                    address="opaque-payer", sig="opaque-signature", metadata="tev=123&bev=456"
                ),
            ) as sig_mock,
        ):
            result = await call_runner(
                runner_url,
                signer_url="https://signer.example.com",
            )

        assert result.data["session_id"] == "session-2"
        assert result.session_id == "manifest-2"
        assert result.payment_session is payment_sessions[1]
        challenge_headers = {
            "Accept": "*/*",
            "Livepeer-Payer-Address": "opaque-payer",
            "Livepeer-Payer-Metadata": "tev=123&bev=456",
        }
        assert [headers for url, _, _, headers in calls if url == runner_url] == [
            challenge_headers,
            challenge_headers,
            {
                **challenge_headers,
                "Livepeer-Payment": "payment-2",
                "Livepeer-Segment": "seg-2",
            },
        ]
        assert payment_attempts == 2
        assert sessions == [
            {
                "signer_url": "https://signer.example.com",
                "signer_headers": None,
                "type": "live",
                "app": None,
                "challenge": _payment_challenge("manifest-1"),
                "max_price": None,
            },
            {
                "signer_url": "https://signer.example.com",
                "signer_headers": None,
                "type": "live",
                "app": None,
                "challenge": _payment_challenge("manifest-2"),
                "max_price": None,
            },
        ]
        assert sig_mock.call_count == 1

    async def test_paid_call_repeated_refresh_requests_are_bounded(self) -> None:
        calls: list[dict[str, str] | None] = []
        payment_attempts = 0
        unpaid_count = 0
        runner_url = "https://service.example.com/apps/runner-1/session"

        class _PaymentSession:
            def __init__(self, signer_url: str, **kwargs: object) -> None:
                del signer_url, kwargs

            async def get_payment(self) -> object:
                nonlocal payment_attempts
                payment_attempts += 1
                raise SignerRefreshRequired("fixed price not found for session")

        def _request_body(
            url: str,
            *,
            method: str | None = None,
            payload: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            timeout: float,
        ) -> tuple[bytes, str]:
            nonlocal unpaid_count
            del method, payload, timeout
            calls.append(headers)
            unpaid_count += 1
            raise LivepeerHTTPError(
                402,
                url,
                _payment_challenge_body(f"manifest-{unpaid_count}"),
                "payment required",
            )

        with (
            mock.patch.object(live_runner, "_request_body", side_effect=_request_body),
            mock.patch.object(live_runner, "LivePaymentSession", _PaymentSession),
            mock.patch.object(
                live_runner,
                "get_signer_info",
                new_callable=mock.AsyncMock,
                return_value=SignerMaterial(
                    address="opaque-payer", sig="opaque-signature"
                ),
            ),
        ):
            with pytest.raises(SignerRefreshRequired, match="fixed price not found"):
                await call_runner(
                    runner_url,
                    signer_url="https://signer.example.com",
                    max_payment_challenge_retries=1,
                )

        assert calls == [
            {"Accept": "*/*", "Livepeer-Payer-Address": "opaque-payer"},
            {"Accept": "*/*", "Livepeer-Payer-Address": "opaque-payer"},
        ]
        assert unpaid_count == 2
        assert payment_attempts == 2


class TestPaymentSessionCallback:
    @pytest.fixture
    def payment_call(self, request):
        url = "https://runner.example.com/call"
        stream = getattr(request, "param", False)
        reply = (
            (
                SimpleNamespace(close=mock.AsyncMock()),
                SimpleNamespace(status=200, headers={}, _writer=None, close=mock.Mock()),
            )
            if stream
            else _json_data({"ok": True})
        )

        def challenge(manifest):
            return LivepeerHTTPError(402, url, _payment_challenge_body(manifest))

        transport = mock.AsyncMock(side_effect=[challenge("manifest-1"), reply])
        signer = mock.AsyncMock(
            return_value={"payment": "payment", "segCreds": "segment", "state": {}}
        )
        with (
            mock.patch.object(
                live_runner, "open_stream" if stream else "_request_body", transport
            ),
            mock.patch.object(
                live_runner,
                "get_signer_info",
                mock.AsyncMock(return_value=SignerMaterial(address="payer", sig="signature")),
            ),
            mock.patch("livepeer_gateway.http.post_json", signer),
        ):
            yield SimpleNamespace(
                kwargs=dict(
                    runner_url=url,
                    signer_url="https://signer.example.com",
                    payment_unit="fixed",
                    stream=stream,
                ),
                transport=transport,
                signer=signer,
                reply=reply,
                challenge=challenge,
            )

    @pytest.mark.parametrize(
        "payment_call,async_callback,payment_unit",
        [(False, False, "fixed"), (True, True, "seconds")],
        indirect=["payment_call"],
    )
    async def test_reports_each_successful_session_before_dispatch(
        self, payment_call, async_callback, payment_unit
    ) -> None:
        call = payment_call
        call.kwargs["payment_unit"] = payment_unit
        call.signer.side_effect = [SignerRefreshRequired("refresh")] + [
            call.signer.return_value
        ] * 2
        call.transport.side_effect = [
            call.challenge("refused"),
            call.challenge("manifest-1"),
            call.challenge("manifest-2"),
            call.reply,
        ]
        sessions: list[LivePaymentSession] = []

        def collect(session):
            assert (
                call.signer.await_count
                == call.transport.await_count
                == len(sessions) + 2
            )
            sessions.append(session)

        callback = mock.AsyncMock(side_effect=collect) if async_callback else collect
        result = await call_runner(**call.kwargs, on_payment_session=callback)
        if call.kwargs["stream"]:
            await result.aclose()
        assert [s.manifest_id for s in sessions] == ["manifest-1", "manifest-2"]
        assert result.payment_session is (
            sessions[-1] if payment_unit == "seconds" else None
        )
        assert call.transport.await_count == 4

    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("failed"),
            SignerRefreshRequired("failed"),
            LivepeerHTTPError(402, "https://callback.example.com"),
        ],
    )
    async def test_callback_errors_abort_without_retry(
        self, payment_call, error
    ) -> None:
        callback = mock.AsyncMock(side_effect=error)
        with pytest.raises(type(error)) as raised:
            await call_runner(**payment_call.kwargs, on_payment_session=callback)
        assert raised.value is error
        assert raised.value.__context__ is None
        assert (
            payment_call.transport.await_count == payment_call.signer.await_count == 1
        )

    @pytest.mark.parametrize(
        "outcome",
        [
            LivepeerHTTPError(403, "https://signer.example.com"),
            {"segCreds": "segment", "state": {}},
            {"payment": "payment", "state": {}},
            {"payment": "payment", "segCreds": None, "state": {}},
            {"payment": "payment", "segCreds": "", "state": {}},
            {"payment": "payment", "segCreds": 123, "state": {}},
        ],
    )
    async def test_signer_failure_does_not_report(self, payment_call, outcome) -> None:
        if isinstance(outcome, Exception):
            payment_call.signer.side_effect = outcome
        else:
            payment_call.signer.return_value = outcome
        callback = mock.Mock()
        with pytest.raises(LivepeerGatewayError):
            await call_runner(**payment_call.kwargs, on_payment_session=callback)
        callback.assert_not_called()
        assert payment_call.transport.await_count == 1

    async def test_paid_request_failure_preserves_notification(
        self, payment_call
    ) -> None:
        call = payment_call
        error = LivepeerHTTPError(500, "https://runner.example.com")
        call.transport.side_effect = [call.challenge("manifest-1"), error]
        sessions: list[LivePaymentSession] = []
        with pytest.raises(LivepeerHTTPError) as raised:
            await call_runner(**call.kwargs, on_payment_session=sessions.append)
        assert raised.value is error
        assert [s.manifest_id for s in sessions] == ["manifest-1"]

    @pytest.mark.parametrize("phase", ["signing", "callback"])
    async def test_cancellation_remains_prompt(self, payment_call, phase) -> None:
        call = payment_call
        entered, release = asyncio.Event(), asyncio.Event()

        async def block(*_args, **_kwargs):
            entered.set()
            await release.wait()
            return call.signer.return_value

        callback = mock.AsyncMock(side_effect=block if phase == "callback" else None)
        if phase == "signing":
            call.signer.side_effect = block
        task = asyncio.create_task(
            call_runner(**call.kwargs, on_payment_session=callback)
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            task.cancel()
            done, _ = await asyncio.wait([task], timeout=1)
            assert task in done
            with pytest.raises(asyncio.CancelledError):
                await task
            assert callback.await_count == (1 if phase == "callback" else 0)
            assert call.transport.await_count == 1
        finally:
            release.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def _payment_challenge_body(manifest_id: str) -> str:
    return json.dumps(
        {
            "payment_params": "opaque-payment-params",
            "orchestrator": "https://orchestrator.example.com",
            "manifest_id": manifest_id,
            "payment_url": _payment_url(manifest_id),
        }
    )


def _payment_challenge(manifest_id: str) -> LivePaymentChallenge:
    return LivePaymentChallenge(
        payment_params="opaque-payment-params",
        manifest_id=manifest_id,
        payment_url=_payment_url(manifest_id),
    )


def _payment_url(manifest_id: str) -> str:
    return (
        "https://orchestrator.example.com/apps/runner-1/session/"
        f"{manifest_id}/payment"
    )


def _json_data(data: dict[str, object]) -> tuple[bytes, str]:
    return json.dumps(data).encode("utf-8"), "application/json"


class _FakeO2RReader:
    instances: list[_FakeO2RReader] = []
    _subscriber: SimpleNamespace | None = None

    def __init__(
        self,
        events_url: str,
        *,
        start_seq: int,
        on_event: object,
        **_kwargs: object,
    ) -> None:
        self.events_url = events_url
        self.start_seq = start_seq
        self._next_seq = start_seq
        self.on_event = on_event
        self.closed = False
        self._task = asyncio.create_task(asyncio.Event().wait())
        type(self).instances.append(self)

    def callback_task(self) -> asyncio.Task[None]:
        return self._task

    async def close(self, **_kwargs: object) -> None:
        self.closed = True
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


def _registration(*, runner_id: str = "runner-1", **kwargs) -> LiveRunnerRegistration:
    return LiveRunnerRegistration(
        orchestrator_url="http://localhost:8935",
        secret="secret",
        runner_id=runner_id,
        runner_url="http://localhost:9000",
        app="test",
        price_info=LiveRunnerPriceInfo(0),
        **kwargs,
    )


class TestLiveRunnerRegistration:
    async def test_reserve_callback_can_stop_before_application_request(self) -> None:
        released_events: list[LiveRunnerSessionEvent] = []

        async def on_reserve(event: LiveRunnerSessionEvent) -> None:
            assert event.session_token == "session-token"
            await reg.stop_session(event.session_id)

        reg = _registration(
            runner_id="runner/1",
            timeout=12.0,
            on_session_reserve=on_reserve,
            on_session_release=released_events.append,
        )
        reg.orchestrator_url = "https://service.example.com/api"
        stop = mock.AsyncMock()
        with mock.patch.object(live_runner, "_post_empty", stop):
            await reg._handle_o2r_message(
                {"event": "reserved", "session": " session/1 ", "session_token": " session-token "}
            )
            stop.assert_awaited_once_with(
                "https://service.example.com/api/runner/runner%2F1/session/session%2F1/stop",
                headers={"Livepeer-Session-Token": "session-token"},
                timeout=12.0,
            )
            assert reg.active_session_ids == ()
            assert released_events == []
            await reg._handle_o2r_message({"event": "released", "session": "session/1"})

        assert [event.session_id for event in released_events] == ["session/1"]
        assert released_events[0].session_token == ""

    async def test_stop_session_failure_retains_credentials(self) -> None:
        reg = _registration()
        await reg._handle_o2r_message(
            {"event": "reserved", "session": "session-1", "session_token": "token"}
        )
        with (
            mock.patch.object(live_runner, "_post_empty", side_effect=LivepeerHTTPError(503, "url", "unavailable")),
            pytest.raises(LivepeerHTTPError),
        ):
            await reg.stop_session("session-1")
        assert reg._active_sessions == {"session-1": "token"}

    async def test_stop_session_preserves_replacement_reservation(self) -> None:
        reg = _registration()
        await reg._handle_o2r_message(
            {"event": "reserved", "session": "session-1", "session_token": "old-token"}
        )

        async def replace_before_response(*args, **kwargs):
            await reg._handle_o2r_message({"event": "released", "session": "session-1"})
            await reg._handle_o2r_message(
                {"event": "reserved", "session": "session-1", "session_token": "new-token"}
            )

        with mock.patch.object(live_runner, "_post_empty", side_effect=replace_before_response):
            await reg.stop_session("session-1")
        assert reg._active_sessions == {"session-1": "new-token"}

    @pytest.mark.parametrize(
        "token_fields", [None, {}, {"session_token": " "}],
        ids=["unknown-session", "missing-token", "blank-token"],
    )
    async def test_stop_session_requires_token(
        self, token_fields: dict[str, object] | None
    ) -> None:
        reg = _registration()
        if token_fields is not None:
            await reg._handle_o2r_message(
                {"event": "reserved", "session": "session-1", **token_fields}
            )
        with (
            mock.patch.object(live_runner, "_post_empty") as stop,
            pytest.raises(LivepeerGatewayError, match="has no session token"),
        ):
            await reg.stop_session("session-1")
        stop.assert_not_awaited()

    async def test_initial_heartbeat_starts_o2r_channel_reader_callback_once(
        self,
    ) -> None:
        _FakeO2RReader.instances = []
        calls: list[dict[str, object]] = []
        second_heartbeat = asyncio.Event()

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            del url, headers, timeout
            calls.append(payload)
            if len(calls) >= 2:
                second_heartbeat.set()
            response: dict[str, object] = {
                "runner_id": "runner-1",
                "heartbeat_interval": "1h",
                "heartbeat_secret": "heartbeat-token",
            }
            if len(calls) == 1:
                response["o2r"] = {
                    "name": "o2r",
                    "channel_name": "runner-1-secret-o2r",
                    "url": "https://service.example.com/trickle/runner-1-secret-o2r",
                    "mime_type": "application/octet-stream",
                }
            return response

        with (
            mock.patch.object(live_runner, "post_json", side_effect=_post_json),
            mock.patch.object(live_runner, "ChannelReader", _FakeO2RReader),
        ):
            reg = await register_runner(
                "http://orch.example.com",
                secret="secret-token",
                runner_url="https://runner.example.com",
                app="live-video-to-video/scope",
                auto_detect_gpu=False,
                heartbeat_interval_s=0.01,
                unregister_on_close=False,
            )
            await asyncio.wait_for(second_heartbeat.wait(), timeout=1.0)
            await reg.close()

        assert len(_FakeO2RReader.instances) == 1
        reader = _FakeO2RReader.instances[0]
        assert (
            reader.events_url
            == "https://service.example.com/trickle/runner-1-secret-o2r"
        )
        assert reader.start_seq == 0
        assert callable(reader.on_event)
        assert reg.o2r_channel["name"] == "o2r"
        assert reader.closed
        assert calls[0]["session_ids"] == []
        assert calls[1]["session_ids"] == []

    async def test_o2r_session_messages_track_active_ids_by_age_and_invoke_callbacks(
        self,
    ) -> None:
        _FakeO2RReader.instances = []
        sync_events: list[LiveRunnerSessionEvent] = []
        async_events: list[LiveRunnerSessionEvent] = []
        heartbeat_payloads: list[dict[str, object]] = []
        sessions_advertised = asyncio.Event()

        def _on_reserve(event: LiveRunnerSessionEvent) -> None:
            sync_events.append(event)

        async def _on_release(event: LiveRunnerSessionEvent) -> None:
            async_events.append(event)

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            del url, headers, timeout
            heartbeat_payloads.append(payload)
            if payload.get("session_ids") == ["session-a"]:
                sessions_advertised.set()
            response: dict[str, object] = {
                "runner_id": "runner-1",
                "heartbeat_interval": "1h",
                "heartbeat_secret": "heartbeat-token",
            }
            if len(heartbeat_payloads) == 1:
                response["o2r"] = {
                    "name": "o2r",
                    "channel_name": "runner-1-secret-o2r",
                    "url": "https://service.example.com/trickle/runner-1-secret-o2r",
                    "mime_type": "application/octet-stream",
                }
            return response

        with (
            mock.patch.object(live_runner, "post_json", side_effect=_post_json),
            mock.patch.object(live_runner, "ChannelReader", _FakeO2RReader),
        ):
            reg = await register_runner(
                "http://localhost:8935",
                secret="secret-token",
                runner_url="http://localhost:9000",
                app="live-video-to-video/scope",
                price=10,
                auto_detect_gpu=False,
                heartbeat_interval_s=0.01,
                unregister_on_close=False,
                on_session_reserve=_on_reserve,
                on_session_release=_on_release,
            )
            reader = _FakeO2RReader.instances[0]
            on_event = reader.on_event
            assert callable(on_event)

            await on_event({"keep": "alive"})
            await on_event(
                {
                    "event": "reserved",
                    "session": "session-b",
                    "session_token": "original-token",
                    "timestamp": "2026-05-20T17:00:00Z",
                }
            )
            await on_event({"event": "reserved", "session": "session-a"})
            await on_event(
                {"event": "reserved", "session": "session-b", "session_token": "refreshed-token"}
            )
            await on_event({"event": "reserved", "session": "session-b"})
            assert reg.active_session_ids == ("session-b", "session-a")
            assert reg._active_sessions["session-b"] == "refreshed-token"

            await on_event(
                {
                    "event": "released",
                    "session": "session-b",
                    "timestamp": "2026-05-20T17:01:00Z",
                }
            )
            assert reg.active_session_ids == ("session-a",)

            await on_event({"event": "released", "session": "missing"})
            assert reg.active_session_ids == ("session-a",)
            await asyncio.wait_for(sessions_advertised.wait(), timeout=1.0)
            await reg.close()

        assert reg.active_session_ids == ("session-a",)
        assert heartbeat_payloads[0]["session_ids"] == []
        assert ["session-a"] in [
            payload["session_ids"] for payload in heartbeat_payloads
        ]
        assert [event.session_id for event in sync_events] == [
            "session-b",
            "session-a",
            "session-b",
            "session-b",
        ]
        assert sync_events[0].event == "reserved"
        assert sync_events[0].app_id == reg.runner_id
        assert sync_events[0].timestamp == "2026-05-20T17:00:00Z"
        assert [event.session_id for event in async_events] == ["session-b", "missing"]
        assert async_events[0].event == "released"

    async def test_o2r_unknown_messages_are_ignored(self, caplog) -> None:
        _FakeO2RReader.instances = []
        events: list[LiveRunnerSessionEvent] = []
        response = {
            "runner_id": "runner-1",
            "heartbeat_interval": "1h",
            "heartbeat_secret": "heartbeat-token",
            "o2r": {
                "name": "o2r",
                "channel_name": "runner-1-secret-o2r",
                "url": "https://service.example.com/trickle/runner-1-secret-o2r",
                "mime_type": "application/octet-stream",
            },
        }
        with (
            mock.patch.object(live_runner, "post_json", return_value=response),
            mock.patch.object(live_runner, "ChannelReader", _FakeO2RReader),
        ):
            reg = await register_runner(
                "http://localhost:8935",
                secret="secret-token",
                runner_url="http://localhost:9000",
                app="live-video-to-video/scope",
                price=10,
                auto_detect_gpu=False,
                unregister_on_close=False,
                on_session_reserve=events.append,
                on_session_release=events.append,
            )
            on_event = _FakeO2RReader.instances[0].on_event
            with caplog.at_level("WARNING", logger=live_runner._LOG.name):
                await on_event({"event": "reserved"})
                await on_event({"event": "updated", "session": "session-1"})
            await reg.close()

        assert reg.active_session_ids == ()
        assert events == []
        assert len(caplog.records) == 2

    async def test_register_sends_payload_and_reuses_runner_id_with_returned_orchestrator(
        self, caplog
    ) -> None:
        calls: list[tuple[str, dict[str, object], dict[str, str]]] = []
        second_heartbeat = asyncio.Event()

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, str]:
            calls.append((url, payload, headers))
            if len(calls) == 1:
                return {
                    "runner_id": "runner-1",
                    "orchestrator": "https://service.example.com/orch-base",
                    "heartbeat_interval": "10s",
                    "heartbeat_ttl": "20s",
                    "heartbeat_secret": "heartbeat-token",
                }
            second_heartbeat.set()
            return {
                "runner_id": "runner-1",
                "orchestrator": "https://service.example.com/orch-base",
                "heartbeat_interval": "10s",
                "heartbeat_ttl": "20s",
            }

        with (
            mock.patch.object(live_runner, "post_json", side_effect=_post_json),
            mock.patch.object(
                live_runner,
                "detect_process_gpu",
            ) as detect_gpu_mock,
        ):
            with caplog.at_level("INFO", logger=live_runner._LOG.name):
                reg = await register_runner(
                    "https://initial.example.com/api",
                    secret="secret-token",
                    runner_url="https://runner.example.com",
                    app="live-video-to-video/scope",
                    price=10,
                    currency=" WEI ",
                    unit=" CUSTOM ",
                    proxy=True,
                    metadata='{"region":"us-west","tier":"warm"}',
                    gpu=LiveRunnerGPU(id="gpu-1", name="NVIDIA L40S", vram_mb=46068),
                    heartbeat_interval_s=0.01,
                    unregister_on_close=False,
                )
                await asyncio.wait_for(second_heartbeat.wait(), timeout=1.0)
                await reg.close()

        assert len(calls) >= 2
        assert calls[0][0] == "https://initial.example.com/api/runners/heartbeat"
        assert calls[1][0] == "https://service.example.com/orch-base/runners/heartbeat"
        assert (
            "Registering live runner with orchestrator https://initial.example.com/api"
            in caplog.messages[0]
        )
        assert (
            "Live runner registration using orchestrator https://service.example.com/orch-base "
            "returned by https://initial.example.com/api" in caplog.messages[1]
        )
        assert calls[0][2] == {"Authorization": "secret-token"}
        assert calls[1][2] == {"Authorization": "heartbeat-token"}
        assert calls[0][1]["mode"] == "persistent"
        assert calls[0][1]["proxy"] is True
        assert calls[1][1]["proxy"] is True
        assert calls[0][1]["price_info"] == {
            "price": 10,
            "currency": "wei",
            "unit": "custom",
        }
        assert calls[0][1]["gpu"] == {
            "id": "gpu-1",
            "name": "NVIDIA L40S",
            "vram_mb": 46068,
        }
        assert calls[0][1]["metadata"] == '{"region":"us-west","tier":"warm"}'
        assert calls[0][1]["session_ids"] == []
        assert "runner_id" not in calls[0][1]
        assert calls[1][1]["runner_id"] == "runner-1"
        assert calls[1][1]["metadata"] == '{"region":"us-west","tier":"warm"}'
        assert reg.runner_id == "runner-1"
        assert reg.orchestrator_url == "https://service.example.com/orch-base"
        assert reg.heartbeat_ttl_s == 20.0
        detect_gpu_mock.assert_not_called()

    async def test_register_uses_server_interval_when_no_override(self) -> None:
        with mock.patch.object(
            live_runner,
            "post_json",
            return_value={
                "runner_id": "runner-1",
                "heartbeat_interval": "500ms",
                "heartbeat_ttl": "1m",
                "heartbeat_secret": "heartbeat-token",
            },
        ):
            reg = await register_runner(
                "http://orch.example.com",
                secret="secret-token",
                runner_url="https://runner.example.com",
                app="live-video-to-video/scope",
                price=10,
                auto_detect_gpu=False,
            )
            await reg.close()

        assert reg.heartbeat_interval_s == 0.5
        assert reg.heartbeat_ttl_s == 60.0

    async def test_register_can_advertise_single_shot_mode(self) -> None:
        calls: list[tuple[str, dict[str, object], dict[str, str]]] = []

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, str]:
            calls.append((url, payload, headers))
            return {
                "runner_id": "runner-1",
                "heartbeat_interval": "1h",
                "heartbeat_secret": "heartbeat-token",
            }

        with mock.patch.object(live_runner, "post_json", side_effect=_post_json):
            reg = await register_runner(
                "http://orch.example.com",
                secret="secret-token",
                runner_url="https://runner.example.com",
                app="livepeer-sample/websocket-pingpong",
                mode="single-shot",
                auto_detect_gpu=False,
            )
            await reg.close()

        assert calls[0][1]["mode"] == "single-shot"

    async def test_register_rejects_invalid_mode_before_heartbeat(self) -> None:
        with mock.patch.object(live_runner, "post_json") as post_json_mock:
            with pytest.raises(ValueError):
                await register_runner(
                    "http://orch.example.com",
                    secret="secret-token",
                    runner_url="https://runner.example.com",
                    app="livepeer-sample/websocket-pingpong",
                    mode="stream",
                    auto_detect_gpu=False,
                )

        post_json_mock.assert_not_called()

    async def test_close_unregisters_with_canonical_orchestrator_path(self) -> None:
        unregistered: list[tuple[str, dict[str, str], float]] = []

        def _post_empty(url: str, headers: dict[str, str], timeout: float) -> None:
            unregistered.append((url, headers, timeout))

        with mock.patch.object(
            live_runner,
            "post_json",
            return_value={
                "runner_id": "runner-1",
                "orchestrator": "https://service.example.com/api",
                "heartbeat_interval": "1h",
                "heartbeat_secret": "heartbeat-token",
            },
        ):
            with mock.patch.object(live_runner, "_post_empty", side_effect=_post_empty):
                reg = await register_runner(
                    "http://orch.example.com",
                    secret="secret-token",
                    runner_url="https://runner.example.com",
                    app="live-video-to-video/scope",
                    price=10,
                    auto_detect_gpu=False,
                )
                await reg.close()

        assert unregistered == [
            (
                "https://service.example.com/api/runners/runner-1/unregister",
                {"Authorization": "heartbeat-token"},
                5.0,
            )
        ]

    async def test_initial_heartbeat_requires_heartbeat_secret(self) -> None:
        with mock.patch.object(
            live_runner,
            "post_json",
            return_value={"runner_id": "runner-1", "heartbeat_interval": "1h"},
        ):
            with pytest.raises(LivepeerGatewayError):
                await register_runner(
                    "http://orch.example.com",
                    secret="secret-token",
                    runner_url="https://runner.example.com",
                    app="live-video-to-video/scope",
                    price=10,
                    auto_detect_gpu=False,
                )

    @pytest.mark.parametrize(("new_channel", "state"), [("old/", "live"), ("new", "live"), ("old", "closing"), ("old", "errored"), ("old", "eos")])
    async def test_heartbeat_resets_auth_after_invalid_authorization(self, new_channel: str, state: str) -> None:
        _FakeO2RReader.instances = []
        calls: list[tuple[str, dict[str, object], dict[str, str]]] = []
        auth_refreshed = asyncio.Event()

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, payload, headers))
            if headers["Authorization"] == "heartbeat-token":
                pending = SimpleNamespace(headers={"Lp-Trickle-Closed": ""} if state == "eos" else {})
                _FakeO2RReader.instances[0]._subscriber = SimpleNamespace(_closing=state == "closing", _errored=state == "errored", _pending_get=pending)
                raise LivepeerHTTPError(401, url, "any body")
            channel = {1: "old", 3: new_channel}.get(len(calls), "ignored")
            if len(calls) >= 4:
                auth_refreshed.set()
            return {
                "runner_id": "runner-1",
                "heartbeat_interval": "1h",
                "heartbeat_secret": (
                    "heartbeat-token" if len(calls) == 1 else "fresh-heartbeat-token"
                ),
                "o2r": {
                    "name": "o2r",
                    "channel_name": "updated" if len(calls) >= 3 else "initial",
                    "url": f"https://service.example.com/trickle/{channel}",
                    "mime_type": "application/json",
                },
            }

        with (
            mock.patch.object(live_runner, "post_json", side_effect=_post_json),
            mock.patch.object(live_runner, "ChannelReader", _FakeO2RReader),
        ):
            reg = await register_runner(
                "http://localhost:8935",
                secret="secret-token",
                runner_url="http://localhost:9000",
                app="live-video-to-video/scope",
                price=10,
                auto_detect_gpu=False,
                heartbeat_interval_s=0.01,
                unregister_on_close=False,
            )
            try:
                await asyncio.wait_for(auth_refreshed.wait(), timeout=1.0)
                assert len(_FakeO2RReader.instances) == (1 if new_channel == "old/" else 2)
                reader = _FakeO2RReader.instances[-1]
                assert reader.events_url.endswith(f"/{new_channel.rstrip('/')}")
                assert reg.o2r_channel["channel_name"] == "updated"
                assert _FakeO2RReader.instances[0].callback_task().cancelling() == (new_channel == "new" or state in {"errored", "eos"})
                await reader.on_event({"event": "reserved", "session": "fresh"})
                assert reg.active_session_ids == ("fresh",)
            finally:
                await reg.close()
                if state == "closing":
                    await _FakeO2RReader.instances[0].close()

        assert [headers for _, _, headers in calls[:4]] == [
            {"Authorization": "secret-token"},
            {"Authorization": "heartbeat-token"},
            {"Authorization": "secret-token"},
            {"Authorization": "fresh-heartbeat-token"},
        ]
        assert calls[2][1]["runner_id"] == "runner-1"

    async def test_heartbeat_non_401_logs_without_reset_or_traceback(
        self, caplog
    ) -> None:
        calls: list[tuple[str, dict[str, object], dict[str, str]]] = []
        heartbeat_failed = asyncio.Event()

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, str]:
            calls.append((url, payload, headers))
            if len(calls) == 1:
                return {
                    "runner_id": "runner-1",
                    "heartbeat_interval": "1h",
                    "heartbeat_secret": "heartbeat-token",
                }
            heartbeat_failed.set()
            raise LivepeerHTTPError(403, url, "forbidden")

        with mock.patch.object(live_runner, "post_json", side_effect=_post_json):
            with caplog.at_level("WARNING", logger=live_runner._LOG.name):
                reg = await register_runner(
                    "http://localhost:8935",
                    secret="secret-token",
                    runner_url="http://localhost:9000",
                    app="live-video-to-video/scope",
                    price=10,
                    auto_detect_gpu=False,
                    heartbeat_interval_s=0.01,
                    unregister_on_close=False,
                )
                await asyncio.wait_for(heartbeat_failed.wait(), timeout=1.0)
                await asyncio.sleep(0)
                await reg.close()

        assert len(calls) >= 2
        assert calls[0][2] == {"Authorization": "secret-token"}
        assert all(
            headers == {"Authorization": "heartbeat-token"}
            for _, _, headers in calls[1:]
        )
        assert len(caplog.records) == 1
        assert caplog.records[0].exc_info is None
        assert "http 403" in caplog.messages[0].lower()

    async def test_create_trickle_channels_sends_authenticated_payload_and_returns_channels(
        self,
    ) -> None:
        calls: list[tuple[str, dict[str, object], dict[str, str], float]] = []

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, payload, headers, timeout))
            return {
                "channels": [
                    {
                        "name": "foo",
                        "channel_name": "session-1-foo",
                        "url": "https://service.example.com/api/ai/trickle/session-1-foo",
                        "internal_url": "http://orchestrator:8935/api/ai/trickle/session-1-foo",
                        "mime_type": "video/MP2T",
                    }
                ]
            }

        reg = LiveRunnerRegistration(
            orchestrator_url="https://initial.example.com",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner/1",
            timeout=12.0,
        )
        reg.orchestrator_url = "https://service.example.com/api"

        with mock.patch.object(live_runner, "post_json", side_effect=_post_json):
            channels = await reg.create_trickle_channels(
                "session/1",
                [{"name": "foo", "mime_type": "video/MP2T"}],
                session_token="session-token",
            )

        assert len(channels) == 1
        assert channels[0]["channel_name"] == "session-1-foo"
        assert (
            channels[0]["url"]
            == "https://service.example.com/api/ai/trickle/session-1-foo"
        )
        assert (
            channels[0]["internal_url"]
            == "http://orchestrator:8935/api/ai/trickle/session-1-foo"
        )
        assert calls == [
            (
                "https://service.example.com/api/runner/runner%2F1/session/session%2F1/channels",
                {"channels": [{"name": "foo", "mime_type": "video/MP2T"}]},
                {"Livepeer-Session-Token": "session-token"},
                12.0,
            )
        ]

    async def test_create_trickle_channels_accepts_request_headers(self) -> None:
        calls: list[tuple[str, dict[str, str]]] = []

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, headers))
            return {
                "channels": [
                    {
                        "name": "foo",
                        "channel_name": "session-1-foo",
                        "url": "https://service.example.com/api/ai/trickle/session-1-foo",
                        "mime_type": "video/MP2T",
                    }
                ]
            }

        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com/api",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner-1",
        )
        request = SimpleNamespace(
            headers={
                "Livepeer-Session-Id": "session-1",
                "Livepeer-Session-Token": "session-token",
            }
        )

        with mock.patch.object(live_runner, "post_json", side_effect=_post_json):
            await reg.create_trickle_channels(
                request, [{"name": "foo", "mime_type": "video/MP2T"}]
            )

        assert calls == [
            (
                "https://service.example.com/api/runner/runner-1/session/session-1/channels",
                {"Livepeer-Session-Token": "session-token"},
            )
        ]

    async def test_create_trickle_channels_standalone_uses_session_control_header(
        self,
    ) -> None:
        calls: list[tuple[str, dict[str, object], dict[str, str], float]] = []

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, payload, headers, timeout))
            return {
                "channels": [
                    {
                        "name": "foo",
                        "channel_name": "session-1-foo",
                        "url": "https://service.example.com/api/ai/trickle/session-1-foo",
                        "mime_type": "video/MP2T",
                    }
                ]
            }

        request = SimpleNamespace(
            headers={
                "Livepeer-Session-Id": "session/1",
                "Livepeer-Session-Token": "session-token",
                "Livepeer-Session-Control": "https://service.example.com/api/runner/runner%2F1/session/session%2F1",
            }
        )

        with mock.patch.object(live_runner, "post_json", side_effect=_post_json):
            channels = await live_runner.create_trickle_channels(
                request,
                [{"name": "foo", "mime_type": "video/MP2T"}],
                timeout=12.0,
            )

        assert channels[0]["channel_name"] == "session-1-foo"
        assert calls == [
            (
                "https://service.example.com/api/runner/runner%2F1/session/session%2F1/channels",
                {"channels": [{"name": "foo", "mime_type": "video/MP2T"}]},
                {"Livepeer-Session-Token": "session-token"},
                12.0,
            )
        ]

    async def test_remove_trickle_channels_sends_authenticated_delete_payload(
        self,
    ) -> None:
        calls: list[tuple[str, str, dict[str, object], dict[str, str], float]] = []

        def _request_json(
            url: str,
            *,
            method: str,
            payload: dict[str, object],
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, method, payload, headers, timeout))
            return {"deleted": ["foo", "bar"]}

        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com/api",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner-1",
            timeout=12.0,
        )

        with mock.patch.object(live_runner, "request_json", side_effect=_request_json):
            deleted = await reg.remove_trickle_channels(
                "session-1", ["foo", "bar"], session_token="session-token"
            )

        assert deleted == ["foo", "bar"]
        assert calls == [
            (
                "https://service.example.com/api/runner/runner-1/session/session-1/channels",
                "DELETE",
                {"channels": ["foo", "bar"]},
                {"Livepeer-Session-Token": "session-token"},
                12.0,
            )
        ]

    async def test_remove_trickle_channels_accepts_request_headers(self) -> None:
        calls: list[tuple[str, dict[str, str]]] = []

        def _request_json(
            url: str,
            *,
            method: str,
            payload: dict[str, object],
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, headers))
            return {"deleted": ["foo"]}

        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com/api",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner-1",
        )
        request = SimpleNamespace(
            headers={
                "Livepeer-Session-Id": "session-1",
                "Livepeer-Session-Token": "session-token",
            }
        )

        with mock.patch.object(live_runner, "request_json", side_effect=_request_json):
            deleted = await reg.remove_trickle_channels(request, ["foo"])

        assert deleted == ["foo"]
        assert calls == [
            (
                "https://service.example.com/api/runner/runner-1/session/session-1/channels",
                {"Livepeer-Session-Token": "session-token"},
            )
        ]

    async def test_remove_trickle_channels_standalone_uses_session_control_header(
        self,
    ) -> None:
        calls: list[tuple[str, str, dict[str, object], dict[str, str], float]] = []

        def _request_json(
            url: str,
            *,
            method: str,
            payload: dict[str, object],
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, method, payload, headers, timeout))
            return {"deleted": ["foo"]}

        request = SimpleNamespace(
            headers={
                "Livepeer-Session-Id": "session-1",
                "Livepeer-Session-Token": "session-token",
                "Livepeer-Session-Control": "https://service.example.com/api/runner/runner-1/session/session-1",
            }
        )

        with mock.patch.object(live_runner, "request_json", side_effect=_request_json):
            deleted = await live_runner.remove_trickle_channels(
                request,
                ["foo"],
                timeout=12.0,
            )

        assert deleted == ["foo"]
        assert calls == [
            (
                "https://service.example.com/api/runner/runner-1/session/session-1/channels",
                "DELETE",
                {"channels": ["foo"]},
                {"Livepeer-Session-Token": "session-token"},
                12.0,
            )
        ]

    @pytest.mark.parametrize(
        ("runner_id", "session_token"),
        [("", "token"), ("runner-1", "")],
        ids=["missing-runner-id", "missing-session-token"],
    )
    async def test_trickle_channel_methods_require_runner_id_and_session_token(
        self, runner_id: str, session_token: str
    ) -> None:
        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id=runner_id,
        )

        with pytest.raises(LivepeerGatewayError):
            await reg.create_trickle_channels(
                "session-1",
                [{"name": "foo", "mime_type": "video/MP2T"}],
                session_token=session_token,
            )
        with pytest.raises(LivepeerGatewayError):
            await reg.remove_trickle_channels(
                "session-1",
                ["foo"],
                session_token=session_token,
            )

    async def test_create_trickle_channels_rejects_invalid_channel_request_shape(
        self,
    ) -> None:
        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner-1",
        )

        with pytest.raises(TypeError):
            await reg.create_trickle_channels(
                "session-1", [{"name": "foo"}], session_token="token"
            )  # type: ignore[typeddict-item]
        with pytest.raises(TypeError):
            await reg.create_trickle_channels(
                "session-1", [{"name": "foo", "mime_type": 123}], session_token="token"
            )  # type: ignore[typeddict-item]

    async def test_create_trickle_channels_rejects_malformed_response(self) -> None:
        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner-1",
        )

        with mock.patch.object(
            live_runner, "post_json", return_value={"channels": "not-a-list"}
        ):
            with pytest.raises(LivepeerGatewayError):
                await reg.create_trickle_channels(
                    "session-1",
                    [{"name": "foo", "mime_type": "video/MP2T"}],
                    session_token="token",
                )

        with mock.patch.object(
            live_runner,
            "post_json",
            return_value={
                "channels": [
                    {
                        "name": "foo",
                        "channel_name": "session-1-foo",
                        "url": "https://service.example.com/api/ai/trickle/session-1-foo",
                        "internal_url": 123,
                        "mime_type": "video/MP2T",
                    }
                ]
            },
        ):
            with pytest.raises(LivepeerGatewayError):
                await reg.create_trickle_channels(
                    "session-1",
                    [{"name": "foo", "mime_type": "video/MP2T"}],
                    session_token="token",
                )

    async def test_remove_trickle_channels_rejects_malformed_response(self) -> None:
        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner-1",
        )

        with mock.patch.object(
            live_runner, "request_json", return_value={"deleted": "not-a-list"}
        ):
            with pytest.raises(LivepeerGatewayError):
                await reg.remove_trickle_channels(
                    "session-1", ["foo"], session_token="token"
                )

    async def test_create_proxy_sends_authenticated_payload_and_returns_proxy(
        self,
    ) -> None:
        calls: list[tuple[str, dict[str, object], dict[str, str], float]] = []

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, payload, headers, timeout))
            return {
                "proxy_id": "proxy-1",
                "url": "https://proxy.example.com/app",
            }

        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com/api",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner/1",
            timeout=12.0,
        )

        with mock.patch.object(live_runner, "post_json", side_effect=_post_json):
            proxy = await reg.create_proxy(
                "session/1",
                "http://runner.example.com:7860/app",
                session_token="session-token",
            )

        assert proxy.proxy_id == "proxy-1"
        assert proxy.url == "https://proxy.example.com/app"
        assert calls == [
            (
                "https://service.example.com/api/runner/runner%2F1/session/session%2F1/proxy",
                {"target_url": "http://runner.example.com:7860/app"},
                {"Livepeer-Session-Token": "session-token"},
                12.0,
            )
        ]

    async def test_create_proxy_standalone_uses_session_control_header(self) -> None:
        calls: list[tuple[str, dict[str, object], dict[str, str], float]] = []

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, payload, headers, timeout))
            return {
                "proxy_id": "proxy-2",
                "url": "https://proxy.example.com/2",
            }

        request = SimpleNamespace(
            headers={
                "Livepeer-Session-Id": "session/1",
                "Livepeer-Session-Token": "session-token",
                "Livepeer-Session-Control": "https://service.example.com/api/runner/runner%2F1/session/session%2F1",
            }
        )

        with mock.patch.object(live_runner, "post_json", side_effect=_post_json):
            proxy = await create_proxy(
                request,
                "http://runner.example.com:7860/app",
                timeout=12.0,
            )

        assert proxy.proxy_id == "proxy-2"
        assert calls == [
            (
                "https://service.example.com/api/runner/runner%2F1/session/session%2F1/proxy",
                {"target_url": "http://runner.example.com:7860/app"},
                {"Livepeer-Session-Token": "session-token"},
                12.0,
            )
        ]

    @pytest.mark.parametrize(
        "target_url",
        [None, " \t "],
        ids=["missing", "blank"],
    )
    async def test_create_proxy_omits_missing_or_blank_target_url(
        self, target_url: str | None
    ) -> None:
        calls: list[tuple[str, dict[str, object], dict[str, str], float]] = []

        def _post_json(
            url: str,
            payload: dict[str, object],
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> dict[str, object]:
            calls.append((url, payload, headers, timeout))
            return {
                "proxy_id": "proxy-default",
                "url": "https://proxy.example.com/default",
            }

        reg = LiveRunnerRegistration(
            orchestrator_url="https://service.example.com/api",
            secret="secret-token",
            runner_url="https://runner.example.com",
            app="live-video-to-video/scope",
            price_info=LiveRunnerPriceInfo(10),
            runner_id="runner-1",
        )

        with mock.patch.object(live_runner, "post_json", side_effect=_post_json):
            proxy = await reg.create_proxy(
                "session-1",
                target_url,
                session_token="session-token",
            )
            assert proxy.proxy_id == "proxy-default"
            assert proxy.url == "https://proxy.example.com/default"

        assert calls == [
            (
                "https://service.example.com/api/runner/runner-1/session/session-1/proxy",
                {},
                {"Livepeer-Session-Token": "session-token"},
                5.0,
            ),
        ]


def _snapshot_registration(**kwargs) -> LiveRunnerRegistration:
    return LiveRunnerRegistration(
        orchestrator_url="https://orch.example.com/api", secret="bootstrap", runner_id="owner",
        apps=[
            LiveRunnerAppOptions("example/app", "https://runner.example.com/first", id="first"),
            LiveRunnerAppOptions("example/app", "https://runner.example.com/second"),
        ],
        **kwargs,
    )


def _snapshot_response(channel: str = "o2r", **overrides) -> dict:
    return {
        "runner_id": "owner", "heartbeat_secret": "heartbeat-token", "heartbeat_interval": "1h",
        "apps": [{"id": "first"}, {"id": "second"}],
        "o2r": {
            "name": "o2r", "channel_name": channel,
            "url": f"https://orch.example.com/trickle/{channel}", "mime_type": "application/json",
        },
        **overrides,
    }


class TestLiveRunnerAppSnapshots:
    @pytest.fixture
    def post_json(self):
        with mock.patch.object(live_runner, "post_json", new_callable=mock.AsyncMock) as post:
            yield post

    @pytest.fixture
    def post_empty(self):
        with mock.patch.object(live_runner, "_post_empty", new_callable=mock.AsyncMock) as post:
            yield post

    async def test_register_sends_full_snapshot_and_keeps_assigned_ids(self, post_json, post_empty) -> None:
        apps = [
            LiveRunnerAppOptions(
                "example/repeated", "https://runner.example.com/first", id=" first ", version="app-v1",
                metadata='{"tier":"warm"}', proxy=True, capacity=2, gpu=LiveRunnerGPU(name="First GPU"),
                price_info=LiveRunnerPriceInfo(12, " USD ", " HOUR "),
            ),
            LiveRunnerAppOptions(
                "example/repeated", "https://runner.example.com/second", version="app-v2", mode="single-shot",
                price_info=LiveRunnerPriceInfo(3, "usd", "fixed"),
            ),
        ]
        post_json.side_effect = [
            _snapshot_response(o2r=None, orchestrator="https://orch.example.com/runner-base"),
            _snapshot_response(o2r=None, apps=[{"id": "first"}, {"id": "second"}, {"id": "draining"}]),
        ]
        with (
            mock.patch.object(live_runner, "distribution_version", return_value="2.3.4"),
            mock.patch.object(live_runner, "detect_process_gpu", return_value=LiveRunnerGPU(name="Detected")) as detect,
        ):
            reg = await register_runner("https://orch.example.com/api", secret="bootstrap", apps=apps)
            async with reg:
                assert reg.app_ids == ("first", "second")
                apps.clear()
                await reg._send_heartbeat()
                assert reg.app_ids == ("first", "second")

        detect.assert_called_once_with()
        first, second = post_json.await_args_list
        assert first.args == ("https://orch.example.com/api/runners/heartbeat", {
            "version": "2.3.4",
            "apps": [
                {
                    "id": "first", "app": "example/repeated", "version": "app-v1",
                    "runner_url": "https://runner.example.com/first", "mode": "persistent",
                    "status": "ready", "capacity": 2, "proxy": True, "session_ids": [],
                    "metadata": '{"tier":"warm"}', "gpu": {"name": "First GPU"},
                    "price_info": {"price": 12, "currency": "usd", "unit": "hour"},
                },
                {
                    "app": "example/repeated", "version": "app-v2",
                    "runner_url": "https://runner.example.com/second", "mode": "single-shot",
                    "status": "ready", "capacity": 1, "session_ids": [], "gpu": {"name": "Detected"},
                    "price_info": {"price": 3, "currency": "usd", "unit": "fixed"},
                },
            ],
        })
        assert first.kwargs["headers"] == {"Authorization": "bootstrap"}
        assert second.args == ("https://orch.example.com/runner-base/runners/heartbeat", {
            "runner_id": "owner", "version": "2.3.4",
            "apps": [first.args[1]["apps"][0], {**first.args[1]["apps"][1], "id": "second"}],
        })
        assert second.kwargs["headers"] == {"Authorization": "heartbeat-token"}
        post_empty.assert_awaited_once_with(
            "https://orch.example.com/runner-base/runners/owner/unregister",
            headers={"Authorization": "heartbeat-token"}, timeout=5.0,
        )

    @pytest.mark.parametrize(("ids", "scalar", "error"), [
        ([], {}, "at least one app"),
        (["invalid/id"], {}, "Invalid live runner app ID"),
        (["same", " same "], {}, "duplicate app IDs"),
        (["valid"], {"app": "scalar"}, "Configure app settings in apps"),
        (["valid"], {"price": 3}, "Configure app settings in apps"),
        (["valid"], {"gpu": LiveRunnerGPU()}, "Configure app settings in apps"),
    ])
    async def test_invalid_options_fail_before_gpu_detection_or_http(self, ids, scalar, error, post_json) -> None:
        with (
            mock.patch.object(live_runner, "detect_process_gpu") as detect,
            pytest.raises(ValueError, match=error),
        ):
            await register_runner(
                "https://orch.example.com", secret="bootstrap",
                apps=[LiveRunnerAppOptions("example/app", "https://runner.example.com", id=app_id) for app_id in ids],
                **scalar,
            )
        detect.assert_not_called()
        post_json.assert_not_called()

    @pytest.mark.parametrize(("response", "error"), [
        ({"apps": None}, "missing apps"),
        ({"apps": [{"id": "first"}]}, "missing apps"),
        ({"apps": [{"id": "first"}, {}]}, "invalid app ID"),
        ({"apps": [{"id": "first"}, {"id": "second"}, {"id": "second"}]}, "duplicate app IDs"),
        ({"apps": [{"id": "second"}, {"id": "first"}]}, "changed app ID"),
        ({"runner_id": "changed"}, "changed runner_id"),
    ])
    async def test_malformed_heartbeat_does_not_apply_partial_state(self, response, error, post_json) -> None:
        reg = _snapshot_registration(unregister_on_close=False)
        post_json.side_effect = [
            _snapshot_response(o2r=None),
            _snapshot_response(heartbeat_secret="changed", orchestrator="https://other.example.com",
                               heartbeat_interval="1ms", **response),
        ]
        with mock.patch.object(live_runner, "ChannelReader") as reader:
            async with await reg.start():
                with pytest.raises(LivepeerGatewayError, match=error):
                    await reg._send_heartbeat()
                assert reg.app_ids == ("first", "second")
                assert reg.runner_id == "owner"
                assert reg.orchestrator_url == "https://orch.example.com/api"
                assert reg.heartbeat_interval_s == 3600
                assert reg._heartbeat_secret == "heartbeat-token"
        reader.assert_not_called()

    async def test_events_and_cached_stop_tokens_are_app_scoped(self, post_json, post_empty) -> None:
        reserve, release = mock.Mock(), mock.Mock()
        reg = _snapshot_registration(
            unregister_on_close=False, on_session_reserve=reserve, on_session_release=release,
        )
        post_json.return_value = _snapshot_response(o2r=None)
        post_empty.side_effect = [LivepeerHTTPError(503, "url", "retry"), None]
        async with await reg.start():
            for app_id in ("second", "first", "unknown", ""):
                await reg._handle_o2r_message({
                    "event": "reserved", "app_id": app_id, "session": "shared/session", "session_token": app_id,
                })
            await reg._handle_o2r_message({"event": "reserved", "app_id": "first", "session": "later"})
            assert [call.args[0].app_id for call in reserve.call_args_list] == ["second", "first", "first"]
            assert reg.active_session_ids == ("shared/session", "later", "shared/session")
            assert reg.active_session_ids_for("first") == ("shared/session", "later")
            assert reg.active_session_ids_for("second") == ("shared/session",)

            with pytest.raises(LivepeerGatewayError, match="requires app_id"):
                await reg.stop_session("shared/session")
            with pytest.raises(LivepeerHTTPError):
                await reg.stop_session("shared/session", app_id="second")
            assert reg.active_session_ids_for("second") == ("shared/session",)
            await reg.stop_session("shared/session", app_id="second")
            assert post_empty.await_args_list == [mock.call(
                "https://orch.example.com/api/runner/second/session/shared%2Fsession/stop",
                headers={"Livepeer-Session-Token": "second"}, timeout=5.0,
            )] * 2
            assert reg.active_session_ids_for("second") == ()
            assert reg.active_session_ids_for("first") == ("shared/session", "later")
            for app_id in ("unknown", "first"):
                await reg._handle_o2r_message({"event": "released", "app_id": app_id, "session": "shared/session"})
            assert reg.active_session_ids == ("later",)
            assert release.call_args.args[0].app_id == "first"
            release.assert_called_once()

    async def test_session_operations_use_app_routes_and_control_headers(self, post_json) -> None:
        reg = _snapshot_registration()
        request = SimpleNamespace(headers={
            "Livepeer-Runner-Route": "second", "Livepeer-Session-Id": "sid/1", "Livepeer-Session-Token": "token",
        })
        channel = {"name": "data", "mime_type": "application/json"}
        post_json.side_effect = [
            {"channels": []}, {"channels": []}, {"proxy_id": "id", "url": "https://proxy.example.com"},
            {"channels": []},
        ]
        with mock.patch.object(live_runner, "request_json", return_value={"deleted": ["data"]}) as delete:
            await reg.create_trickle_channels(request, [channel], app_id="first")
            await live_runner.create_trickle_channels(
                request, [channel], orchestrator_url=reg.orchestrator_url, runner_id="legacy",
            )
            await reg.remove_trickle_channels("sid/1", ["data"], app_id="first", session_token="token")
            del request.headers["Livepeer-Session-Id"]
            request.headers["Livepeer-Session-Control"] = "https://callback.example.com/control"
            await reg.create_proxy(request)
            await live_runner.create_trickle_channels(
                "sid/1", [channel], orchestrator_url=reg.orchestrator_url, runner_id="legacy", session_token="token",
            )
            with pytest.raises(LivepeerGatewayError, match="requires app_id"):
                await reg.create_proxy("sid/1", session_token="token")

        assert [call.args[0] for call in post_json.await_args_list] == [
            "https://orch.example.com/api/runner/second/session/sid%2F1/channels",
            "https://orch.example.com/api/runner/second/session/sid%2F1/channels",
            "https://callback.example.com/control/proxy",
            "https://orch.example.com/api/runner/legacy/session/sid%2F1/channels",
        ]
        assert all(call.kwargs["headers"] == {"Livepeer-Session-Token": "token"} for call in post_json.await_args_list)
        delete.assert_awaited_once_with(
            "https://orch.example.com/api/runner/first/session/sid%2F1/channels",
            method="DELETE", payload={"channels": ["data"]}, headers={"Livepeer-Session-Token": "token"}, timeout=5.0,
        )

    async def test_replaced_readers_cannot_change_app_sessions_after_reconnect(self, post_json) -> None:
        _FakeO2RReader.instances = []
        events = []
        reg = _snapshot_registration(unregister_on_close=False, on_session_reserve=events.append)
        post_json.side_effect = [
            _snapshot_response("original"),
            _snapshot_response("replacement", heartbeat_secret=""),
            LivepeerHTTPError(401, "url", "expired"),
            _snapshot_response("replacement", heartbeat_secret="fresh-token"),
        ]
        with mock.patch.object(live_runner, "ChannelReader", _FakeO2RReader):
            async with await reg.start():
                original = _FakeO2RReader.instances[0]
                await original.on_event({"event": "reserved", "app_id": "first", "session": "before"})
                original._next_seq = 10
                await reg._send_heartbeat()
                replacement = _FakeO2RReader.instances[1]
                assert replacement.start_seq == 0
                await original.on_event({"event": "reserved", "app_id": "first", "session": "stale"})
                await replacement.on_event({"event": "reserved", "app_id": "second", "session": "after"})
                assert reg.active_session_ids == ("before", "after")
                replacement._next_seq = 4
                await reg._send_heartbeat()
                reconnected = _FakeO2RReader.instances[2]
                assert reconnected.events_url == replacement.events_url
                assert reconnected.start_seq == 0
                assert reg.active_session_ids == ()
                await replacement.on_event({"event": "reserved", "app_id": "first", "session": "stale"})
                await reconnected.on_event({"event": "reserved", "app_id": "second", "session": "fresh"})
                assert reg.active_session_ids == ("fresh",)
                assert [(event.app_id, event.session_id) for event in events] == [
                    ("first", "before"), ("second", "after"), ("second", "fresh"),
                ]

        retry = post_json.await_args_list[-1]
        assert retry.kwargs["headers"] == {"Authorization": "bootstrap"}
        assert [app["id"] for app in retry.args[1]["apps"]] == ["first", "second"]
        assert [app["session_ids"] for app in retry.args[1]["apps"]] == [["before"], ["after"]]

    async def test_snapshot_reader_finishes_callback_before_resuming_same_channel(self, post_json) -> None:
        entered, finish = asyncio.Event(), asyncio.Event()

        async def on_reserve(event):
            entered.set()
            await finish.wait()

        segment = mock.Mock()
        segment.seq.return_value = 23
        segment.close = mock.AsyncMock()
        segment.make_reader.return_value.read = mock.AsyncMock(side_effect=[
            b'{"event":"reserved","app_id":"first","session":"running"}', b"",
        ])
        subscriber = mock.MagicMock(_closing=False, _errored=False, _pending_get=None)
        subscriber.__aenter__.return_value = subscriber
        subscriber.next = mock.AsyncMock(side_effect=[segment, None])
        replacement = mock.MagicMock()
        replacement.__aenter__.return_value = replacement
        replacement.next = mock.AsyncMock(return_value=None)
        reg = _snapshot_registration(unregister_on_close=False, on_session_reserve=on_reserve)
        post_json.return_value = _snapshot_response()
        with mock.patch(
            "livepeer_gateway.channel_reader.TrickleSubscriber", side_effect=[subscriber, replacement],
        ) as subscribe:
            async with await reg.start():
                await asyncio.wait_for(entered.wait(), timeout=1)
                reader = reg._o2r_reader
                assert reader is not None
                callback = reader.callback_task()
                assert callback is not None
                subscriber._errored = True
                await reg._send_heartbeat()
                assert reg._o2r_reader is reader and not callback.cancelling()

                finish.set()
                await asyncio.wait_for(callback, timeout=1)
                await reg._send_heartbeat()
                restarted_reader = reg._o2r_reader
                assert restarted_reader is not None and restarted_reader is not reader
                await restarted_reader.wait_callback(timeout=1)
                assert subscribe.call_args.kwargs["start_seq"] == 24

    @pytest.mark.parametrize(
        ("snapshot", "fail"), [(True, False), (True, True), (False, True)],
        ids=["snapshot-registered", "snapshot-response-lost", "scalar-response-lost"],
    )
    async def test_concurrent_start_and_close_register_at_most_once(self, snapshot, fail, post_json, post_empty) -> None:
        posted, release = asyncio.Event(), asyncio.Event()
        reg = _snapshot_registration() if snapshot else _registration(runner_id="owner")

        async def heartbeat(*args, **kwargs):
            posted.set()
            await release.wait()
            if fail:
                raise TimeoutError("heartbeat response lost")
            return _snapshot_response(o2r=None)

        post_json.side_effect = heartbeat
        first = asyncio.create_task(reg.start())
        await asyncio.wait_for(posted.wait(), timeout=1)
        second = asyncio.create_task(reg.start())
        close = asyncio.create_task(reg.close())
        await asyncio.sleep(0)
        assert not close.done()
        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, second, close, return_exceptions=True), timeout=1)
        await reg.close()
        post_json.assert_awaited_once()
        if fail:
            assert isinstance(results[0], TimeoutError)
            assert isinstance(results[1], LivepeerGatewayError) and "registration is closed" in str(results[1])
            assert results[2] is None
            post_empty.assert_not_awaited()
        else:
            assert results == [reg, reg, None]
            post_empty.assert_awaited_once()

    async def test_close_cancels_a_stalled_periodic_heartbeat(self, post_json, post_empty) -> None:
        post_started, post_cancelled = asyncio.Event(), asyncio.Event()
        reg = _snapshot_registration(timeout=0, heartbeat_interval_s=0.001)

        async def heartbeat(url, payload, *, headers, timeout):
            if headers["Authorization"] == "bootstrap":
                return _snapshot_response(o2r=None)
            post_started.set()
            try:
                await asyncio.Future()
            finally:
                post_cancelled.set()

        post_json.side_effect = heartbeat
        await reg.start()
        await asyncio.wait_for(post_started.wait(), timeout=1)
        await asyncio.wait_for(reg.close(), timeout=1)
        assert post_cancelled.is_set()
        post_empty.assert_awaited_once_with(
            "https://orch.example.com/api/runners/owner/unregister",
            headers={"Authorization": "heartbeat-token"}, timeout=0,
        )

    async def test_start_cannot_overtake_a_close_already_in_progress(self, post_json, post_empty) -> None:
        post_json.return_value = _snapshot_response(o2r=None)
        reg = _snapshot_registration()
        close = asyncio.create_task(reg.close())
        await asyncio.sleep(0)
        try:
            with pytest.raises(LivepeerGatewayError, match="registration is closed"):
                await reg.start()
        finally:
            await asyncio.wait_for(close, timeout=1)
        post_json.assert_not_awaited()
        post_empty.assert_not_awaited()

    @pytest.mark.parametrize("pause_at_o2r", [True, False], ids=["o2r", "unregister"])
    async def test_close_finishes_shared_cleanup_after_a_caller_is_cancelled(
        self, pause_at_o2r, post_json, post_empty,
    ) -> None:
        paused, finish = asyncio.Event(), asyncio.Event()

        async def pause():
            paused.set()
            await finish.wait()

        class Reader(_FakeO2RReader):
            async def close(self, **kwargs):
                await super().close(**kwargs)
                if pause_at_o2r:
                    await pause()

        post_json.return_value = _snapshot_response()

        async def unregister(*args, **kwargs):
            if not pause_at_o2r:
                await pause()

        post_empty.side_effect = unregister
        with mock.patch.object(live_runner, "ChannelReader", Reader):
            reg = await _snapshot_registration().start()
            first = asyncio.create_task(reg.close())
            await asyncio.wait_for(paused.wait(), timeout=1)
            second = asyncio.create_task(reg.close())
            first.cancel()
            try:
                with pytest.raises(asyncio.CancelledError):
                    await first
                assert not second.done()
            finally:
                finish.set()
                await asyncio.wait_for(second, timeout=1)
            await reg.close()
        post_empty.assert_awaited_once()

    @pytest.mark.parametrize("close_from_callback", [True, False], ids=["initiates", "reenters"])
    async def test_o2r_callback_can_close_without_waiting_for_itself(
        self, close_from_callback, post_json, post_empty,
    ) -> None:
        entered, returned = asyncio.Event(), asyncio.Event()

        async def on_reserve(event):
            entered.set()
            if not close_from_callback:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.Future()
            await reg.close()
            returned.set()

        async def receive_events(self, **kwargs):
            yield {"event": "reserved", "app_id": "first", "session": "one"}
            await asyncio.Future()

        post_json.return_value = _snapshot_response()
        with mock.patch.object(live_runner.ChannelReader, "__call__", receive_events):
            reg = await _snapshot_registration(on_session_reserve=on_reserve).start()
            reader = reg._o2r_reader
            assert reader is not None
            await asyncio.wait_for(entered.wait(), timeout=1)
            if not close_from_callback:
                await asyncio.wait_for(reg.close(), timeout=1)
            await asyncio.wait_for(returned.wait(), timeout=1)
            with pytest.raises(asyncio.CancelledError):
                await reader.wait_callback(timeout=1)
        post_empty.assert_awaited_once()


class TestLiveRunnerGPU:
    def test_pynvml_detects_process_gpu(self) -> None:
        fake = SimpleNamespace()
        handle0 = object()
        handle1 = object()
        proc = SimpleNamespace(pid=os.getpid())
        mem = SimpleNamespace(total=16 * 1024 * 1024)
        fake.nvmlInit = mock.Mock()
        fake.nvmlShutdown = mock.Mock()
        fake.nvmlDeviceGetCount = mock.Mock(return_value=2)
        fake.nvmlDeviceGetHandleByIndex = mock.Mock(
            side_effect=[handle0, handle1, handle1]
        )
        fake.nvmlDeviceGetComputeRunningProcesses_v2 = mock.Mock(
            side_effect=[[], [proc]]
        )
        fake.nvmlDeviceGetUUID = mock.Mock(return_value=b"GPU-uuid")
        fake.nvmlDeviceGetName = mock.Mock(return_value=b"NVIDIA Test")
        fake.nvmlDeviceGetMemoryInfo = mock.Mock(return_value=mem)

        with mock.patch.dict(sys.modules, {"pynvml": fake}):
            gpu = live_runner._detect_gpu_pynvml()

        assert gpu == LiveRunnerGPU(id="GPU-uuid", name="NVIDIA Test", vram_mb=16)

    def test_torch_detects_current_device(self) -> None:
        cuda = SimpleNamespace(
            is_available=mock.Mock(return_value=True),
            current_device=mock.Mock(return_value=1),
            get_device_properties=mock.Mock(
                return_value=SimpleNamespace(
                    name="Torch GPU", total_memory=32 * 1024 * 1024
                )
            ),
            get_device_name=mock.Mock(return_value="unused"),
        )
        torch = SimpleNamespace(cuda=cuda)

        with mock.patch.dict(sys.modules, {"torch": torch}):
            gpu = live_runner._detect_gpu_torch()

        assert gpu == LiveRunnerGPU(id="1", name="Torch GPU", vram_mb=32)
