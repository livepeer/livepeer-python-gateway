import asyncio
from collections.abc import AsyncIterator

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from yarl import URL

from livepeer_gateway import LiveRunnerInstance, LiveRunnerPriceInfo, LiveRunnerSession, call_runner, remote_signer
from livepeer_gateway.errors import LivepeerGatewayError, LivepeerHTTPError
from livepeer_gateway.live_runner import stop_runner_session
from livepeer_gateway.remote_signer import LivePaymentChallenge, LivePaymentSession


@pytest.fixture
async def runner_server() -> AsyncIterator[tuple[str, list[str]]]:
    seen: list[str] = []

    async def handle(request: web.Request) -> web.Response:
        seen.append(request.path)
        if request.path == "/sign-orchestrator-info":
            return web.json_response({"address": "payer", "signature": "sig"})
        if request.path == "/generate-live-payment":
            if request.headers.get("X-Test-Refresh") and "state" in await request.json():
                return web.Response(status=480)
            return web.json_response({"payment": "ticket", "segCreds": "creds", "state": {}})
        if request.path == "/unchanged":
            return web.Response(status=304)
        if request.path in ("/payment", "/refresh-payment") or request.path.startswith("/redirect") or (
            request.path == "/paid" and request.headers.get("Livepeer-Payment")
        ):
            raise web.HTTPTemporaryRedirect("/destination", text="redirect diagnostic")
        if request.path in ("/paid", "/off-origin", "/rechallenge"):
            off_origin = request.path == "/off-origin" or request.headers.get("Livepeer-Payment")
            base = "https://other.invalid" if off_origin else str(request.url.origin())
            return web.json_response({
                "payment_params": "params",
                "manifest_id": "session",
                "payment_url": base + "/payment",
            }, status=402)
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/{path:.*}", handle)
    async with TestServer(app) as server:
        yield str(server.make_url("/")).rstrip("/"), seen


def _validator(base: str):
    def validate(url: str) -> None:
        if URL(url).origin() != URL(base):
            raise LivepeerGatewayError("destination refused")
    return validate


@pytest.mark.parametrize("stream", [False, True])
async def test_opt_in_refuses_runner_redirect(runner_server, stream):
    base, seen = runner_server
    with pytest.raises(LivepeerHTTPError) as error:
        await call_runner(base + "/redirect", stream=stream, validate_url=_validator(base))
    assert error.value.status_code == 307
    assert seen == ["/redirect"]


async def test_default_redirect_behavior_remains(runner_server):
    base, seen = runner_server
    assert (await call_runner(base + "/redirect")).data == {"ok": True}
    assert seen == ["/redirect", "/destination"]


async def test_runner_refusal_precedes_signer_lookup(runner_server):
    base, seen = runner_server
    with pytest.raises(ValueError, match="refresh destination refused"):
        await call_runner(base + "/runner", signer_url=base, validate_url=_payment_only(base))
    assert seen == []


async def test_policy_applies_before_payment_and_to_paid_retry(runner_server):
    base, seen = runner_server
    validate = _validator(base)
    with pytest.raises(LivepeerGatewayError, match="destination refused"):
        await call_runner(base + "/off-origin", signer_url=base, validate_url=validate)
    assert "/generate-live-payment" not in seen

    with pytest.raises(LivepeerHTTPError) as error:
        await call_runner(
            base + "/paid", signer_url=base, payment_unit="fixed", validate_url=validate,
        )
    assert error.value.status_code == 307
    assert seen[-3:] == ["/paid", "/generate-live-payment", "/paid"]


async def test_stop_validates_destination_and_refuses_redirect(runner_server):
    base, seen = runner_server
    session = LiveRunnerSession("session", "", base, "https://other.invalid")
    with pytest.raises(LivepeerGatewayError, match="destination refused"):
        await stop_runner_session(session, validate_url=_validator(base))
    assert seen == []

    session.control_url = base + "/redirect"
    with pytest.raises(LivepeerHTTPError) as error:
        await stop_runner_session(session, validate_url=_validator(base))
    assert error.value.status_code == 307
    assert seen == ["/redirect/stop"]

    session.control_url = base + "/session"
    await stop_runner_session(session, validate_url=_validator(base))
    assert seen[-1] == "/session/stop"
    assert session.released


async def test_unused_final_challenge_preserves_exhaustion(runner_server):
    base, seen = runner_server
    with pytest.raises(LivepeerGatewayError, match="exhausted payment challenge retries"):
        await call_runner(
            base + "/rechallenge", signer_url=base, payment_unit="fixed",
            max_payment_challenge_retries=0, validate_url=_validator(base),
        )
    assert seen.count("/generate-live-payment") == 1


async def test_redirect_ends_metered_funding(runner_server, monkeypatch):
    base, seen = runner_server
    monkeypatch.setattr(remote_signer, "PAYMENT_INTERVAL_S", 0)
    payment = LivePaymentSession(
        base, type="live", challenge=LivePaymentChallenge("params", "session", base + "/payment"),
        validate_url=_validator(base),
    )
    assert not await asyncio.wait_for(payment.run_payments(), 1)
    assert seen == ["/generate-live-payment", "/payment"]


def _refreshing_payment(base, validate_url):
    return LivePaymentSession(
        base, type="live", challenge=LivePaymentChallenge("params", "session", base + "/payment"),
        signer_headers={"X-Test-Refresh": "1"}, validate_url=validate_url,
    )


def _payment_only(base):
    def validate(url):
        if url != base + "/payment":
            raise ValueError("refresh destination refused") from RuntimeError("policy detail")
    return validate


async def test_direct_refresh_preserves_validator_error(runner_server):
    base, seen = runner_server
    payment = _refreshing_payment(base, _payment_only(base))
    await payment.get_payment()
    with pytest.raises(ValueError, match="refresh destination refused") as error:
        await payment.send_payment()
    assert str(error.value.__cause__) == "policy detail"
    assert seen == ["/generate-live-payment"] * 2


@pytest.mark.parametrize("refuse_url", [True, False])
async def test_refresh_refusals_end_metered_funding(runner_server, monkeypatch, refuse_url):
    base, seen = runner_server
    monkeypatch.setattr(remote_signer, "PAYMENT_INTERVAL_S", 0)
    validate = _payment_only(base) if refuse_url else _validator(base)
    payment = _refreshing_payment(base, validate)
    await payment.get_payment()
    assert not await asyncio.wait_for(payment.run_payments(), 1)
    expected = ["/generate-live-payment"] * 2
    if not refuse_url:
        expected += ["/sign-orchestrator-info", "/refresh-payment"]
    assert seen == expected


async def _upload():
    yield b"test stream"


@pytest.mark.parametrize("guarded", [True, False])
async def test_streamed_upload_redirect_preserves_legacy_diagnostic(runner_server, guarded):
    base, seen = runner_server
    with pytest.raises(LivepeerHTTPError) as error:
        await call_runner(
            base + "/redirect", payload=_upload(),
            validate_url=_validator(base) if guarded else None,
        )
    assert error.value.status_code == 307
    assert error.value.body == ("" if guarded else "redirect diagnostic")
    assert seen == ["/redirect"]


async def test_non_redirect_3xx_with_and_without_policy(runner_server):
    base, _ = runner_server
    assert (await call_runner(base + "/unchanged", payload=_upload())).data == {}
    with pytest.raises(LivepeerHTTPError) as error:
        await call_runner(base + "/unchanged", payload=_upload(), validate_url=_validator(base))
    assert error.value.status_code == 304


async def test_guarded_onchain_probe_refuses_redirect_before_reading_upload(runner_server):
    base, seen = runner_server
    url = base + "/redirect"
    runner = LiveRunnerInstance(
        url=url, orchestrator_url=base, runner_id="runner", app="test", mode="single-shot", raw={},
        price_info=LiveRunnerPriceInfo(price=1, currency="usd", unit="fixed"),
    )

    async def body():
        pytest.fail("the empty payment probe read the upload")
        yield b"unreachable"

    with pytest.raises(LivepeerHTTPError) as error:
        await call_runner(
            runner=runner, payload=body(), signer_url=base, validate_url=_validator(base),
        )
    assert error.value.status_code == 307
    assert error.value.body == ""
    assert seen == ["/sign-orchestrator-info", "/redirect"]
