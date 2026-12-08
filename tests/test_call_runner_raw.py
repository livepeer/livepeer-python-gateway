"""Tests for non-JSON (raw byte) responses in call_runner.

Single-document JSON responses (``application/json`` or an RFC 6839 ``+json``
suffix) keep today's behavior: parsed into ``result.data``, strict about being an
object. Anything else — binary, or a multi-document format like ndjson — returns
the body unparsed in ``result.content`` with ``result.content_type`` set.
"""

from __future__ import annotations

import asyncio

import pytest
from aiohttp import web

from livepeer_gateway import remote_signer
from livepeer_gateway.errors import LivepeerGatewayError, LivepeerHTTPError
from livepeer_gateway.http import request_json
from livepeer_gateway.live_runner import LiveRunnerSession, call_runner, stop_runner_session
from livepeer_gateway.remote_signer import LivePaymentChallenge, LivePaymentSession

FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-bytes" * 100


def _run(app: web.Application, scenario):
    """Serve `app` on an ephemeral port and run `scenario(base_url)`."""

    async def main():
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            return await scenario(f"http://127.0.0.1:{port}")
        finally:
            await runner.cleanup()

    return asyncio.run(main())


def test_json_response_unchanged():
    async def handler(request):
        if request.query.get("status") == "304":
            return web.Response(status=304)
        if request.path == "/stop":
            raise web.HTTPTemporaryRedirect("/call")
        return web.json_response({"message": "hello", "session_id": " s1 "})

    app = web.Application()
    app.router.add_post("/call", handler)
    app.router.add_post("/stop", handler)

    async def scenario(base):
        checked = []
        runner_url = f"{base}/call?status=304"
        with pytest.raises(LivepeerHTTPError) as runner_error:
            await call_runner(runner_url, payload={"x": 1}, stream=True, validate_url=checked.append)
        assert runner_error.value.status_code == 304
        with pytest.raises(LivepeerHTTPError) as stop_error:
            await stop_runner_session(LiveRunnerSession("session", "", base, base), validate_url=checked.append)
        assert stop_error.value.status_code == 307
        assert checked == [runner_url, f"{base}/stop"]
        return await call_runner(f"{base}/stop", payload={"x": 1})

    result = _run(app, scenario)
    assert result.data == {"message": "hello", "session_id": " s1 "}
    assert result.session_id == "s1"
    assert result.content is None
    assert result.content_type == "application/json"


@pytest.mark.parametrize("operation, endpoints", [
    ("payment", ["/payment"]),
    ("refresh", ["/sign-orchestrator-info", "/refresh-payment"]),
    ("refuse-in-loop", []),
    ("refuse-directly", []),
])
def test_payment_destination_policy(operation, endpoints, monkeypatch):
    seen = []

    async def handler(request):
        seen.append(request.path)
        if request.path == "/generate-live-payment":
            if operation != "payment" and "state" in await request.json():
                return web.Response(status=480)
            return web.json_response({"payment": "ticket", "segCreds": "segment", "state": {}})
        if request.path == "/sign-orchestrator-info":
            return web.json_response({"address": "payer", "signature": "sig"})
        raise web.HTTPTemporaryRedirect("/unexpected")

    app = web.Application()
    app.router.add_post("/{path:.*}", handler)
    monkeypatch.setattr(remote_signer, "PAYMENT_INTERVAL_S", 0)
    refusal = PermissionError("refresh URL refused")

    async def scenario(base):
        def validate(url):
            if operation.startswith("refuse-") and url == f"{base}/refresh-payment":
                raise refusal

        session = LivePaymentSession(
            base, type="live", challenge=LivePaymentChallenge("params", "session", f"{base}/payment"),
            validate_url=validate,
        )
        await session.get_payment()
        if operation == "refuse-directly":
            with pytest.raises(PermissionError) as error:
                await session.get_payment()
            assert error.value is refusal
        else:
            assert not await asyncio.wait_for(session.run_payments(), 1)
        assert seen == ["/generate-live-payment"] * 2 + endpoints

    _run(app, scenario)


def test_binary_response_returns_raw():
    async def handler(request):
        return web.Response(body=FAKE_JPEG, content_type="image/jpeg")

    app = web.Application()
    app.router.add_post("/img", handler)

    async def scenario(base):
        return await call_runner(f"{base}/img", payload={"prompt": "x"})

    result = _run(app, scenario)
    assert result.content == FAKE_JPEG
    assert result.content_type == "image/jpeg"
    assert result.data == {}


def test_streaming_response_returns_raw():
    body = b'{"ok":true}'

    async def handler(request):
        return web.Response(body=body, content_type="application/json")

    app = web.Application()
    app.router.add_post("/call", handler)

    async def scenario(base):
        async with await call_runner(f"{base}/call", stream=True) as result:
            return b"".join([chunk async for chunk in result.aiter_bytes()])

    assert _run(app, scenario) == body


def test_json_suffix_content_type_is_parsed():
    """RFC 6839 ``+json`` types are single JSON documents, so they parse."""

    async def handler(request):
        return web.Response(
            text='{"message": "hello"}', content_type="application/vnd.acme.v1+json"
        )

    app = web.Application()
    app.router.add_post("/vnd", handler)

    async def scenario(base):
        return await call_runner(f"{base}/vnd", payload={})

    result = _run(app, scenario)
    assert result.data == {"message": "hello"}
    assert result.content is None
    assert result.content_type == "application/vnd.acme.v1+json"


def test_ndjson_returns_raw():
    """Multi-document formats json.loads can't parse come back as bytes."""

    body = b'{"token": "Hello"}\n{"token": " world"}\n'

    async def handler(request):
        return web.Response(body=body, content_type="application/x-ndjson")

    app = web.Application()
    app.router.add_post("/ndjson", handler)

    async def scenario(base):
        return await call_runner(f"{base}/ndjson", payload={})

    result = _run(app, scenario)
    assert result.content == body
    assert result.content_type == "application/x-ndjson"
    assert result.data == {}


def test_invalid_json_with_json_content_type_raises():
    async def handler(request):
        return web.Response(text="not json", content_type="application/json")

    app = web.Application()
    app.router.add_post("/bad", handler)

    async def scenario(base):
        return await call_runner(f"{base}/bad", payload={})

    with pytest.raises(LivepeerGatewayError, match="did not return valid JSON") as excinfo:
        _run(app, scenario)
    # The content type is in the message: it is what routed us into parsing.
    assert "content_type=application/json" in str(excinfo.value)


def test_invalid_json_encoding_raises_gateway_error():
    async def handler(request):
        return web.Response(
            body=b'{"message": "\xff"}',
            content_type="application/json",
        )

    app = web.Application()
    app.router.add_route("*", "/bad-encoding", handler)

    async def scenario(base):
        errors = []
        for request in (
            request_json(f"{base}/bad-encoding"),
            call_runner(f"{base}/bad-encoding", payload={}),
        ):
            try:
                await request
            except Exception as exc:
                errors.append(exc)
        return errors

    errors = _run(app, scenario)
    assert len(errors) == 2
    assert all(isinstance(error, LivepeerGatewayError) for error in errors)
    assert all("did not return valid JSON" in str(error) for error in errors)


def test_json_array_still_rejected():
    async def handler(request):
        return web.json_response([1, 2, 3])

    app = web.Application()
    app.router.add_post("/arr", handler)

    async def scenario(base):
        return await call_runner(f"{base}/arr", payload={})

    with pytest.raises(LivepeerGatewayError, match="expected JSON object"):
        _run(app, scenario)


def test_http_error_still_raises_with_binary_endpoint():
    async def handler(request):
        return web.Response(status=404, text="nope")

    app = web.Application()
    app.router.add_post("/missing", handler)

    async def scenario(base):
        return await call_runner(f"{base}/missing", payload={})

    with pytest.raises(LivepeerHTTPError):
        _run(app, scenario)
