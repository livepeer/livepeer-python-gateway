from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from .async_cache import async_lru_cache
from .errors import (
    LivepeerGatewayError,
    LivepeerHTTPError,
    PaymentError,
    SignerRefreshRequired,
    SkipPaymentCycle,
)
_LOG = logging.getLogger(__name__)

# Must stay under the signer's opening payment of 10 seconds.
PAYMENT_INTERVAL_S = 3.0

@dataclass(frozen=True)
class GetPaymentResponse:
    payment: str
    seg_creds: str | None = None


@dataclass(frozen=True)
class LivePaymentChallenge:
    """The complete payment contract returned by a live-runner 402."""

    payment_params: str
    manifest_id: str
    payment_url: str


@dataclass(frozen=True)
class SignerMaterial:
    """Broadcaster address, signature, and optional opaque metadata from the signer."""
    address: str | None
    sig: str | None
    metadata: str | None = None


@dataclass
class RemoteSignerError(LivepeerGatewayError):
    signer_url: str
    message: str
    cause: BaseException | None = None

    def __str__(self) -> str:
        return f"Remote signer error: {self.message} (url={self.signer_url})"


def _freeze_headers(
    headers: dict[str, str] | None,
) -> frozenset[tuple[str, str]] | None:
    """Convert a headers dict to a hashable cache key."""
    if headers is None:
        return None
    return frozenset(headers.items())


def _signer_material_from_json(
    data: dict[str, Any],
    signer_url: str,
) -> SignerMaterial:
    if "address" not in data or "signature" not in data:
        raise RemoteSignerError(
            signer_url,
            f"Remote signer JSON must contain 'address' and 'signature': {data!r}",
            cause=None,
        ) from None

    address = data["address"]
    sig = data["signature"]
    if not isinstance(address, str) or not address:
        raise RemoteSignerError(
            signer_url,
            f"Remote signer 'address' must be a non-empty string: {address!r}",
            cause=None,
        ) from None
    if not isinstance(sig, str) or not sig:
        raise RemoteSignerError(
            signer_url,
            f"Remote signer 'signature' must be a non-empty string: {sig!r}",
            cause=None,
        ) from None

    metadata = data.get("metadata")
    # HTTP headers disallow ASCII controls other than tabs, and UTF-8 cannot encode surrogates.
    if not isinstance(metadata, str) or re.search(r"[\x00-\x08\x0a-\x1f\x7f\ud800-\udfff]", metadata):
        metadata = None
    return SignerMaterial(address=address, sig=sig, metadata=metadata)


@async_lru_cache(maxsize=128)
async def get_signer_info(
    signer_url: str,
    # frozenset instead of dict because cache keys require hashable arguments.
    _signer_headers: frozenset[tuple[str, str]] | None = None,
) -> SignerMaterial:
    """Fetch and cache the signer identity used for Live Runner payments."""
    from .http import _http_origin, post_json

    if not signer_url:
        return SignerMaterial(address=None, sig=None)

    url = f"{_http_origin(signer_url)}/sign-orchestrator-info"
    headers = dict(_signer_headers) if _signer_headers else None
    data = await post_json(url, {}, headers=headers, timeout=5.0)
    return _signer_material_from_json(data, url)


class _PaymentDestinationRefused(LivepeerGatewayError):
    """Internal marker for a validator exception during payment refresh."""


class LivePaymentSession:
    def __init__(
        self,
        signer_url: str | None,
        *,
        signer_headers: dict[str, str] | None = None,
        type: str,
        challenge: LivePaymentChallenge,
        app: str | None = None,
        max_price: dict[str, Any] | None = None,
        max_refresh_retries: int = 3,
        validate_url: Callable[[str], None] | None = None,
    ) -> None:
        if validate_url is not None:
            validate_url(challenge.payment_url)
        self._signer_url = signer_url
        self._signer_headers = _freeze_headers(signer_headers)
        self._type = type
        self._challenge = challenge
        self._app = app
        self._max_price = dict(max_price) if max_price is not None else None
        self._max_refresh_retries = max(0, int(max_refresh_retries))
        self._state: dict[str, Any] | None = None
        self._validate_url = validate_url
        self._redirect_options = {"refuse_redirects": True} if validate_url is not None else {}

    @property
    def manifest_id(self) -> str:
        """The manifest ID of the payment challenge for this session."""
        return self._challenge.manifest_id

    async def get_payment(self) -> GetPaymentResponse:
        try:
            return await self._get_payment()
        except _PaymentDestinationRefused as exc:
            reason = exc.__cause__
        assert reason is not None
        raise reason

    async def _get_payment(self) -> GetPaymentResponse:
        if not self._signer_url:
            return GetPaymentResponse(payment="", seg_creds=None)

        attempts = 0
        while True:
            try:
                return await self._payment_request()
            except SignerRefreshRequired as e:
                if attempts >= self._max_refresh_retries:
                    raise PaymentError(
                        f"Signer refresh required after {attempts} retries: {e}"
                    ) from e
                if self._state is None:
                    raise
                await self._refresh_payment_params()
                attempts += 1

    async def send_payment(self) -> None:
        """Generate a payment and POST it to the challenge's endpoint.

        Raises LivepeerHTTPError on error responses so callers can branch on
        the status code, and SkipPaymentCycle when the signer gates the cycle.
        """
        await self._send_payment(self.get_payment)

    async def _send_payment(self, get_payment: Callable[[], Awaitable[GetPaymentResponse]]) -> None:
        if not self._signer_url:
            return

        from .http import _post_empty

        payment = await get_payment()
        headers = {
            "Livepeer-Payment": payment.payment,
            "Livepeer-Segment": payment.seg_creds,
        }
        await _post_empty(
            self._challenge.payment_url, headers=headers, timeout=5.0, **self._redirect_options,
        )

    async def run_payments(self) -> bool:
        """Keep a metered session funded until cancelled or the session ends.

        Cancel the task to stop; the first payment waits one interval, since
        the caller pays upfront. Returns True if the orchestrator reports that
        the challenge's session-scoped endpoint is gone.
        """
        while True:
            await asyncio.sleep(PAYMENT_INTERVAL_S)
            try:
                if self._validate_url is None:
                    await self.send_payment()
                else:
                    await self._send_payment(self._get_payment)
            except SkipPaymentCycle as e:
                _LOG.debug("Payment loop skipped cycle: %s", e)
            except _PaymentDestinationRefused as e:
                _LOG.info("Payment loop stopping: %s", e)
                return False
            except LivepeerHTTPError as e:
                if self._validate_url is not None and 300 <= e.status_code < 400:
                    _LOG.info("Payment loop stopping after HTTP redirect (%d)", e.status_code)
                    return False
                # A 4xx will not change on a retry (404 gone, 409 fixed price,
                # 403 mismatch), so stop rather than mint tickets nobody will
                # honour. 408 and 429 are the two that do ask to be retried.
                if 400 <= e.status_code < 500 and e.status_code not in (408, 429):
                    _LOG.info("Payment loop stopping (HTTP %d): %s", e.status_code, e)
                    return e.status_code == 404
                _LOG.warning("Payment failed; retrying next cycle: %s", e)
            except Exception as e:
                _LOG.warning("Payment failed; retrying next cycle: %s", e)

    async def _payment_request(self) -> GetPaymentResponse:
        from .http import _http_origin, post_json

        url = f"{_http_origin(self._signer_url)}/generate-live-payment"
        payload: dict[str, Any] = {
            "orchestrator": self._challenge.payment_params,
            "type": self._type,
            "ManifestID": self._challenge.manifest_id,
        }
        if self._app:
            payload["app"] = self._app
        if self._max_price is not None:
            payload["maxPrice"] = dict(self._max_price)
        if self._state is not None:
            payload["state"] = self._state

        headers = dict(self._signer_headers) if self._signer_headers else None
        data = await post_json(url, payload, headers=headers)
        payment = data.get("payment")
        if not isinstance(payment, str) or not payment:
            raise PaymentError(
                f"GetPayment error: missing/invalid 'payment' in response (url={url})"
            )

        seg_creds = data.get("segCreds")
        if not isinstance(seg_creds, str) or not seg_creds:
            raise PaymentError(
                f"GetPayment error: invalid 'segCreds' in response (url={url})"
            )

        state = data.get("state")
        if not isinstance(state, dict):
            raise PaymentError(
                f"Remote signer response missing 'state' object (url={url})"
            )

        self._state = state
        return GetPaymentResponse(payment=payment, seg_creds=seg_creds)

    async def _refresh_payment_params(self) -> None:
        from .http import _http_origin, post_json

        url = f"{_http_origin(self._challenge.payment_url)}/refresh-payment"
        if self._validate_url is not None:
            try:
                self._validate_url(url)
            except Exception as e:
                raise _PaymentDestinationRefused("Payment refresh destination was refused") from e
        signer = await get_signer_info(self._signer_url or "", self._signer_headers)
        if not signer.address:
            raise PaymentError("Cannot refresh payment without signer address")
        data = await post_json(
            url,
            {
                "sender": signer.address,
                "manifest_id": self._challenge.manifest_id,
            },
            **self._redirect_options,
        )
        payment_params = data.get("payment_params")
        if not isinstance(payment_params, str) or not payment_params:
            raise PaymentError(
                f"RefreshPayment error: missing/invalid 'payment_params' in response (url={url})"
            )
        # Refresh rotates the embedded payment material. The initial scoped
        # endpoint remains authoritative for the lifetime of this session.
        self._challenge = replace(
            self._challenge,
            payment_params=payment_params,
        )
