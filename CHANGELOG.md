# Changelog

All notable changes to this project will be documented in this file. The
format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `register_apps()` registers many Live Runner apps through as few runners as
  possible: each runner heartbeat carries an `apps` list (livepeer/node v1.0.7+)
  sized under the node's 1 MiB control-body limit and its per-runner app limit
  (512 by default; 1,024 on node v1.0.12+). Heartbeats send an increasing `seq`
  with the runner credential, resend above the node's `seq` on a conflict, and
  register again when the node no longer knows the runner.
- `LiveRunnerAppGroup.close()` and `add_signal_handlers()` unregister every
  runner; with `state_path`, the next start unregisters runners a crashed
  process left behind, so a restart is not refused "app capacity reached"
  while the old apps wait for the heartbeat TTL.
- `LiveRunnerAppsUnsupported` when the orchestrator is older than node v1.0.7.
  Apps the node would refuse are refused locally (`ValueError`), because node
  v1.0.7+ answers an invalid app with the same message an older node gives.
- The state file is locked for the group's life; a second process on the same
  file runs without it instead of unregistering the first one's runners.

## [1.1.0] - 2026-12-10

### Added

- `LiveRunnerRegistration.stop_session()` to stop reserved sessions
- `LiveRunnerSessionEvent.session_token` field for session management
- `call_runner(on_payment_session=...)` callback for each new payment session
- `LivePaymentSession.manifest_id` for payment attribution
- Flexible request body types on call_runner and selectors.
- Optional `validate_url` callbacks for runner calls and session stops to
  enforce destination policies and reject redirects on guarded requests.

### Changed

- `discover_orchestrators` is now asynchronous and must be awaited, including
  when given explicit orchestrator addresses.
- Single-shot on-chain runner calls obtain a payment challenge before reading
  streaming request bodies.

### Fixed

- Refresh the orchestrator-to-runner (O2R) reader after Live Runner
  re-registration so sessions can resume receiving events.

### Removed

- The unused `label` option from `register_runner` and `LiveRunnerRegistration`.
- Synchronous HTTP helpers `request_json_sync`, `get_json_sync`, and
  `post_json_sync`. All HTTP requests now use the asynchronous transport.
- TLS certificate-verification bypasses in HTTP requests, streaming responses,
  and trickle transports. HTTPS now verifies certificates and hostnames using
  the standard trust configuration; explicit HTTP URLs remain supported.
- gRPC orchestrator information and selection including protobuf bindings
- LV2V and Scope startup APIs, including 720p pricing
- BYOC (bring your own container) inference and training jobs: the
  `submit_byoc_job`, `submit_training_job`, `refresh_training_payment`,
  `get_training_status`, `wait_for_training`, and `list_capabilities`
  functions, and the `ByocJobRequest`, `ByocJobResponse`,
  `ByocTrainingRequest`, `ByocTrainingResponse`, and `ByocTrainingStatus`
  types. BYOC is being removed from go-livepeer in
  [livepeer/go-livepeer#4064](https://github.com/livepeer/go-livepeer/pull/4064).

## [1.0.0] - 2026-08-11

The first stable release of the Livepeer Python SDK.

### Added

- Live Runner registration, discovery, session reservation, raw calls, proxy
  calls, and session lifecycle events.
- Scope startup for application and serverless runners.
- BYOC inference and training jobs, including signed payments, payment refresh,
  status polling, and completion waits.
- Live video-to-video jobs with capability-aware orchestrator discovery,
  ordered fallback selection, token-based configuration, and remote-signer
  payments.
- Multi-track media publishing and media output APIs for bytes, decoded frames,
  and demuxed packets.
- Trickle channels for control messages, events, JSON Lines, keepalives, and
  observable publisher/subscriber statistics.
- Orchestrator information, capability discovery, TLS trust-on-first-use, and
  typed SDK errors.

### Changed

- Declared the generated gRPC client's actual minimum runtime versions:
  `grpcio>=1.76.0` and `protobuf>=6.31.1`.
- Completed the package metadata and documented installation from PyPI.

[Unreleased]: https://github.com/livepeer/livepeer-python-gateway/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/livepeer/livepeer-python-gateway/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/livepeer/livepeer-python-gateway/releases/tag/v1.0.0
