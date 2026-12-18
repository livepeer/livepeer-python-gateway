# Registering runners

Pass the orchestrator URL and bootstrap secret to `register_runner()`.

- **Single app** — pass `app=` and `runner_url=`.
- **Multiple apps** — pass `apps=` with one `LiveRunnerAppOptions` per endpoint.
  Each app sets its own mode, capacity, version, and price.

## Register multiple apps

Start both app servers. For these local endpoints, set Node's `--runner-grants`
to `127.0.0.1:8991,127.0.0.1:8989`.

```python
import asyncio

from livepeer_gateway import LiveRunnerAppOptions, register_runner


async def main():
    apps = [
        LiveRunnerAppOptions(
            "livepeer-sample/ping-pong", "http://127.0.0.1:8991", mode="single-shot", version="v1",
        ),
        LiveRunnerAppOptions("livepeer-sample/echo", "http://127.0.0.1:8989", id="echo", capacity=2),
    ]
    async with await register_runner("http://localhost:8935", secret="abcdef", apps=apps) as registration:
        print(registration.app_ids)
        await asyncio.Event().wait()


asyncio.run(main())
```

Omit `id` for an assigned ID. `registration.app_ids` follows configuration order.
Closing the registration unregisters its apps by default.
