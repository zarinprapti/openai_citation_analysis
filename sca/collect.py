"""Network layer. The ONLY module that spends money.

Design rules, each one fixing a failure that destroyed data in the previous build:

1. Raw bytes are written to disk before anything is parsed. A parser bug never
   costs a second API call.
2. A failed or unusable attempt does NOT consume its trial. Attempts are
   numbered; the trial stays collectable. Every attempt is logged.
3. One bad response does not halt the batch (unless you ask it to with
   --stop-on-error), because losing 29 planned trials to one HTTP 500 is worse
   than reviewing one bad file later.
4. No automatic retry of a request that reached the provider: it may have been
   billed. Retries are an explicit human decision via `collect --retry`.
"""

import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .providers import PROVIDERS
from .study import SCHEMA, load_manifest, now, write_json


def _attempts(run_dir):
    return sorted(p for p in run_dir.glob("attempt_*") if p.is_dir())


def _status(run_dir):
    """Current state of a trial: 'none', 'usable', or 'failed'."""
    if not run_dir.exists():
        return "none", None
    best = None
    for attempt in _attempts(run_dir):
        meta_path = attempt / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if attempt_completed(attempt, meta):
            return "usable", meta
        best = meta
    return ("failed", best) if best else ("none", None)


def attempt_completed(attempt, meta):
    """Transport success alone does not mean generation completed.

    A completed no-search/all-cited response is still a completed attempt. Never
    retry it merely to obtain a preferred outcome or a different exposure set.
    """
    if meta.get("http_status") != 200 or meta.get("phase") != "received":
        return False
    try:
        raw = json.loads((attempt / "response.raw.json").read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    if "candidates" in raw:
        return bool(raw["candidates"]) and raw["candidates"][0].get("finishReason") == "STOP"
    return raw.get("status") == "completed"


def _backend_for(config, trial):
    """Search backend for an instrumented run: real Brave, or a fixture corpus."""
    from .instrumented import BraveBackend, FixtureBackend
    spec = config.get("search_backend") or {"type": "brave"}
    if spec["type"] == "brave":
        key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
        if not key:
            path = Path(".env")
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip().startswith("BRAVE_SEARCH_API_KEY="):
                        key = line.split("=", 1)[1].strip().strip('"').strip("'")
        if not key:
            raise ValueError("instrumented runs need BRAVE_SEARCH_API_KEY in .env")
        return BraveBackend(key, country=config["country"],
                            count=spec.get("count", 10))
    if spec["type"] == "fixture":
        corpus = json.loads(Path(spec["corpus"]).read_text(encoding="utf-8"))
        return FixtureBackend(corpus, count=spec.get("count", 10))
    raise ValueError(f"unknown search_backend type: {spec['type']}")


def _load_key(provider, prompt_for_key):
    key = os.environ.get(provider.key_env, "").strip()
    if not key:
        path = Path(".env")
        if path.exists():
            # utf-8-sig, not utf-8: Windows PowerShell 5.1 writes a BOM for
            # `Out-File -Encoding utf8`, and a BOM on the first line makes
            # startswith() fail, so a valid key looks like a missing one.
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip().lstrip("\ufeff")
                if line.startswith(provider.key_env + "="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not key and prompt_for_key:
        import getpass
        key = getpass.getpass(f"{provider.key_env} (input hidden): ").strip()
    if not key:
        hint = ""
        if Path(".env").exists():
            hint = (" A .env file exists here but contains no usable "
                    f"{provider.key_env}= line. Check for a stray BOM, smart quotes, "
                    "or that the file is not actually named .env.txt.")
        elif list(Path(".").glob(".env.*")):
            hint = (f" Found {[p.name for p in Path('.').glob('.env.*')]} - "
                    "the file must be named exactly .env, with no extension.")
        raise ValueError(f"no {provider.key_env}. Put it in .env or export it.{hint}")
    return key


def _lock_exclusive(handle):
    """Take an exclusive, non-blocking lock on an open file.

    Portable across Windows, macOS and Linux. Both backends release the lock
    automatically when the file closes or the process dies, so a crashed
    collector does not leave a stale lock behind.
    Returns an unlock callable.
    """
    try:                                           # macOS / Linux
        import fcntl
    except ModuleNotFoundError:
        pass
    else:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError) as error:
            raise ValueError("Another collector is already running for this batch.") from error
        return lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    try:                                           # Windows
        import msvcrt
    except ModuleNotFoundError:
        # No locking primitive at all: proceed rather than block collection,
        # but say so, because two concurrent collectors could double-spend.
        print("  ! no file-locking support on this platform; do not run two "
              "collectors against the same batch at once")
        return lambda: None

    def _unlock():
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass

    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as error:
        raise ValueError("Another collector is already running for this batch.") from error
    return _unlock


def collect(batch_path, limit=1, retry=False, timeout=300, stop_on_error=False,
            sleep_between=2.0, prompt_for_key=True):
    """Serialize collection for a batch; release the lock even after interruption."""
    batch = Path(batch_path)
    load_manifest(batch)
    with (batch / ".collection.lock").open("a+") as lock:
        unlock = _lock_exclusive(lock)
        try:
            return _collect(batch_path, limit, retry, timeout, stop_on_error,
                            sleep_between, prompt_for_key)
        finally:
            unlock()


def _collect(batch_path, limit=1, retry=False, timeout=300, stop_on_error=False,
             sleep_between=2.0, prompt_for_key=True):
    if limit < 1 or timeout < 1 or sleep_between < 0:
        raise ValueError("limit and timeout must be positive; sleep cannot be negative")
    batch = Path(batch_path)
    manifest = load_manifest(batch)
    config = manifest["config"]
    provider = PROVIDERS[config["provider"]]
    if provider.name != "openai_responses":
        raise ValueError("This reviewed collection path supports openai_responses only. "
                         "Gemini exposure and instrumented-session persistence need separate validation; see REVIEW.md.")

    queue = []
    for trial in manifest["trials"]:
        state, _ = _status(batch / "runs" / trial["trial_id"])
        if state == "none" or (retry and state == "failed"):
            queue.append(trial)
    if not queue:
        print("Nothing to collect. (Use --retry to re-attempt failed trials.)")
        return {"attempted": 0, "usable": 0}

    key = _load_key(provider, prompt_for_key)
    todo = queue[:limit]
    print(f"provider={provider.name} model={config['model']} "
          f"attempting={len(todo)} remaining_after={len(queue) - len(todo)}")

    attempted = usable = 0
    for position, trial in enumerate(todo):
        run_dir = batch / "runs" / trial["trial_id"]
        attempt_dir = run_dir / f"attempt_{len(_attempts(run_dir)) + 1:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        body = provider.build_request(config, trial["prompt"])
        meta = {"schema": SCHEMA, "batch_id": manifest["batch_id"],
                "protocol_id": manifest["protocol_id"], "provider": provider.name,
                **trial, "attempt": attempt_dir.name, "started_at": now(),
                "phase": "started", "http_status": None}
        write_json(attempt_dir / "request.json", body)
        write_json(attempt_dir / "meta.json", meta)
        attempted += 1
        print(f"  [{position + 1}/{len(todo)}] {trial['prompt_id']} r{trial['repeat']} "
              f"{trial['trial_id'][:8]} ...", end="", flush=True)

        if getattr(provider, "multi_turn", False):
            # Instrumented providers run a whole tool-use session, not one POST.
            try:
                transcript = provider.run(config, trial["prompt"], key,
                                          backend=_backend_for(config, trial),
                                          timeout=timeout)
            except (URLError, TimeoutError, OSError, KeyboardInterrupt) as error:
                meta.update(phase="transport_error", error_type=type(error).__name__,
                            error=str(error)[:500], finished_at=now())
                write_json(attempt_dir / "meta.json", meta)
                print(f" transport error ({type(error).__name__})")
                if stop_on_error or isinstance(error, KeyboardInterrupt):
                    break
                continue
            write_json(attempt_dir / "response.raw.json", transcript)
            meta.update(phase="received", http_status=200, finished_at=now())
            write_json(attempt_dir / "meta.json", meta)
            usable += 1
            obs = provider.parse(transcript)
            print(f" ok  served={obs.get('n_served', 0)} opened={obs.get('n_opened', 0)} "
                  f"cited={obs['n_cited']} steps={transcript.get('n_steps')}")
            if position + 1 < len(todo):
                time.sleep(sleep_between)
            continue

        request = Request(provider.url(config), method="POST",
                          data=json.dumps(body).encode("utf-8"),
                          headers=provider.headers(key))
        try:
            try:
                connection = urlopen(request, timeout=timeout)
            except HTTPError as error:
                connection = error          # keep the error body: it explains the failure
            with connection:
                meta["http_status"] = getattr(connection, "status", None)
                meta["request_id"] = connection.headers.get("x-request-id")
                with (attempt_dir / "response.raw.json").open("wb") as handle:
                    while True:
                        chunk = connection.read(65536)
                        if not chunk:
                            break
                        handle.write(chunk)
            meta["phase"] = "received"
        except (URLError, TimeoutError, OSError, KeyboardInterrupt) as error:
            meta.update(phase="transport_error", error_type=type(error).__name__,
                        error=str(error)[:500], finished_at=now())
            write_json(attempt_dir / "meta.json", meta)
            print(f" transport error ({type(error).__name__}); not retried automatically")
            if stop_on_error or isinstance(error, KeyboardInterrupt):
                break
            continue

        meta["finished_at"] = now()
        write_json(attempt_dir / "meta.json", meta)

        if meta["http_status"] != 200:
            print(f" HTTP {meta['http_status']} -- error body saved")
            if stop_on_error:
                break
            continue

        usable += 1
        # Parse only to print a progress line. Analysis happens offline in `parse`.
        try:
            raw = json.loads((attempt_dir / "response.raw.json").read_text(encoding="utf-8"))
            obs = provider.parse(raw)
            print(f" ok  observed={obs['n_observed']} cited={obs['n_cited']} "
                  f"uncited={obs['n_uncited_observed']}"
                  + (f"  [{', '.join(obs['exclusion_reasons'])}]" if obs["exclusion_reasons"] else ""))
        except Exception as error:                              # noqa: BLE001
            print(f" saved, but preview parse failed ({type(error).__name__}) -- raw is intact")
        if position + 1 < len(todo):
            time.sleep(sleep_between)

    print(f"attempted={attempted} http_200={usable}")
    return {"attempted": attempted, "usable": usable}
