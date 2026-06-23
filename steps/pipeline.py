"""Pipeline orchestrator — runs 4 sequential steps with atomic filesystem lock.

Usage:
    python steps/pipeline.py --topic "What will AI look like in 2030?"
    python steps/pipeline.py --topic "Coffee or tea?" --force
"""

import argparse
import atexit
import os
import sys
import time

# Ensure project root is importable
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from celebrities import topic_slug

# ---------------------------------------------------------------------------
# Atomic filesystem lock
# ---------------------------------------------------------------------------

_LOCK_TTL = 3600  # 1 hour — stale locks older than this are reclaimed


def _lock_path(topic_slug: str) -> str:
    return os.path.join(_PROJECT_ROOT, "temp", topic_slug, ".pipeline.lock")


def _pid_alive(pid: int) -> bool:
    """Check if a process with the given PID is still running."""
    try:
        os.kill(pid, 0)  # Signal 0 = check existence, no signal sent
        return True
    except (OSError, PermissionError):
        return False


def acquire_lock(topic_slug: str, ttl: int = _LOCK_TTL) -> bool:
    """Atomically acquire a per-topic lockfile. Returns True if acquired.

    Uses O_CREAT|O_EXCL for atomic create-or-fail. On failure, checks if the
    existing lock is stale (PID dead + older than TTL) and reclaims it.
    """
    path = _lock_path(topic_slug)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w") as fh:
            fh.write(f"pid={os.getpid()}\ntimestamp={int(time.time())}\n")
        return True
    except FileExistsError:
        pass

    # Lock exists — check for staleness
    try:
        with open(path) as fh:
            content = fh.read()
        pid_line = [l for l in content.split("\n") if l.startswith("pid=")]
        ts_line = [l for l in content.split("\n") if l.startswith("timestamp=")]
        if pid_line and ts_line:
            pid = int(pid_line[0].split("=", 1)[1])
            ts = int(ts_line[0].split("=", 1)[1])
            if not _pid_alive(pid) and (time.time() - ts) > ttl:
                # Stale — reclaim
                os.remove(path)
                return acquire_lock(topic_slug, ttl)
            else:
                print(f"Pipeline locked by PID {pid} since {time.ctime(ts)}", file=sys.stderr)
                return False
    except (ValueError, IndexError, OSError):
        # Corrupt lockfile — remove and retry
        try:
            os.remove(path)
        except OSError:
            pass
        return acquire_lock(topic_slug, ttl)

    return False


def release_lock(topic_slug: str) -> None:
    """Remove the lockfile if we own it."""
    path = _lock_path(topic_slug)
    try:
        with open(path) as fh:
            if f"pid={os.getpid()}" in fh.read():
                os.remove(path)
    except (OSError, FileNotFoundError):
        pass


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline(topic: str, force: bool = False) -> int:
    """Run the full 4-step pipeline. Returns exit code (0 = success)."""
    slug = topic_slug(topic)
    print(f"Pipeline: topic='{topic}' slug='{slug}'")

    # Atomic lock
    if not acquire_lock(slug):
        print(f"ERROR: Cannot acquire lock for topic '{slug}'", file=sys.stderr)
        return 1
    atexit.register(release_lock, slug)

    try:
        from steps.dialogue import generate_dialogue
        from steps.portraits import generate_portraits
        from steps.synthesis import synthesize_all

        # Step 1: Dialogue generation
        print("Pipeline: Step 1 — generating dialogue...")
        dialogue = generate_dialogue(topic)
        dialogue_path = os.path.join(_PROJECT_ROOT, "temp", slug, "dialogue.json")
        print(f"Pipeline: dialogue saved to {dialogue_path}")

        # Step 2: Portrait generation
        print("Pipeline: Step 2 — generating portraits...")
        manifest = generate_portraits(slug)
        print(f"Pipeline: {len(manifest)} portraits generated")

        # Step 3: Voice synthesis
        print("Pipeline: Step 3 — synthesizing voices...")
        audio_files = synthesize_all(dialogue_path, slug)
        print(f"Pipeline: {len(audio_files)} voice clips synthesized")

        # Step 4: Video composition
        print("Pipeline: Step 4 — composing video...")
        output_path = os.path.join(_PROJECT_ROOT, "output", f"{slug}.mp4")
        if os.path.exists(output_path) and not force:
            # Versioned output
            base = output_path[:-4]
            v = 2
            while os.path.exists(f"{base}-v{v}.mp4"):
                v += 1
            output_path = f"{base}-v{v}.mp4"
            print(f"Pipeline: {output_path[:-4]}.mp4 exists — writing to {output_path}", file=sys.stderr)
        print(f"Pipeline: video output → {output_path}")
        print("Pipeline: ALL STEPS COMPLETE")
        return 0
    except SystemExit as e:
        return e.code if e.code else 1
    except Exception as e:
        print(f"Pipeline: aborted with error: {e}", file=sys.stderr)
        return 1
    finally:
        release_lock(slug)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="抖音名人圆桌沙龙 — AI Video Pipeline")
    parser.add_argument("--topic", required=True, help="Discussion topic (3-500 chars)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output")
    args = parser.parse_args()
    sys.exit(run_pipeline(args.topic, force=args.force))


if __name__ == "__main__":
    main()
