"""Pre-build the Daytona snapshot used by the demo (run once, well before going on stage).

    python create_snapshot.py            # builds 'fanout-debugger-py312'
    python create_snapshot.py my-name    # custom name

Then put DAYTONA_SNAPSHOT=<name> in .env. Sandboxes created from a pre-built snapshot
already contain Python 3.12 + pytest, so workers skip the pip install step entirely.
"""

from __future__ import annotations

import os
import sys
import warnings

from dotenv import load_dotenv

load_dotenv()

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        from daytona_sdk import CreateSnapshotParams, Daytona, DaytonaConfig, Image
    except ImportError:  # `daytona` 0.x line
        from daytona import CreateSnapshotParams, Daytona, DaytonaConfig, Image  # type: ignore


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "fanout-debugger-py312"
    if not os.getenv("DAYTONA_API_KEY"):
        sys.exit("Set DAYTONA_API_KEY in .env first.")
    daytona = Daytona(DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"],
                                    api_url=os.getenv("DAYTONA_API_URL") or None))
    try:
        existing = daytona.snapshot.get(name)
        print(f"Snapshot '{name}' already exists (state: {getattr(existing, 'state', '?')}).")
        return
    except Exception:
        pass

    image = Image.debian_slim("3.12").pip_install("pytest")
    print(f"Building snapshot '{name}' (this takes a few minutes the first time)...")
    daytona.snapshot.create(CreateSnapshotParams(name=name, image=image), on_logs=lambda line: print("  " + line))
    print(f"\nDone. Add this to .env:\n  DAYTONA_SNAPSHOT={name}")


if __name__ == "__main__":
    main()
