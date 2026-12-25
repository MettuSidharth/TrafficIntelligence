"""Run-scoped occlusion artifacts; no detector dependencies."""
from pathlib import Path
import json
import tempfile


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".occlusion-", delete=False) as stream:
            temp = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
        temp.replace(path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def begin_run(directory, enabled, source=None):
    """Invalidate earlier results before processing, including reused run names."""
    directory = Path(directory)
    _atomic_json(directory / "occlusion_status.json", {
        "status": "running" if enabled else "disabled",
        "source": Path(str(source)).name if source is not None else None,
        "event_count": None,
    })


def finish_run(directory, events, status, source=None):
    """Write a completed/partial artifact; manifest is the final commit marker."""
    if status not in {"complete", "interrupted", "failed"}:
        raise ValueError(f"Invalid run outcome: {status}")
    directory = Path(directory)
    _atomic_json(directory / "occlusion_log.json", events)
    _atomic_json(directory / "occlusion_status.json", {
        "status": status,
        "source": Path(str(source)).name if source is not None else None,
        "event_count": len(events),
    })
