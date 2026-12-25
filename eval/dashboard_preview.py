"""Measure HTML response size/time for a synthetic 1,000-row log."""
import argparse
import contextlib
import importlib.util
import io
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from jinja2 import FileSystemLoader
import dashboard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="3ba3a5c75487cea5ec1bde06bd7c06f8905078b3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        old = root / "old"
        (old / "templates").mkdir(parents=True)
        for name in ("dashboard.py", "templates/dashboard.html"):
            (old / name).write_bytes(subprocess.check_output(["git", "show", f"{args.baseline}:{name}"]))
        spec = importlib.util.spec_from_file_location("baseline_dashboard", old / "dashboard.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mod.app.jinja_loader = FileSystemLoader(str(old / "templates"))
        runs = root / "runs"
        d = runs / "predict"
        d.mkdir(parents=True)
        logs = root / "logs"
        logs.mkdir()
        (d / "prediction_log.csv").write_text(
            "frame,track_id,KEEP_LANE,LANE_CHANGE,SLOW_DOWN\n" +
            "".join(f"{i},{i},1,0,0\n" for i in range(1, 1001)))
        paths = dict(RUNS_DIR=runs, PREDICT_DIR=d, EXP_DIR=runs / "exp", LOGS_DIR=logs,
                     INPUT_VIDEO=root / "traffic.mp4", EXTERNAL_VIDEOS_DIR=root / "external")
        results = {}
        for name, module in (("original", mod), ("bounded_preview", dashboard)):
            with patch.multiple(module, **paths), contextlib.redirect_stdout(io.StringIO()):
                client = module.app.test_client()
                assert client.get("/?run=predict").status_code == 200
                times = []
                for _ in range(7):
                    start = time.perf_counter()
                    response = client.get("/?run=predict")
                    times.append(time.perf_counter() - start)
                    assert response.status_code == 200
                results[name] = {"html_bytes": len(response.data),
                                 "median_request_ms": round(1000 * statistics.median(times), 3)}
        report = {"source": "synthetic 1000 prediction rows; Flask test client; no videos or GT",
                  "baseline": args.baseline, "measured_requests_per_version": 7,
                  "results": results, "html_bytes_reduction_pct": round(
                      (1 - results["bounded_preview"]["html_bytes"] / results["original"]["html_bytes"]) * 100, 2)}
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
