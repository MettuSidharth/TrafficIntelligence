"""Evaluate state-transition events emitted by the occlusion add-on.

This is an internal consistency check, not a substitute for MOT ground truth.
Use a labelled MOTChallenge-style dataset to calculate MOTA, HOTA and IDF1.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def evaluate_occlusion_events(events):
    """Return metrics from valid ``occluded -> reappeared`` transitions."""
    events_by_track = defaultdict(list)
    for event in events:
        if {"frame", "track_id", "status"} <= event.keys():
            events_by_track[event["track_id"]].append(event)

    total_occlusions = recovered_occlusions = expired_occlusions = 0
    duplicate_occlusion_rows = 0
    invalid_reappearances = 0
    for track_events in events_by_track.values():
        active_occlusion = False
        for event in sorted(track_events, key=lambda item: item["frame"]):
            status = event["status"]
            if status == "occluded":
                if active_occlusion:
                    duplicate_occlusion_rows += 1
                else:
                    total_occlusions += 1
                    active_occlusion = True
            elif status == "reappeared":
                if active_occlusion:
                    recovered_occlusions += 1
                    active_occlusion = False
                else:
                    invalid_reappearances += 1
            elif status == "expired" and active_occlusion:
                expired_occlusions += 1
                active_occlusion = False

    return {
        "tracks_seen": len(events_by_track),
        "occlusion_events": total_occlusions,
        "recovered_occlusions": recovered_occlusions,
        "expired_occlusions": expired_occlusions,
        "unresolved_occlusions": total_occlusions - recovered_occlusions - expired_occlusions,
        "invalid_reappearances": invalid_reappearances,
        "duplicate_occlusion_rows": duplicate_occlusion_rows,
        "occlusion_recovery_rate": recovered_occlusions / total_occlusions if total_occlusions else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate occlusion event transitions.")
    parser.add_argument(
        "--log", type=Path,
        default=Path(__file__).resolve().parents[1] / "logs" / "occlusion_log.json",
        help="Path to an occlusion JSON log.",
    )
    args = parser.parse_args()
    with args.log.open(encoding="utf-8") as file:
        metrics = evaluate_occlusion_events(json.load(file))

    print("\nOcclusion Event Consistency")
    print("---------------------------")
    print(f"Tracks seen             : {metrics['tracks_seen']}")
    print(f"Occlusion events        : {metrics['occlusion_events']}")
    print(f"Recovered occlusions    : {metrics['recovered_occlusions']}")
    print(f"Expired occlusions      : {metrics['expired_occlusions']}")
    print(f"Unresolved occlusions   : {metrics['unresolved_occlusions']}")
    print(f"Invalid reappearances   : {metrics['invalid_reappearances']}")
    print(f"Duplicate occlusion rows: {metrics['duplicate_occlusion_rows']}")
    rate = metrics["occlusion_recovery_rate"]
    print(f"Recovery rate           : {rate:.2%}" if rate is not None else "Recovery rate           : N/A")
    print("\nID-switch rate requires ground-truth identities and is not reported here.")


if __name__ == "__main__":
    main()
