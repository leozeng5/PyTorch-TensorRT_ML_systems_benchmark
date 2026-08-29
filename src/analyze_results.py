#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple


def pick_key(entry: Dict[str, Any], candidates) -> str:
    """Pick a key from entry whose name contains any of the candidate substrings."""
    lower_keys = {k.lower(): k for k in entry.keys()}
    for sub in candidates:
        for lk, orig in lower_keys.items():
            if sub in lk:
                return orig
    raise KeyError(f"Could not find any of {candidates} in keys {list(entry.keys())}")


def load_results(path: Path) -> Tuple[str, str, Dict[int, Dict[str, float]]]:
    """
    Load a result json file, being flexible about key names.

    Expected formats (either of these):

    1) {
           "backend": "eager",
           "device": "cuda",
           "results": [
               {"batch_size": 8, "avg_ms": 0.2120, "imgs_per_s": 37743.1},
               ...
           ]
       }

    2) [
           {"batch_size": 8, "latency_ms": 0.2120, "throughput": 37743.1},
           ...
       ]
    """
    with path.open("r") as f:
        data = json.load(f)

    backend = "unknown"
    device = "unknown"

    if isinstance(data, dict):
        backend = data.get("backend", backend)
        device = data.get("device", device)
        results_list = data.get("results", [])
        # If no "results" key, maybe the dict is already a list-ish container
        if not results_list and "batch_size" in data:
            results_list = [data]
    elif isinstance(data, list):
        results_list = data
    else:
        raise ValueError(f"Unsupported JSON format in {path}")

    if not results_list:
        raise ValueError(f"No results found in {path}")

    # Use first entry to auto-detect key names
    sample = results_list[0]

    batch_key = pick_key(sample, ["batch", "bs"])
    ms_key = pick_key(sample, ["avg_ms", "latency", "time_ms", "ms"])
    ips_key = pick_key(sample, ["imgs_per_s", "throughput", "ips", "img_s", "img/s"])

    results_by_batch: Dict[int, Dict[str, float]] = {}
    for entry in results_list:
        bs = int(entry[batch_key])
        results_by_batch[bs] = {
            "avg_ms": float(entry[ms_key]),
            "imgs_per_s": float(entry[ips_key]),
        }

    return backend, device, results_by_batch


def main():
    parser = argparse.ArgumentParser(
        description="Compare eager vs compiled benchmark JSON results."
    )
    parser.add_argument(
        "eager_json",
        type=Path,
        help="JSON file for eager backend (e.g., eager_gpu_wsl.json)",
    )
    parser.add_argument(
        "compiled_json",
        type=Path,
        help="JSON file for compiled backend (e.g., compiled_gpu_wsl.json)",
    )
    args = parser.parse_args()

    eager_backend, eager_device, eager = load_results(args.eager_json)
    comp_backend, comp_device, compiled = load_results(args.compiled_json)

    print(f"Eager   backend: {eager_backend}, device: {eager_device}")
    print(f"Compiled backend: {comp_backend}, device: {comp_device}")
    print()

    shared_batches = sorted(set(eager.keys()) & set(compiled.keys()))
    if not shared_batches:
        print("No overlapping batch sizes between the two result files.")
        return

    header = (
        f"{'batch':>6} | "
        f"{'eager_ms':>9} {'comp_ms':>9} {'speedup_ms':>10} | "
        f"{'eager_ips':>10} {'comp_ips':>10} {'speedup_ips':>11}"
    )
    print(header)
    print("-" * len(header))

    speedup_lat_list: List[float] = []
    speedup_ips_list: List[float] = []

    for bs in shared_batches:
        e = eager[bs]
        c = compiled[bs]

        e_ms = e["avg_ms"]
        c_ms = c["avg_ms"]
        e_ips = e["imgs_per_s"]
        c_ips = c["imgs_per_s"]

        lat_speedup = e_ms / c_ms if c_ms > 0 else float("nan")
        ips_speedup = c_ips / e_ips if e_ips > 0 else float("nan")

        speedup_lat_list.append(lat_speedup)
        speedup_ips_list.append(ips_speedup)

        print(
            f"{bs:6d} | "
            f"{e_ms:9.4f} {c_ms:9.4f} {lat_speedup:10.3f} | "
            f"{e_ips:10.1f} {c_ips:10.1f} {ips_speedup:11.3f}"
        )

    if speedup_lat_list and speedup_ips_list:
        avg_lat = sum(speedup_lat_list) / len(speedup_lat_list)
        avg_ips = sum(speedup_ips_list) / len(speedup_ips_list)
        print()
        print(f"Average latency speedup (eager_ms / compiled_ms): {avg_lat:.3f}x")
        print(f"Average throughput speedup (compiled_ips / eager_ips): {avg_ips:.3f}x")


if __name__ == "__main__":
    main()
