"""Where each engine of a MODELEXPRESS=on layout got its weights, read from its log.

Usage:
    python3 measure/mx_report.py <namespace>

Prints one JSON object per engine pod (label app=ergo-b200), oldest first:

    pod, role, tp_size   the pod, its component label and its TP_SIZE
    weights              "p2p" when every rank received its tensors from another
                         engine, "disk" when every rank read them from /models,
                         "mixed", or "none" before any rank has loaded
    ranks                ranks that logged where their weights came from
    load_s               rank 0's weight load as SGLang reports it ("Load weight
                         end. elapsed="), from NVMe or over P2P
    received_gb          gigabytes received over P2P, summed over the ranks
    min_gbps             the slowest rank's transfer rate
    candidates           rank 0's sources offered by the server: "<total>/<same TP
                         rank>", "0/0" when it found none, null before it asked
    artifacts            JIT caches installed from the source, by name
    autotune_s           seconds rank 0 spent in FlashInfer's autotuning
    ready_at             when SGLang logged that it serves (after warmup and
                         CUDA-graph capture), null before
    published_at         when the first rank published itself as a source, null
                         before
    published_after_ready  whether publication came no earlier than ready_at;
                         null until both are known
    start_to_ready_s     seconds from the pod's start to its Ready condition,
                         from the pod's status; null while it is not Ready

The times are SGLang's log timestamps, to the second. Reads the engines' logs
and their pods' spec and status, nothing else. A Pending pod, whose sglang
container has not started, gets a row with "weights": "none".
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime

from kube import kubectl

TS = r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)"
P2P = re.compile(TS + r".*\[Worker (\d+)\] \[TIMING\] RDMA transfer complete: \d+ tensors, ([0-9.]+) GB, [0-9.]+s, ([0-9.]+) Gbps")
DISK = re.compile(TS + r".*\[Worker (\d+)\] Loading weights from disk")
SELECTION = re.compile(TS + r".*\[Worker 0\] Source selection: .*source_candidates_total=(\d+) source_candidates_rank_matched=(\d+)")
NO_SOURCE = re.compile(TS + r".*\[Worker 0\] No RDMA source available")
PUBLISHED = re.compile(TS + r".*\[Worker \d+\] Published P2P metadata to MX server")
ARTIFACT = re.compile(TS + r".*\[Worker \d+\] \[TIMING\] SGLang artifact install complete: name=([A-Za-z0-9_]+)")
READY = re.compile(TS + r".*The server is fired up and ready to roll!")
LOAD = re.compile(TS + r" TP0 .*\] Load weight end\. elapsed=([0-9.]+) s")
AUTOTUNE_START = re.compile(TS + r" TP0 .*\] Running FlashInfer autotune")
AUTOTUNE_END = re.compile(TS + r" TP0 .*\] FlashInfer autotune completed")


def seconds(start: str | None, end: str | None) -> int | None:
    if not start or not end:
        return None
    t = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    return int((t(end) - t(start)).total_seconds())


def parse(log: str) -> dict:
    """The fields above that come from one engine's log."""
    p2p, disk, artifacts = {}, set(), set()
    candidates = ready_at = published_at = load_s = tune_start = tune_end = None
    for line in log.splitlines():
        if m := LOAD.match(line):
            load_s = load_s if load_s is not None else float(m[2])
        elif m := AUTOTUNE_START.match(line):
            tune_start = tune_start or m[1]
        elif m := AUTOTUNE_END.match(line):
            tune_end = tune_end or m[1]
        elif m := P2P.match(line):
            p2p[int(m[2])] = (float(m[3]), float(m[4]))
        elif m := DISK.match(line):
            disk.add(int(m[2]))
        elif m := SELECTION.match(line):
            candidates = candidates or f"{m[2]}/{m[3]}"
        elif NO_SOURCE.match(line):
            candidates = candidates or "0/0"
        elif m := PUBLISHED.match(line):
            published_at = published_at or m[1]
        elif m := ARTIFACT.match(line):
            artifacts.add(m[2])
        elif m := READY.match(line):
            ready_at = ready_at or m[1]
    ranks = set(p2p) | disk
    if not ranks:
        weights = "none"
    elif not disk:
        weights = "p2p"
    elif not p2p:
        weights = "disk"
    else:
        weights = "mixed"
    after = None
    if ready_at and published_at:
        # Same format and zero-padded, so the strings order like the times.
        after = published_at >= ready_at
    return {
        "weights": weights,
        "ranks": len(ranks),
        "load_s": load_s,
        "received_gb": round(sum(gb for gb, _ in p2p.values()), 2),
        "min_gbps": min((rate for _, rate in p2p.values()), default=None),
        "candidates": candidates,
        "artifacts": sorted(artifacts),
        "autotune_s": seconds(tune_start, tune_end),
        "ready_at": ready_at,
        "published_at": published_at,
        "published_after_ready": after,
    }


def tp_size(pod: dict) -> str | None:
    for container in pod["spec"]["containers"]:
        for env in container.get("env", []):
            if env["name"] == "TP_SIZE":
                return env.get("value")
    return None


def start_to_ready_s(pod: dict) -> int | None:
    status = pod.get("status", {})
    ready = [c for c in status.get("conditions", []) if c.get("type") == "Ready" and c.get("status") == "True"]
    if not ready or not status.get("startTime"):
        return None
    t = lambda s: datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
    return int((t(ready[0]["lastTransitionTime"]) - t(status["startTime"])).total_seconds())


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    namespace = argv[1]
    pods = json.loads(kubectl("-n", namespace, "get", "pods", "-l", "app=ergo-b200", "-o", "json"))["items"]
    pods.sort(key=lambda p: (p["metadata"]["creationTimestamp"], p["metadata"]["name"]))
    for pod in pods:
        name = pod["metadata"]["name"]
        # kubectl logs fails for a container that has not started.
        pending = pod.get("status", {}).get("phase") == "Pending"
        log = "" if pending else kubectl("-n", namespace, "logs", name, "-c", "sglang", "--tail=-1")
        row = {"pod": name, "role": pod["metadata"]["labels"].get("component"), "tp_size": tp_size(pod)}
        row.update(parse(log))
        row["start_to_ready_s"] = start_to_ready_s(pod)
        print(json.dumps(row, sort_keys=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
