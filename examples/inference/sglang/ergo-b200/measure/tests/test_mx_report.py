"""mx_report.py: parse(log) reads where an engine's weights came from, what
the server offered it, which caches it installed, and when it published
itself compared with when it started serving; main() runs it over every
engine pod. The log lines are in the form SGLang 64f2f82a2 and ModelExpress
0.9.0 write them."""
from __future__ import annotations

import contextlib
import io
import json
import unittest

import mx_report
from tests._support import patched_kubectl


def rank_line(ts: str, rank: int, text: str) -> str:
    return f"[{ts} TP{rank} EP{rank} PID{200 + rank}] [Worker {rank}] {text}"


def p2p(ts: str, rank: int, gb: float = 79.55, gbps: float = 383.7) -> str:
    return rank_line(ts, rank, f"[TIMING] RDMA transfer complete: 1658 tensors, {gb} GB, 1.659s, {gbps} Gbps")


def disk(ts: str, rank: int) -> str:
    return rank_line(ts, rank, "Loading weights from disk...")


def published(ts: str, rank: int) -> str:
    return rank_line(ts, rank, "Published P2P metadata to MX server (mx_source_id=2b66412cdc3262ac, worker_grpc=10.0.0.1:6555)")


def ready(ts: str) -> str:
    return f"[{ts}] The server is fired up and ready to roll!"


SELECTION = rank_line("2026-12-22 08:00:05", 0, "Source selection: source_selector=random source_candidates_total=8 source_candidates_rank_matched=1 source_candidates_accelerator_matched=1")
NO_SOURCE = rank_line("2026-12-22 07:52:39", 0, "No RDMA source available, skipping")


class ParseTests(unittest.TestCase):
    def test_receiver_that_published_after_it_served(self):
        log = "\n".join([
            "sglang serve --model-path /models/Ergo",
            SELECTION,
            p2p("2026-12-22 08:00:10", 0, 79.55, 383.7),
            p2p("2026-12-22 08:00:10", 1, 79.55, 383.2),
            "[2026-12-22 08:00:11 TP1 EP1 PID201] Load weight end. elapsed=5.80 s, type=ErgoForCausalLM, quant=mxfp4, avail mem=101.82 GB, mem usage=74.17 GB.",
            "[2026-12-22 08:00:11 TP0 EP0 PID200] Load weight end. elapsed=5.78 s, type=ErgoForCausalLM, quant=mxfp4, avail mem=101.89 GB, mem usage=74.17 GB.",
            "[2026-12-22 08:00:13 TP0 EP0 PID200] Running FlashInfer autotune with managed cache: /tmp/.cache/sglang/flashinfer/autotune/managed/5f71104f3fdd736e/rank_tp0_pp0_dp0",
            "[2026-12-22 08:00:13 TP1 EP1 PID201] Running FlashInfer autotune with managed cache: /tmp/x",
            "[2026-12-22 08:01:02 TP0 EP0 PID200] FlashInfer autotune completed.",
            rank_line("2026-12-22 08:00:11", 0, "[TIMING] SGLang artifact install complete: name=flashinfer_cache transport=nixl artifact_id=x mx_source_id=y"),
            rank_line("2026-12-22 08:00:11", 1, "[TIMING] SGLang artifact install complete: name=deep_gemm_cache transport=nixl artifact_id=x mx_source_id=y"),
            rank_line("2026-12-22 08:00:11", 2, "[TIMING] SGLang artifact install complete: name=flashinfer_cache transport=nixl artifact_id=x mx_source_id=y"),
            ready("2026-12-22 08:02:51"),
            published("2026-12-22 08:02:53", 1),
            published("2026-12-22 08:02:54", 0),
        ])
        self.assertEqual(mx_report.parse(log), {
            "weights": "p2p",
            "ranks": 2,
            "load_s": 5.78,
            "received_gb": 159.1,
            "min_gbps": 383.2,
            "candidates": "8/1",
            "artifacts": ["deep_gemm_cache", "flashinfer_cache"],
            "autotune_s": 49,
            "ready_at": "2026-12-22 08:02:51",
            "published_at": "2026-12-22 08:02:53",
            "published_after_ready": True,
        })

    def test_first_engine_reads_from_disk_and_published_before_it_served(self):
        log = "\n".join([NO_SOURCE, disk("2026-12-22 07:52:39", 0), disk("2026-12-22 07:52:39", 1),
                         published("2026-12-22 07:52:57", 0), ready("2026-12-22 07:56:52")])
        r = mx_report.parse(log)
        self.assertEqual((r["weights"], r["ranks"], r["received_gb"], r["min_gbps"], r["candidates"]), ("disk", 2, 0, None, "0/0"))
        self.assertIs(r["published_after_ready"], False)

    def test_same_second_counts_as_after(self):
        r = mx_report.parse("\n".join([ready("2026-12-22 08:02:51"), published("2026-12-22 08:02:51", 0)]))
        self.assertIs(r["published_after_ready"], True)

    def test_still_starting(self):
        r = mx_report.parse("\n".join([NO_SOURCE, disk("2026-12-22 07:52:39", 0)]))
        self.assertEqual((r["weights"], r["ready_at"], r["published_at"], r["published_after_ready"]), ("disk", None, None, None))

    def test_nothing_loaded_yet(self):
        r = mx_report.parse("sglang serve --model-path /models/Ergo\n")
        self.assertEqual((r["weights"], r["ranks"], r["candidates"], r["artifacts"], r["load_s"], r["autotune_s"]), ("none", 0, None, [], None, None))

    def test_mixed(self):
        r = mx_report.parse("\n".join([p2p("2026-12-22 08:00:10", 0), disk("2026-12-22 08:00:10", 1)]))
        self.assertEqual(r["weights"], "mixed")

    def test_first_selection_is_kept(self):
        later = SELECTION.replace("total=8", "total=16").replace("08:00:05", "08:00:09")
        self.assertEqual(mx_report.parse("\n".join([SELECTION, later]))["candidates"], "8/1")

    def test_other_lines_are_ignored(self):
        log = "\n".join([
            "ergo-b200-agg-1:210:210 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/IPC",
            rank_line("2026-12-22 08:00:10", 0, "[TIMING] Total receive time: 3.10s"),
            rank_line("2026-12-22 08:00:10", 0, "Status -> READY"),
        ])
        self.assertEqual(mx_report.parse(log)["weights"], "none")


class MainTests(unittest.TestCase):
    def test_one_row_per_engine_oldest_first(self):
        def pod(name, created, role, tp):
            return {"metadata": {"name": name, "creationTimestamp": created, "labels": {"app": "ergo-b200", "component": role}},
                    "spec": {"containers": [{"name": "sglang", "env": [{"name": "ROLE", "value": role}, {"name": "TP_SIZE", "value": tp}]}]}}
        pods = {"items": [pod("b", "2026-12-22T08:00:00Z", "agg", "8"), pod("a", "2026-12-22T07:50:00Z", "agg", "8")]}
        pods["items"][1]["status"] = {"startTime": "2026-12-22T07:50:01Z", "conditions": [
            {"type": "PodScheduled", "status": "True", "lastTransitionTime": "2026-12-22T07:50:00Z"},
            {"type": "Ready", "status": "True", "lastTransitionTime": "2026-12-22T07:55:12Z"}]}
        pods["items"][0]["status"] = {"startTime": "2026-12-22T08:00:01Z", "conditions": [
            {"type": "Ready", "status": "False", "lastTransitionTime": "2026-12-22T08:00:01Z"}]}
        logs = {"a": "\n".join([NO_SOURCE, disk("2026-12-22 07:52:39", 0)]), "b": "\n".join([SELECTION, p2p("2026-12-22 08:00:10", 0)])}
        calls = []

        def fake(*args, **_):
            calls.append(args)
            if "get" in args:
                return json.dumps(pods)
            return logs[args[3]]

        out = io.StringIO()
        with patched_kubectl(mx_report, fake), contextlib.redirect_stdout(out):
            self.assertEqual(mx_report.main(["mx_report.py", "ns"]), 0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([(r["pod"], r["role"], r["tp_size"], r["weights"], r["start_to_ready_s"]) for r in rows],
                         [("a", "agg", "8", "disk", 311), ("b", "agg", "8", "p2p", None)])
        self.assertEqual(calls[0], ("-n", "ns", "get", "pods", "-l", "app=ergo-b200", "-o", "json"))
        self.assertEqual(calls[1], ("-n", "ns", "logs", "a", "-c", "sglang", "--tail=-1"))

    def test_pending_pod_is_not_asked_for_its_log(self):
        pods = {"items": [{"metadata": {"name": "p", "creationTimestamp": "2026-12-22T08:00:00Z",
                                        "labels": {"app": "ergo-b200", "component": "prefill"}},
                           "spec": {"containers": [{"name": "sglang", "env": [{"name": "TP_SIZE", "value": "4"}]}]},
                           "status": {"phase": "Pending"}}]}

        def fake(*args, **_):
            if "get" in args:
                return json.dumps(pods)
            raise AssertionError("kubectl logs called for a Pending pod")

        out = io.StringIO()
        with patched_kubectl(mx_report, fake), contextlib.redirect_stdout(out):
            self.assertEqual(mx_report.main(["mx_report.py", "ns"]), 0)
        row = json.loads(out.getvalue())
        self.assertEqual((row["pod"], row["role"], row["tp_size"], row["weights"], row["start_to_ready_s"]),
                         ("p", "prefill", "4", "none", None))

    def test_usage(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(mx_report.main(["mx_report.py"]), 2)
        self.assertIn("Usage:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
