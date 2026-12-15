<!--
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
SPDX-License-Identifier: MIT-0
-->

# Run the lab's client inside the cluster

[`harness-job.yaml`](harness-job.yaml) runs this lab's open-loop client (`4.ramp.py`) as a Kubernetes Job next to the engines, against any SGLang endpoint: this lab's router, sgl-router, the llm-d router, or a single engine's Service. The router's base URL (`ROUTER_URL`) is the only value that changes between them. The Job's driver, [`../in_cluster.py`](../in_cluster.py), optionally runs `7.verify-transport.py --selector` first to record the EFA RDMA byte deltas of one request, then generates the traffic and runs the ramp. [`../e2e_check.py`](../e2e_check.py) checks the copied-out results.

The Job sends each request from inside the cluster to the router's Service. Through `kubectl port-forward`, every request would instead travel through the API server on one tunnelled connection, which limits the offered rate and adds to the measured TTFT.

## Validation status

| Check | Status | Scope |
|---|---|---|
| The Job runs the ramp and writes `<rate>-measured.json` and `<rate>-measured.jsonl` with every field filled for completed calls | VALIDATED | `g7.48xlarge`, Qwen3-30B-A3B, an aggregated engine and sgl-router and llm-d in front of same-node PD engines |
| Every JSONL `rid` appears on the engine `--log-requests` lines | VALIDATED | Same |
| `7.verify-transport.py --selector --counter-selector` reports a positive EFA RDMA delta for same-node PD with `FI_EFA_ENABLE_SHM_TRANSFER=0` | VALIDATED | Same, one EFA device per engine; about 50 MB of `rdma_write_bytes` for one 1,024-token prompt |
| Every JSONL `rid` appears on sgl-router's access lines (`request_id=`) | VALIDATED | Same, sgl-router v0.1.0 |
| The driver (`in_cluster.py`) and `e2e_check.py` against a mock engine, and selector mode with kubectl faked | VALIDATED | CPU unit tests `test_in_cluster.py`, `test_e2e_check.py`, `test_verify_transport.py` |
| The same checks on `p6-b200.48xlarge`, with `e2e_check.py --transport` passing | VALIDATED | This lab's own prefill and decode engines on two nodes, four GPUs and four EFA devices each, DeepSeek-V2-Lite-Chat, `log_requests` on, `harness-verify-rbac.yaml` applied for the transport check; every rate given to the ramp present and all 77 calls joined in both engine logs; 127 MB of `rdma_write_bytes` across four EFA devices for one 1,024-token request, the size of its KV cache sent once by each of the four tensor-parallel ranks |

## Prerequisites

- `kubectl` with access to the engines' namespace, and `envsubst` on the machine you run the commands from. Run every command below in that namespace: the Job, its ServiceAccount and the transport check all work in the namespace the Job runs in, and `7.verify-transport.py` finds the engines only there.
- For the transport check on engines that run on the pod network, the namespace must admit `hostNetwork` pods: the counter reader uses one, which the `baseline` and `restricted` Pod Security Standards reject. Engines that run with `hostNetwork` themselves, like this lab's, need no counter reader.
- Outbound internet access from the node that runs the Job. The Job pulls `python:3.12.12-slim-bookworm` from Docker Hub, installs `requirements.txt` from PyPI (`pypi.org` and `files.pythonhosted.org`) when it starts, and, when `VERIFY_SELECTOR` is set, downloads `kubectl` from `dl.k8s.io` and checks its SHA-256. The counter reader pulls the same Python image.

## Run it

Both the Job and the counter reader below run on the GPU nodes of `INSTANCE_TYPE`, next to the engines. `TOLERATIONS` is a YAML flow list of tolerations, one for each taint those nodes carry; the value below tolerates the `nvidia.com/gpu` taint only, so add one for any other taint your GPU nodes carry. On a cluster whose nodes of that type are shared with other workloads, set `NODE_NAMES` to a comma-separated list of the nodes your engines run on; the second line turns it into the node expression the manifests take, and leaves it empty when `NODE_NAMES` is empty:

```bash
export INSTANCE_TYPE=p6-b200.48xlarge
export TOLERATIONS='[{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]'
export NODE_NAMES=
export NODE_NAME_EXPR="${NODE_NAMES:+- {key: kubernetes.io/hostname, operator: In, values: [${NODE_NAMES}]\}}"
```

Engines on the pod network cannot see their EFA devices' hardware counters: the kernel publishes `hw_counters` only in the host network namespace. For the transport check on such engines, start the read-only counter reader ([`efa-counter-reader.yaml`](efa-counter-reader.yaml), one `hostNetwork` pod per GPU node, non-root, no capabilities, no devices) and pass its label as `COUNTER_SELECTOR`:

```bash
envsubst '${INSTANCE_TYPE} ${TOLERATIONS} ${NODE_NAME_EXPR}' < in-cluster/efa-counter-reader.yaml | kubectl apply -f -
kubectl rollout status daemonset/efa-counter-reader
```

Run from this lab's directory. With `VERIFY_SELECTOR` set below, first give the Job's ServiceAccount the pod read and exec that the transport check needs ([`harness-verify-rbac.yaml`](harness-verify-rbac.yaml)); without it the Job has no Kubernetes API permissions:

```bash
kubectl apply -f in-cluster/harness-verify-rbac.yaml
```

The ConfigMap holds the Python files, requirements and traffic shapes of your checkout, so the Job runs exactly what you have:

```bash
kubectl create configmap aim345-harness $(printf -- '--from-file=%s ' *.py requirements.txt shape-a.json shape-b.json) \
  --dry-run=client -o yaml | kubectl apply -f -
```

Set the values and start the Job. `TOKENIZER_MODEL` is a Hugging Face id, or `/models/<MODEL_NAME>` for a checkpoint already copied to `<NVME_HOST_PATH>/models/<MODEL_NAME>` on the node, where this lab's engines load it from (the Job mounts `<NVME_HOST_PATH>/models` read-only at `/models`, and the kubelet creates it empty when it is missing); leave `TOKENIZER_REVISION` empty for a local directory. `RAMP_ARGS` holds `4.ramp.py`'s arguments other than `--traffic`, `--url` and `--output`, which the driver sets:

```bash
export HARNESS_JOB_NAME=ramp-pd
export ROUTER_URL=http://sglang-router:30080
export NVME_HOST_PATH=/mnt/k8s-disks/0
export TOKENIZER_MODEL=/models/my-model
export TOKENIZER_REVISION=
export GENERATOR=2.generate-agentic.py
export VERIFY_SELECTOR=app=my-pd
export COUNTER_SELECTOR=app=efa-counter-reader
export VERIFY_ARGS=
export RAMP_ARGS="--architecture disaggregated --instance-type ${INSTANCE_TYPE} --region us-east-1 --evidence-scope mechanism-validation --gpus 8 --rates 0.5 1 --duration-s 60"
envsubst '${HARNESS_JOB_NAME} ${ROUTER_URL} ${INSTANCE_TYPE} ${TOLERATIONS} ${NODE_NAME_EXPR} ${NVME_HOST_PATH} ${TOKENIZER_MODEL} ${TOKENIZER_REVISION} ${GENERATOR} ${VERIFY_SELECTOR} ${COUNTER_SELECTOR} ${VERIFY_ARGS} ${RAMP_ARGS}' \
  < in-cluster/harness-job.yaml | kubectl apply -f -
```

For an aggregated engine, set `ROUTER_URL` to its Service, `VERIFY_SELECTOR=` and `COUNTER_SELECTOR=` (both empty) and `--architecture unified`, and skip `harness-verify-rbac.yaml`. `VERIFY_SELECTOR` names the PD engine pods; the engine container must be named `sglang`. For vLLM engines (container `vllm`, role in the `llm-d.ai/role` label), set `VERIFY_ARGS="--engine vllm --served-model-name <name>"` and add `--api openai --served-model-name <name>` to `RAMP_ARGS`.

The Job's log prints one summary line per rate and ends with `[harness] DONE rc=<status>`; `rc=0` means every step succeeded. `wait_harness` waits for that line, and returns non-zero when the Job fails or the line has not appeared after `HARNESS_TIMEOUT_S` seconds (one hour by default; raise it for long ramps), for example because the pod stays `Pending`. Copy the results out while the pod holds them (one hour after the line by default):

```bash
wait_harness() {
  local log="results/${HARNESS_JOB_NAME}-harness.log" deadline=$(( $(date +%s) + ${HARNESS_TIMEOUT_S:-3600} ))
  mkdir -p results
  until kubectl logs "job/${HARNESS_JOB_NAME}" > "$log" 2>/dev/null && grep -q '^\[harness\] DONE' "$log"; do
    if [ "$(kubectl get job "${HARNESS_JOB_NAME}" -o jsonpath='{.status.failed}')" = 1 ]; then
      kubectl logs "job/${HARNESS_JOB_NAME}" --tail=40
      return 1
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      kubectl describe pod -l "job-name=${HARNESS_JOB_NAME}" | tail -n 20
      return 1
    fi
    sleep 20
  done
  grep '^\[harness\] DONE' "$log"
}
wait_harness && POD=$(kubectl get pod -l "job-name=${HARNESS_JOB_NAME}" -o jsonpath='{.items[0].metadata.name}') && kubectl cp "${POD}:/results" "./results/${HARNESS_JOB_NAME}"
```

A run whose line reads `rc=1` is still copied, so `e2e_check.py` below can report which step failed.

## Check a run

Save the engine logs while the engines still run, score the results, and check the run. `--engine-log` can be repeated, one per log every completed call must appear in; `--transport` requires `verify-transport.json` to be `VALIDATED` with a positive EFA RDMA byte delta. For prefill and decode engines:

```bash
kubectl logs deploy/my-prefill -c sglang --tail=-1 > "results/${HARNESS_JOB_NAME}-prefill.log"
kubectl logs deploy/my-decode -c sglang --tail=-1 > "results/${HARNESS_JOB_NAME}-decode.log"
python3 5.collect.py --runs "results/${HARNESS_JOB_NAME}" --output "results/${HARNESS_JOB_NAME}-collected"
python3 e2e_check.py --results "results/${HARNESS_JOB_NAME}" \
  --engine-log "results/${HARNESS_JOB_NAME}-prefill.log" --engine-log "results/${HARNESS_JOB_NAME}-decode.log" \
  --transport --collected "results/${HARNESS_JOB_NAME}-collected"
```

For an aggregated engine there is one engine log and no transport check:

```bash
kubectl logs deploy/my-engine -c sglang --tail=-1 > "results/${HARNESS_JOB_NAME}-engine.log"
python3 5.collect.py --runs "results/${HARNESS_JOB_NAME}" --output "results/${HARNESS_JOB_NAME}-collected"
python3 e2e_check.py --results "results/${HARNESS_JOB_NAME}" \
  --engine-log "results/${HARNESS_JOB_NAME}-engine.log" --collected "results/${HARNESS_JOB_NAME}-collected"
```

`e2e_check.py` prints one JSON line per check and ends with `{"result": "PASS"}` or `{"result": "FAIL"}`, exiting non-zero on a failure:

| Check | Passes when |
|---|---|
| `harness` | `harness.json` records the `traffic` and `ramp` steps (and `verify-transport` with `--transport`), each with exit status 0 |
| `completed` | There is a `<rate>-measured.json` for every rate in the ramp step's `--rates`, and in each one planned, sent and completed calls are equal and above zero |
| `jsonl` | Each `<rate>-measured.jsonl` has one line per call record in the same order and with the same `ok`, every `rid` is unique across the run, and every completed call has every field filled (`engine_request_id` and `cached_tokens` only with `--require-field`) with `scheduled_send_unix_s` ≤ `actual_send_unix_s` (+0.5 s) ≤ `first_token_unix_s` ≤ `end_unix_s` |
| `join` | Every completed call's join key appears in each `--engine-log` as a whole name: the request id the engine reported (`engine_request_id`, vLLM), else the `rid`; no key is a whole name inside another key |
| `transport` | `verify-transport.json` has `status` `VALIDATED` and `rdma_counter_delta_bytes` above zero |
| `collected` | `summary.csv` has exactly one row for each measured file, matched by file name, and `qualified-rates.json` is not empty |

`kubectl logs` returns the container's current log file only. With the kubelet's default rotation at 10 MiB, a long ramp at a high rate can rotate the engine log before it is saved, and `join` then reports the early calls as missing; save the logs right after the Job, or keep the ramp short for this check.

## What it writes

| File | Content |
|---|---|
| `traffic.json` | The generated tasks |
| `<rate>-warmup.json`, `<rate>-measured.json` | Unchanged from the laptop path; `5.collect.py` reads these |
| `<rate>-measured.jsonl` | One line per planned call: `rid`, task and turn, `ok`/`error`, `http_status`, token counts, TTFT/TPOT/latency, and `scheduled_send_unix_s`, `actual_send_unix_s`, `first_token_unix_s`, `end_unix_s` |
| `ramp-summary.jsonl` | The per-rate summary lines printed by `4.ramp.py` |
| `verify-transport.json` | Only with `VERIFY_SELECTOR`: launch plans read from each engine process, installed versions, EFA counter deltas and `status` |
| `harness.json` | Each driver step's command, exit status and duration, and whether all succeeded |

Each call's `rid` is unique per run, task and turn. It is sent in the `/generate` body, which SGLang prints on its `--log-requests` lines, and as the `X-Request-Id` header, which sgl-router prints as `request_id=` on its access lines:

```bash
RID=$(head -1 "results/${HARNESS_JOB_NAME}/0.5-measured.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin)["rid"])')
grep -m2 "$RID" "results/${HARNESS_JOB_NAME}-prefill.log" "results/${HARNESS_JOB_NAME}-decode.log"
```

A staged checkpoint whose `tokenizer_config.json` names a tokenizer class that only its serving engine registers (Amazon Ergo's names `ErgoTokenizer`) is loaded from its `tokenizer.json`, which carries the vocabulary and special tokens, so the token IDs match the engine's. No remote code runs.

With `harness-verify-rbac.yaml` applied, the Job's ServiceAccount can read pods and exec into them in its own namespace; that is what `7.verify-transport.py` needs for the launch-plan checks and counter snapshots. The driver downloads kubectl only for that check and refuses it unless its SHA-256 matches the one pinned in `harness-job.yaml`. Delete the Job, its RBAC, the counter reader and the ConfigMap when done:

```bash
kubectl delete job "${HARNESS_JOB_NAME}" --ignore-not-found
kubectl delete serviceaccount,role,rolebinding aim345-harness --ignore-not-found
kubectl delete configmap aim345-harness
kubectl delete daemonset efa-counter-reader
```
