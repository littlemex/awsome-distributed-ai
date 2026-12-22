#!/usr/bin/env bash
# Measures the "On a node that joins" table of the ergo-b200 README (MODELEXPRESS=on with STAGE_WEIGHTS=no against MODELEXPRESS=off with the weights staged). Not part of the example; see pull request #14 of this fork.
export AWS_REGION="${AWS_REGION:-}"
export NAMESPACE="${NAMESPACE:?the namespace of the example}"
export INSTANCE_TYPE=p6-b200.48xlarge
export NODE_NAMES="${NODE_NAMES:?four p6-b200.48xlarge node names with the weights staged, comma-separated}"
export NEW_NODE="${NEW_NODE:?a fifth p6-b200.48xlarge node name that has just joined: no pod on it, its instance store not mounted, no weights}"
export MX_SERVER_NODE="${NODE_NAMES%%,*}"
export IMAGE_TAG="${IMAGE_TAG:-ergo-nixl1.6.0-mx0.9.0}"
[ -n "${TOLERATIONS:-}" ] || TOLERATIONS='[{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]'
export TOLERATIONS
[ -n "${ENGINE_IMAGE:-}" ] || [ -z "$AWS_REGION" ] || export ENGINE_IMAGE="$(aws sts get-caller-identity --query Account --output text).dkr.ecr.${AWS_REGION}.amazonaws.com/ergo-sglang@$(aws ecr describe-images --region "$AWS_REGION" --repository-name ergo-sglang --image-ids imageTag="$IMAGE_TAG" --query 'imageDetails[0].imageDigest' --output text)"
export ROUTER_IMAGE=lmsysorg/sgl-router@sha256:461d547638d07c7f6097d4809823239bc932a58b3af869fb3e2a4f548dee969f
export NVME_HOST_PATH=/mnt/k8s-disks/0
export MODEL_NAME=Ergo
export SERVED_MODEL_NAME=amazon-ergo
export KV_CACHE_DTYPE=fp8_e4m3
export MODEL_REPO=Amazon-FMR/Ergo
export MODEL_REVISION=6c3135eb42c8ef2ae46eb693e1a503f57432ff26
export REPO_SHA=4220e82cb67aafc4c5e7f124a45601c5158350e2
export NEWNODE_RESULTS="$HOME/ergo-b200-new-node-results.txt"
(
unset RUN_NAME RESULTS_DIR TRACE MODELEXPRESS SCHEDULE_TIMEOUT STAGE_WEIGHTS $(compgen -v MEASURE_)
WORKDIR="$(mktemp -d)"
trap '[ ! -x "$WORKDIR/repo/examples/inference/sglang/ergo-b200/5.cleanup.sh" ] || (cd "$WORKDIR/repo/examples/inference/sglang/ergo-b200" && ./5.cleanup.sh > /dev/null 2>&1); kubectl -n "$NAMESPACE" delete pod/ergo-new-node-host --ignore-not-found > /dev/null; rm -rf "$WORKDIR"' EXIT
log() { echo "$*" | tee -a "$NEWNODE_RESULTS"; }
now() { date +%s.%N; }
since() { awk -v a="$1" -v b="$(now)" 'BEGIN {printf "%.1f", b - a}'; }
host() { kubectl -n "$NAMESPACE" exec ergo-new-node-host -- nsenter -t 1 -m -u -i -n -p -- sh -c "$1"; }
engine() { env "$@" LAYOUT=agg AGG_REPLICAS=1 TP_SIZE=8 NODE_NAMES="$NEW_NODE" ./3.deploy.sh render | awk 'BEGIN {RS = "\n---\n"} /\nkind: Deployment\n/ && /\n  name: ergo-b200-agg\n/ {print}' | sed 's/^  name: ergo-b200-agg$/  name: ergo-b200-agg-new-node/'; }
ready_s() { kubectl -n "$NAMESPACE" get pods -l app=ergo-b200 -o json | python3 -c 'import datetime, json, sys; t = lambda s: datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp(); p = [p for p in json.load(sys.stdin)["items"] if p["metadata"]["name"].startswith("ergo-b200-agg-new-node-")][0]; c = {x["type"]: t(x["lastTransitionTime"]) for x in p["status"]["conditions"]}; print("pod=%s scheduled_to_ready_s=%d" % (p["metadata"]["name"], c["Ready"] - c["PodScheduled"]))'; }
greedy() { kubectl -n "$NAMESPACE" exec "$1" -c sglang -- python3 -c 'import hashlib, json, sys, urllib.request; r = urllib.request.Request("http://127.0.0.1:30000/v1/completions", json.dumps({"model": sys.argv[1], "prompt": "Explain in three sentences why the sky is blue.", "max_tokens": 96, "temperature": 0}).encode(), {"Content-Type": "application/json"}); print(hashlib.sha256(json.load(urllib.request.urlopen(r, timeout=300))["choices"][0]["text"].encode()).hexdigest()[:16])' "$SERVED_MODEL_NAME"; }
new_node_engine_up() {
    local label=$1 p
    shift
    engine "$@" | kubectl -n "$NAMESPACE" apply -f - > /dev/null
    kubectl -n "$NAMESPACE" rollout status deployment/ergo-b200-agg-new-node --timeout=40m > /dev/null || { log "$label rollout FAIL"; exit 1; }
    p="$(kubectl -n "$NAMESPACE" get pods -l app=ergo-b200 -o name | grep -m 1 ergo-b200-agg-new-node)"
    log "$label $(ready_s) $(python3 measure/mx_report.py "$NAMESPACE" 2> /dev/null | grep "${p#pod/}")"
    log "$label pulled: $(kubectl -n "$NAMESPACE" get events --field-selector involvedObject.name="${p#pod/}",reason=Pulled -o jsonpath='{range .items[*]}{.message}{" | "}{end}')"
    log "$label greedy $(greedy "${p#pod/}")"
    kubectl -n "$NAMESPACE" delete deployment ergo-b200-agg-new-node --wait=true > /dev/null
    kubectl -n "$NAMESPACE" wait "$p" --for=delete --timeout=5m > /dev/null 2>&1
}
rm -f "$NEWNODE_RESULTS"
git clone -q https://github.com/littlemex/awsome-distributed-ai.git "$WORKDIR/repo" && git -C "$WORKDIR/repo" checkout -q "$REPO_SHA" || { log "clone FAIL"; exit 1; }
cd "$WORKDIR/repo/examples/inference/sglang/ergo-b200" || exit 1
log "commit $(git rev-parse HEAD) new node $(kubectl get pods -A --field-selector spec.nodeName="$NEW_NODE" -o name | grep -c .) pods before"
printf '%s\n' 'apiVersion: v1' 'kind: Pod' 'metadata: {name: ergo-new-node-host, labels: {app: ergo-new-node-host}}' 'spec:' "  nodeName: $NEW_NODE" '  hostPID: true' '  restartPolicy: Never' '  tolerations: [{operator: Exists}]' '  containers: [{name: h, image: "python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c", command: [sleep, infinity], securityContext: {privileged: true}, resources: {requests: {cpu: 100m, memory: 128Mi}}}]' | kubectl -n "$NAMESPACE" apply -f - > /dev/null
kubectl -n "$NAMESPACE" wait pod/ergo-new-node-host --for=condition=Ready --timeout=5m > /dev/null || { log "host pod FAIL"; exit 1; }
s=$(now)
host 'set -e; test ! -e /dev/md0 || { echo "md0 exists"; exit 1; }; d=""; for b in $(ls /sys/block); do case $b in nvme*n1) ;; *) continue ;; esac; [ "$(sed "s/ *$//" /sys/block/$b/device/model)" = "Amazon EC2 NVMe Instance Storage" ] || continue; [ -z "$(lsblk -nro MOUNTPOINT /dev/$b | tr -d "\n")" ] || { echo "$b is mounted"; exit 1; }; d="$d /dev/$b"; done; echo "$(echo $d | wc -w) disks"; mdadm --create /dev/md0 --run --level=0 --raid-devices=$(echo $d | wc -w) $d > /dev/null 2>&1; mkfs.ext4 -q -F -E lazy_itable_init=1,lazy_journal_init=1,nodiscard -m 0 /dev/md0; mkdir -p /mnt/k8s-disks/0; mount -o noatime /dev/md0 /mnt/k8s-disks/0' > "$WORKDIR/raid.txt" 2>&1 || { log "raid FAIL $(tail -n 1 "$WORKDIR/raid.txt")"; exit 1; }
log "raid0 $(tail -n 1 "$WORKDIR/raid.txt") -> /dev/md0 at /mnt/k8s-disks/0: $(since "$s") s"
MODELEXPRESS=on LAYOUT=agg AGG_REPLICAS=2 TP_SIZE=8 ./3.deploy.sh apply > "$WORKDIR/agg2.txt" 2>&1 && kubectl -n "$NAMESPACE" rollout status deployment -l 'app in (ergo-b200, ergo-b200-router)' --timeout=70m > /dev/null || { log "agg2 FAIL $(tail -n 1 "$WORKDIR/agg2.txt")"; exit 1; }
for p in $(kubectl -n "$NAMESPACE" get pods -l app=ergo-b200 -o name); do log "serving ${p#pod/} greedy $(greedy "${p#pod/}")"; done
s=$(now)
NODE_NAMES="$NEW_NODE" STAGE_WEIGHTS=no ./2.stage-model.sh "$MODEL_NAME" "$INSTANCE_TYPE" > "$WORKDIR/stage-config.txt" 2>&1 && kubectl -n "$NAMESPACE" rollout status daemonset/model-stager-ergo-config --timeout=20m > /dev/null || { log "stage-config FAIL"; exit 1; }
log "stage-config STAGE_WEIGHTS=no $(since "$s") s: $(kubectl -n "$NAMESPACE" logs -l app=model-stager,model=ergo-config --tail=-1 | grep -m 1 -Eo 'Staged [0-9]+ files.*|Already staged.*')"
new_node_engine_up on MODELEXPRESS=on
s=$(now)
NODE_NAMES="$NODE_NAMES,$NEW_NODE" ./2.stage-model.sh "$MODEL_NAME" "$INSTANCE_TYPE" > "$WORKDIR/stage-full.txt" 2>&1 && kubectl -n "$NAMESPACE" rollout status daemonset/model-stager-ergo --timeout=90m > /dev/null || { log "stage-full FAIL"; exit 1; }
log "stage-full $(since "$s") s: $(kubectl -n "$NAMESPACE" logs -l app=model-stager,model=ergo --tail=-1 | grep -Eo 'Staged [0-9]+ files.*' | head -n 1)"
host 'sync; echo 3 > /proc/sys/vm/drop_caches' && log "drop_caches on the new node"
new_node_engine_up off MODELEXPRESS=off
log "done"
)
