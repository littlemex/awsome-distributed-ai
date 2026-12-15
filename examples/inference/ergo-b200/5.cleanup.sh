#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
#
# Remove everything steps 2 to 4 created in the namespace: the engines, the
# router, the harness Job, its ConfigMap and RBAC, the EFA counter readers and
# the weight stagers. Reads no other setting: everything carries one of the
# labels below. The weights staged on the nodes' NVMe stay where they are, so
# a later ./2.stage-model.sh skips the copy; remove <NVME_HOST_PATH>/models on
# the nodes to free that space.
#
# Usage:
#   ./5.cleanup.sh

set -euo pipefail
NAMESPACE=${NAMESPACE:-$(kubectl config view --minify -o jsonpath='{..namespace}')}
NAMESPACE=${NAMESPACE:-default}
k() { kubectl -n "$NAMESPACE" "$@"; }
echo "5.cleanup.sh: deleting in context $(kubectl config current-context), namespace $NAMESPACE" >&2

k delete deployment,service -l app=ergo-b200 --ignore-not-found
k delete deployment,service,serviceaccount,role,rolebinding -l app=ergo-b200-router --ignore-not-found
k delete job -l app=ergo-harness --ignore-not-found
k delete serviceaccount,role,rolebinding -l app=ergo-harness --ignore-not-found
k delete configmap ergo-harness --ignore-not-found
k delete daemonset efa-counter-reader --ignore-not-found
k delete daemonset -l app=model-stager --ignore-not-found
pods='app in (ergo-b200, ergo-b200-router, ergo-harness, efa-counter-reader, model-stager)'
if [ -n "$(k get pods -l "$pods" -o name)" ]; then
    k wait --for=delete pod -l "$pods" --timeout=10m
fi
