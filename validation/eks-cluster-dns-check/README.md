# EKS in-cluster DNS check

A one-shot Kubernetes Job that checks that pods on an Amazon EKS cluster can resolve the
Kubernetes API service through the cluster DNS (CoreDNS). Run it after creating a cluster or
changing its networking, before starting distributed jobs whose workers find each other by
service name.

## Prerequisites

- An EKS cluster and `kubectl` pointed at it.
- Permission to create a Job in one namespace. The Job needs no GPU, no privileges and no
  cluster-scoped objects; it runs as a non-root user and pulls `busybox:1.37.0` from Amazon ECR Public.

## Run

```bash
export NAMESPACE=default
kubectl apply -n "$NAMESPACE" -f validation/eks-cluster-dns-check/kubernetes/dns-check-job.yaml
kubectl wait -n "$NAMESPACE" --for=condition=complete job/dns-check --timeout=300s
kubectl logs -n "$NAMESPACE" job/dns-check
```

The last line is `DNS_CHECK PASS kubernetes.default.svc.cluster.local` when DNS works and
`DNS_CHECK FAIL ...` (with the Job failing) when it does not.

## Clean up

```bash
kubectl delete -n "$NAMESPACE" -f validation/eks-cluster-dns-check/kubernetes/dns-check-job.yaml
```

The Job also removes itself 10 minutes after it finishes (`ttlSecondsAfterFinished`).
