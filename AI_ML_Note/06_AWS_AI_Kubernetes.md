# Deploying AI services on AWS and Kubernetes

Use this lab with the stateless prediction API in guide 07. Run a local container first. Cloud deployment requires your own account, permissions, network, registry and cluster. Cloud resources can incur charges.

```mermaid
flowchart TD
    G[Git and CI] --> E[Amazon ECR]
    E --> S[ECS service or EKS deployment]
    U[Caller] --> L[HTTPS load balancer]
    L --> S
    S --> M[CloudWatch metrics and logs]
    S --> D[Optional private database]
```

## Package the prediction service

Put the Dockerfile next to predict.py and the trusted digits.joblib produced by guide 04. In the same clean training environment, install FastAPI and Uvicorn and export installed versions with **python -m pip freeze > requirements.txt**. Remove local path dependencies and verify a clean rebuild. Match the Python version used for training. This example assumes Python 3.11.

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY predict.py digits.joblib ./
USER 10001
EXPOSE 8000
CMD ["python","-m","uvicorn","predict:app","--host","0.0.0.0","--port","8000"]
```

```bash
docker build -t digits:v1 .
docker run --rm -p 127.0.0.1:8000:8000 digits:v1
```

From another terminal run **curl -f http://127.0.0.1:8000/ready**. The model loads once per worker. Measure memory before increasing worker count. Match the image architecture to the runtime, especially on Graviton.

## Publish to an existing ECR repository

These Bash commands assume an authenticated AWS CLI and an existing digits repository in Mumbai. Verify the account before pushing. Use a unique release tag for each build.

```bash
set -euo pipefail
region=ap-south-1
account=$(aws sts get-caller-identity --query Account --output text)
registry="$account.dkr.ecr.$region.amazonaws.com"
aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "$registry"
docker tag digits:v1 "$registry/digits:v1"
docker push "$registry/digits:v1"
```

## Route A — ECS on Fargate

1. Create a task definition with the image digest, port 8000, CPU, memory and log configuration. The execution role supports image pulls and logging. The task role grants application access to resources such as an approved S3 prefix if needed.
2. Place tasks in private subnets. Provide routes to ECR, S3 and logs via appropriate endpoints or outbound networking. A third-party model API may require separate outbound connectivity.
3. Use an IP target group with /ready. Permit the load balancer to reach the task port. Protect external access with HTTPS and authentication before exposing the lab.
4. Create a service, configure rollback and monitor deployments. Inspect stopped task reasons, image architecture, memory, startup logs and target health if tasks restart.

## Route B — Kubernetes on EKS

Save as digits.yaml. Replace IMAGE_URI with the ECR image reference, preferably pinned by digest. Use a development namespace named ai-lab and verify the cluster context. Nodes need permission to pull the image. The following resource values are starting estimates.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: digits
spec:
  replicas: 2
  selector:
    matchLabels: {app: digits}
  template:
    metadata:
      labels: {app: digits}
    spec:
      containers:
        - name: api
          image: IMAGE_URI
          ports:
            - containerPort: 8000
          resources:
            requests: {cpu: 250m, memory: 256Mi}
            limits: {cpu: "1", memory: 768Mi}
          startupProbe:
            httpGet: {path: /ready, port: 8000}
            failureThreshold: 30
            periodSeconds: 5
          readinessProbe:
            httpGet: {path: /ready, port: 8000}
            periodSeconds: 5
          livenessProbe:
            httpGet: {path: /live, port: 8000}
            periodSeconds: 10
---
apiVersion: v1
kind: Service
metadata:
  name: digits
spec:
  selector: {app: digits}
  ports:
    - port: 80
      targetPort: 8000
```

```bash
kubectl config current-context
kubectl -n ai-lab apply -f digits.yaml
kubectl -n ai-lab rollout status deployment/digits
kubectl -n ai-lab get pods
kubectl -n ai-lab port-forward service/digits 8080:80
```

Run **curl -f http://127.0.0.1:8080/ready** in another terminal. The service is internal. Startup allows time for initialization. Readiness removes unready pods from regular service traffic. Repeated liveness failures trigger restarts. Avoid tying liveness to an external provider outage.

| Symptom | Inspect first |
|---|---|
| ImagePullBackOff | Image reference, node permissions and network |
| Pending | Pod events, requests and available capacity |
| OOMKilled | Peak memory, model copies and limits |
| CrashLoopBackOff | Previous logs, entrypoint and artifact compatibility |
| No service responses | Selectors, endpoints, readiness and target port |

**Recovery drill.** In a disposable lab with a previous working revision, run **kubectl -n ai-lab rollout undo deployment/digits**. Verify rollout status and a known prediction. Rollback of a Deployment leaves external databases and indexes unchanged. Clean up lab objects with **kubectl -n ai-lab delete -f digits.yaml**. Review cluster, networking, load balancer and registry costs separately.

[AWS ECS roles](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ecs-iam-role-overview.html) · [Kubernetes probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/)
