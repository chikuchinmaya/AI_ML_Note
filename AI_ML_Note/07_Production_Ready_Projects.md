# Production readiness projects

These projects combine Python, ML and cloud operations. The first includes a working local inference example. The other two are build specifications with acceptance tests. Use synthetic data and keep credentials outside Git.

## Project 1 — Serve a trained model

**Goal.** Accept 64 grayscale pixels and predict whether the image represents a nine. Run the training script from guide 04 first. Install FastAPI, Pydantic 2 and Uvicorn in that environment. Save this block as predict.py beside digits.joblib.

```python
from pathlib import Path
from typing import Annotated
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

model = joblib.load(Path(__file__).with_name("digits.joblib"))
if model.n_features_in_ != 64:
    raise RuntimeError("Unexpected input schema")
app = FastAPI()

Pixel = Annotated[int, Field(ge=0, le=16, strict=True)]

class Image(BaseModel):
    pixels: list[Pixel] = Field(min_length=64, max_length=64)

@app.get("/live")
def live():
    return {"alive": True}

@app.get("/ready")
def ready():
    return {"ready": True}

@app.post("/predict")
def predict(image: Image):
    result = model.predict([image.pixels])[0]
    return {"is_nine": bool(result)}
```

Run **python -m uvicorn predict:app**. The process fails during import if the artifact is absent or incompatible with the feature count. Readiness is static after startup in this lab. For hot reloads, track the active model state explicitly.

### Verify the contract

Install httpx and run this block in a separate script beside predict.py. It compares an API response to the saved pipeline, then checks invalid lengths and intensity values.

```python
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits
from predict import app, model

client = TestClient(app)
sample = load_digits().data[0].astype(int).tolist()
response = client.post("/predict", json={"pixels": sample})
assert response.status_code == 200
assert response.json()["is_nine"] == bool(model.predict([sample])[0])
for bad in [sample[:-1], [17] * 64]:
    assert client.post("/predict", json={"pixels": bad}).status_code == 422
```

This verifies serving consistency. Evaluate real accuracy on held-out labeled examples. Before release, exercise concurrent requests, restrict access, record the artifact version, test a failed rollout and document recovery. Use guide 06 to package the service.

## Project 2 — A runbook assistant for DevOps

**User request.** “My ECS task keeps restarting. Which checks should I perform first?”

```mermaid
flowchart LR
    A[Approved runbooks] --> B[Chunk by heading]
    B --> C[(Embeddings and metadata)]
    D[Authenticated question] --> E[Filter by permitted documents]
    E --> C
    C --> F[Retrieve evidence]
    F --> G[Answer with source references]
```

1. Write three synthetic runbooks covering memory exhaustion, failed health checks and image pulls. Assign document IDs, revisions and team access.
2. Build an ingestion command that stores section text, vector, revision, team and source ID. Replace stale sections on update.
3. Implement POST /ask. Resolve access from the authenticated identity. Retrieve permitted chunks, then ask the model to cite section IDs. Validate returned IDs against the retrieved set.
4. Return an explicit insufficient-evidence answer when support is missing. Keep the assistant read-only.
5. Build an evaluation set with expected evidence IDs, including paraphrases, ambiguous symptoms and unauthorized requests.

| Test | Evidence required |
|---|---|
| Memory question | Memory section appears in retrieved results and supports the answer |
| Unspecified restart | Assistant asks for stopped reason or logs before claiming a cause |
| Restricted runbook | No restricted text or title reaches the prompt or response |
| Updated procedure | Current revision replaces the previous instruction |
| Provider timeout | Controlled failure with a request ID |

**Portfolio evidence.** Compare retrieval at K = 3 and K = 5 on the same questions. Publish measured recall, unsupported claims, latency and cost per answer. Include a failure example and the change that fixed it.

## Project 3 — Contact center transcript review

**Goal.** Turn synthetic call transcripts into a review queue. Keep a human reviewer responsible for final quality decisions.

1. A FastAPI endpoint accepts a synthetic transcript reference and returns a job ID with HTTP 202. Store job state in PostgreSQL.
2. Queue a work item. Use a unique key combining transcript ID, revision and rubric version to prevent duplicate results on retries.
3. A worker processes redacted text and returns a structured summary, category, supporting line references and uncertainty flag.
4. Validate the referenced lines and verify that each quote matches its source. Route uncertain or unsupported findings to human review.
5. Store reviewer feedback and compare it against candidate prompt versions before promotion. Monitor queue age, failures, reviewer disagreement and processing time.

**Failure drill.** Stop a worker after it saves the result but before it acknowledges the message. Redelivery should find the existing result and finish without duplicating it. Test malformed output, unavailable storage and repeated timeouts separately.

## Release review for all three

- [ ] A new contributor can reproduce the environment and run the tests.
- [ ] Versioned sample inputs and expected outputs are free of private information.
- [ ] Authentication, authorization, input limits and failure handling have integration tests.
- [ ] A dashboard shows latency, errors, cost and a task-specific quality metric.
- [ ] The team has rehearsed rollback and verified recovery with a known request.
- [ ] The project README distinguishes measured results from planned improvements.

For an interview, walk through a single request, name each dependency, show a failure and explain how you detected and recovered from it.
