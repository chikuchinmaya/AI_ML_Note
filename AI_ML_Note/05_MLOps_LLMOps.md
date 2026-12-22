# MLOps and LLMOps

An API can return HTTP 200 while its predictions get worse. Release tests need to measure the decisions that matter to users. Start with the digit classifier and then apply the same discipline to a document assistant.

## Know what changed

| Release input | Predictive ML service | Document assistant |
|---|---|---|
| Data | Training snapshot and label definition | Document versions, permissions and index |
| Model | Fitted pipeline, features, threshold | Provider model ID, embedding model, prompt and tools |
| Evaluation | F1, recall and slices | Retrieval recall, supported claims, refusals and task success |
| Runtime | Latency, errors, feature drift | Latency, token use, cost and tool failures |

```mermaid
flowchart LR
    A[Version inputs] --> B[Train or configure]
    B --> C[Evaluate candidate]
    C --> D{Checks pass?}
    D -->|No| E[Investigate]
    D -->|Yes| F[Canary release]
    F --> G[Monitor]
    G --> H[Promote or roll back]
```

## Lab 1 — Record an experiment

After running the classifier in guide 04, install MLflow and run this optional block in the same script. Use an experiment name dedicated to the lab.

```python
import mlflow
mlflow.set_experiment("digits-lab")
with mlflow.start_run() as run:
    mlflow.log_params({"seed": 42, "target": 9, **search.best_params_})
    mlflow.log_metric("validation_f1", search.best_score_)
    mlflow.log_artifact("digits.joblib")
    print(run.info.run_id)
```

Tracking records the experiment. A model registry organizes named versions and their lineage. To register a model, log it in a supported model format and use a configured registry. Uploading a joblib file alone only stores an artifact. Record the Git commit, dataset version, dependency lock and evaluation report alongside each release.

## Lab 2 — Stop a bad assistant release

Prepare a small benchmark. For a cancellation question, require the current cancellation policy. For an unavailable route, require an uncertainty response. For a restricted account, require zero unauthorized disclosures. Add paraphrases to each category.

The following example evaluates synthetic scores. Replace the values and limits with measurements and approved service objectives.

```python
def failures(result):
    checks = {
        "retrieval": result["recall_at_5"] >= 0.85,
        "grounding": result["supported_claim_fraction"] >= 0.95,
        "privacy": result["unauthorized_disclosures"] == 0,
        "latency": result["p95_ms"] <= 2000,
    }
    return [name for name, passed in checks.items() if not passed]

candidate = dict(recall_at_5=0.91, supported_claim_fraction=0.96,
                 unauthorized_disclosures=0, p95_ms=2300)
assert failures(candidate) == ["latency"]
```

In CI, exit with a nonzero status when failures returns any names. Missing reports should block promotion. Check sample counts and review sensitive failures individually. An average can hide poor performance on a language or customer group.

## Release and rollback

1. Jenkins runs unit and contract tests, then compares candidate and baseline on identical evaluation cases. Run repeated trials for variable outputs.
2. Store the container digest and matching model, prompt, index and config versions in a release manifest.
3. Send a small share of eligible traffic to the candidate. Compare errors, quality, latency and cost over a defined observation window.
4. If the assistant slows down, trace retrieval time, model time and retries separately. Roll traffic back to a known compatible release if objectives fail.
5. Preserve the unsuccessful run for diagnosis. A changed embedding model can require rebuilding the index and switching the query encoder together.

## Interview scenario

**Traffic looks normal but prediction quality dropped.** Compare missing fields, category frequencies and score distributions against the training baseline. Input drift means the distribution changed. Concept drift means the relationship between features and labels changed. Review delayed labels to determine whether accuracy actually fell before deciding to retrain.

**Practice.** Modify the sample so latency passes but one unauthorized disclosure occurs. Expect privacy to block release. Then write a rollback record containing the previous model and index IDs, trigger, owner and recovery check.

[MLflow registry concepts](https://mlflow.org/docs/latest/ml/model-registry/)
