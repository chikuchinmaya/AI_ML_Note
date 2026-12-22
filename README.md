# Python, AI/ML, GenAI & DevOps Learning Hub

A structured learning repository for developers who want to build, deploy, secure, monitor and maintain AI-powered applications using Python and modern cloud technologies.

## Study notes

| No. | Guide | Focus |
|---|---|---|
| 00 | [AI, ML & GenAI Notes](AI_ML_GenAI_Notes.md) | AI fundamentals, NLP, LLMs, RAG, agents, MCP and GenAI testing |
| 01 | [Advanced Python](01_Advanced_Python.md) | Python development and production coding practices |
| 02 | [FastAPI & Database Integration](02_FastAPI_Database.md) | REST APIs, validation, persistence and testing |
| 03 | [NumPy, Pandas & Scikit-learn](03_NumPy_Pandas_Scikit_Learn.md) | Data processing and practical machine learning |
| 04 | [Model Training & Evaluation](04_Model_Training_Evaluation.md) | Training, validation and model performance |
| 05 | [MLOps & LLMOps](05_MLOps_LLMOps.md) | Model lifecycle, evaluation, monitoring and deployment |
| 06 | [AWS AI Deployment & Kubernetes](06_AWS_AI_Kubernetes.md) | Cloud infrastructure, containers and orchestration |
| 07 | [Production-Ready Projects](07_Production_Ready_Projects.md) | Practical end-to-end project examples and blueprints |

## Recommended learning roadmap

```mermaid
flowchart TD
    A[Advanced Python and SQL] --> B[FastAPI and Databases]
    B --> C[NumPy, Pandas and Scikit-learn]
    C --> D[Model Training and Evaluation]
    D --> E[Deep Learning, NLP and LLMs]
    E --> F[RAG, Agentic AI and MCP]
    F --> G[MLOps and LLMOps]
    G --> H[AWS, Docker and Kubernetes]
    H --> I[Production Projects]
```

| Phase | Suggested duration | Outcome |
|---|---|---|
| 1 | Weeks 1–2 | Write maintainable Python and SQL |
| 2 | Weeks 3–4 | Build and test database-backed APIs |
| 3 | Weeks 5–7 | Prepare data, train and evaluate ML models |
| 4 | Weeks 8–10 | Build LLM, RAG and agent workflows |
| 5 | Weeks 11–12 | Implement evaluation, monitoring and CI/CD |
| 6 | Weeks 13–16 | Deploy and troubleshoot end-to-end projects |

The timeline is illustrative; adjust it to your experience and practice time.

## Technology stack

| Layer | Technologies to explore |
|---|---|
| Programming | Python, SQL |
| Backend | FastAPI, Pydantic, SQLAlchemy, PostgreSQL |
| Machine learning | NumPy, Pandas, scikit-learn |
| Generative AI | LLM APIs, embeddings, vector databases, RAG |
| Agentic AI | LangChain, LangGraph, MCP |
| Testing | Pytest, Requests, Playwright, Ragas, DeepEval, Promptfoo |
| MLOps / LLMOps | MLflow, LangSmith, OpenTelemetry |
| Cloud and DevOps | AWS, Docker, Kubernetes, Terraform, Jenkins, GitHub Actions |

## Reference production architecture

```mermaid
flowchart TD
    U[User or Client] --> A[API Gateway or Load Balancer]
    A --> B[FastAPI Backend]
    B --> C[ML Model or LLM Agent]
    B --> D[(SQL Database)]
    C --> E[LLM Provider]
    C --> F[(Vector Database)]
    C --> G[Authorized External Tools]
    B --> H[Logs, Metrics and Traces]
    C --> H
    J[Git and CI/CD] --> K[Tests and Security Scans]
    K --> L[Container Registry]
    L --> M[AWS ECS or Kubernetes]
    M -. hosts .-> B
```

This is a reference design, not a claim that the repository contains a deployed system.

## Suggested hands-on projects

- [ ] Build a Python REST API with authentication, database integration and automated tests.
- [ ] Train an ML classifier, evaluate its performance and expose predictions through FastAPI.
- [ ] Build a document question-answering RAG application with source citations and evaluation.
- [ ] Build an agent that calls authorized external tools with validated inputs and approval for sensitive actions.
- [ ] Containerize an application and deploy it to AWS with CI/CD, monitoring and rollback.

See the [project guide](07_Production_Ready_Projects.md) for further details.

## How to use this repository

1. Start with the guide that matches your current knowledge.
2. Read the definitions, examples and architecture diagrams.
3. Implement the examples in a local virtual environment.
4. Test your code, including failure scenarios and edge cases.
5. Document your results and revise the concepts before interviews.

### Local Python environment

```bash
python -m venv .venv
```

Windows CMD:

```cmd
.venv\Scripts\activate.bat
```

Linux / macOS / Git Bash (on Linux or macOS):

```bash
source .venv/bin/activate
```

Install the dependencies specified by the example you are running. Never commit API keys, credentials, `.env` files or virtual environments.

## Production readiness checklist

- [ ] Input validation, authentication and authorization
- [ ] Unit, integration and AI evaluation tests
- [ ] Secret management and least-privilege IAM
- [ ] Reproducible dependencies and model versions
- [ ] Container security and CI/CD quality gates
- [ ] Health checks, metrics, logs and distributed tracing
- [ ] Latency, cost, reliability and data privacy checks
- [ ] Deployment rollback and incident response procedures

## Career focus

This repository supports preparation for Python Backend Engineer, AI/ML Engineer, Generative AI Engineer, AI Backend Engineer, MLOps Engineer and DevOps Engineer roles. The goal is to develop both software engineering and AI deployment skills, rather than only learning theory.

## References

- [Python documentation](https://docs.python.org/3/)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [NumPy documentation](https://numpy.org/doc/)
- [Pandas documentation](https://pandas.pydata.org/docs/)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)
- [MLflow documentation](https://mlflow.org/docs/latest/)
- [AWS documentation](https://docs.aws.amazon.com/)
- [Kubernetes documentation](https://kubernetes.io/docs/)
- [Model Context Protocol](https://modelcontextprotocol.io/)

## About

A learning and interview preparation repository maintained by Chinmaya Dalai. The notes are educational resources; examples and reference architectures should be adapted and tested before production use.
