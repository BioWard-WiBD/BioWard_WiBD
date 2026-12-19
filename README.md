This directory contains the technical documentation, architecture diagrams, API reference, and test validation results for the **BioWard** Medical Identity Theft Investigation platform.

## Contents

### Documentation & Architecture

- [`AGENT_ORCHESTRATION.md`](https://github.com/denizeavci/BioWard/blob/main/AGENT_ORCHESTRATION.md) — Documentation of the custom `OrchestratorAgent` framework, CMIA/SB 1120/AB 3030 guardrails, and tool integrations.
- [`BACKEND_FRAMEWORK.md`](https://github.com/denizeavci/BioWard/blob/main/BACKEND_FRAMEWORK.md) — Documentation of the FastAPI backend, HMAC-SHA256 authentication, RBAC, and SQLite persistence.
- [`API_REFERENCE.md`](https://github.com/denizeavci/BioWard/blob/main/API_REFERENCE.md) — HTTP endpoint reference, authorized roles, and request/response schemas.
- [`TEST_RESULTS.md`](https://github.com/denizeavci/BioWard/blob/main/TEST_RESULTS.md) — Actual `pytest` execution results (41/41 passed) mapped to required workflows.
- [`agent_workflow.mmd`](https://github.com/denizeavci/BioWard/blob/main/agent_workflow.mmd) — Mermaid diagram of the agent orchestration workflow, decision pathways, and human oversight checkpoints.
- [`backend_architecture.mmd`](https://github.com/denizeavci/BioWard/blob/main/backend_architecture.mmd) — Mermaid diagram illustrating the backend architecture, system components, and data flow.

### Core Source Code (`src/`)

- [`__init__.py`](src/__init__.py) — Initializes the BioWard Python package.
- [`agents.py`](src/agents.py) — Core agent orchestration logic responsible for coordinating fraud investigations, evaluating evidence, enforcing guardrails, and determining escalation pathways.
- [`app.py`](src/app.py) — FastAPI application implementation connecting the agent framework to external interfaces through HTTP endpoints.
- [`auth.py`](src/auth.py) — Authentication and authorization mechanisms, including HMAC-SHA256 request verification and role-based access control (RBAC).
- [`main.py`](src/main.py) — Primary entry point for initializing and executing the BioWard backend or agent framework.
- [`storage.py`](src/storage.py) — Data persistence layer responsible for managing investigation records, case states, and audit trails through SQLite.
- [`tools.py`](src/tools.py) — Agent tool implementations and integrations supporting evidence retrieval, verification, and investigation workflows.

### Testing & Validation (`tests/`)

- [`test_api.py`](tests/test_api.py) — Automated `pytest` test suite validating API functionality, authentication, authorization, error handling, and critical investigation workflows.

### Configuration & Setup

- [`.env.template`](.env.template) — Environment variable configuration template outlining the settings and credentials required to run BioWard without exposing sensitive information.
- [`.gitignore`](.gitignore) — Defines files excluded from version control to help prevent sensitive credentials, local databases, and development artifacts from being committed.
- [`requirements.txt`](requirements.txt) — List of Python dependencies required to install and execute the BioWard framework.
- [`README.md`](README.md) — Project overview, objectives, architecture, installation instructions, and repository navigation.
## Relationship Between Frameworks

The **Backend Framework** (`src/app.py`, `src/auth.py`, `src/storage.py`) serves as the secure, role-gated HTTP and persistence layer for the three Base44 portals (Pharmacist, Patient, Administrator). When a Pharmacist submits an incident report via `POST /cases`, the backend invokes the **Agent Orchestration Framework** (`src/agents.py`, `src/tools.py`) to validate completeness, gather synthetic evidence, build a CMIA-redacted payload, and enforce human-in-the-loop approval and emergency halt controls.

## Reproducing the Project

```bash
# Activate virtual environment
source .venv/bin/activate

# Run automated tests
python -m pytest -v

# Run standalone agent demo scenarios
python src/main.py
```

## WiBD Presentation Link
https://docs.google.com/presentation/d/1qcKew07-8cL9IzSUtqzZErrbcaXb3aRSU6jSBjXt1_8/edit?usp=sharing
