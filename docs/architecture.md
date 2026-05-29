# Project Architecture

```mermaid
flowchart LR
    Browser["HTML/CSS/JavaScript Frontend"] --> API["FastAPI REST API"]
    API --> Extractor["Feature Extraction"]
    Extractor --> DB["SQLite Database"]
    DB --> Trainer["Scikit-learn Training Pipeline"]
    Trainer --> Models["Random Forest / SVM / MLP"]
    Models --> Artifacts["Saved Model + Profiles"]
    API --> Verifier["Identity Verification"]
    Artifacts --> Verifier
    Verifier --> Alerts["Genuine / Suspicious / Impersonation"]
    API --> Metrics["Accuracy, FAR, FRR, EER, Confusion Matrix"]
```

## Modules

- `app/main.py`: FastAPI application, CORS, static frontend mount.
- `app/api/routes.py`: REST endpoints.
- `app/db`: SQLite schema and repository functions.
- `app/ml/features.py`: hold time, flight time, press-press latency, release-press latency, digraph aggregates, typing speed.
- `app/ml/training.py`: Random Forest, SVM, MLP training, model selection, metrics, verification scoring.
- `app/ml/datasets.py`: CMU and KeyRecs preprocessing helpers.
- `web/`: browser interface and visual analytics.
- `scripts/`: database initialization and dataset preprocessing commands.
