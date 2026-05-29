# Account Sharing and Impersonation Detection Using Keystroke Dynamics and Machine Learning

This graduation project verifies user identity from typing behavior and detects account sharing or impersonation attempts. It includes a FastAPI backend, SQLite persistence, Scikit-learn training pipeline, dataset preprocessing utilities, and a browser dashboard for enrollment, capture, verification, continuous authentication, and analytics.

## Features

- User registration and enrollment.
- Browser keystroke capture with key down and key up timestamps.
- Feature extraction: hold time, flight time, press-press latency, release-press latency, digraph aggregates, typing speed.
- Model training with Random Forest, SVM, and MLP Neural Network.
- Automatic best-model selection by evaluation accuracy.
- Identity verification with `Genuine User`, `Suspicious User`, and `Impersonation Detected` decisions.
- Continuous authentication checks during a session.
- Metrics: accuracy, FAR, FRR, EER, confusion matrix.
- Visual analytics for model comparison, FAR/FRR, user profiles, and feature importance.
- CMU and KeyRecs preprocessing support.

## Project Structure

```text
app/
  api/          REST routes
  core/         settings and logging
  db/           SQLite access and repositories
  ml/           feature extraction, training, datasets
  schemas/      Pydantic models
web/            HTML, CSS, JavaScript frontend
scripts/        utility commands
docs/           API docs, schema, architecture, report outline
tests/          focused tests
data/           SQLite database location
artifacts/      trained model and profile artifacts
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/init_db.py
```

## Run

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the application.

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## Deploy on Render with Docker

The repository includes a `Dockerfile` and `render.yaml` for Render deployment.

1. Push the project to GitHub.
2. In Render, create a new Web Service from the repository.
3. Select Docker as the runtime/environment.
4. Render will provide the `PORT` environment variable automatically.
5. Keep these environment variables if you want the same paths as the Docker image:

```text
KEYSTROKE_DATABASE_PATH=/var/data/keystroke.db
KEYSTROKE_ARTIFACTS_DIR=/var/data/artifacts
```

For persistent SQLite data on Render, add a persistent disk mounted at `/var/data`.

## Recommended Demo Flow

1. Register at least two users.
2. Collect at least three typing samples per user using the same phrase.
3. Run training from the dashboard or via `POST /train`.
4. Verify one user normally.
5. Ask another person to type as the same username to show suspicious or impersonation behavior.
6. Open Results & Analytics to show model comparison, FAR/FRR/EER, attempts, and feature importance.

## Dataset Preprocessing

CMU:

```powershell
python scripts/preprocess_datasets.py --dataset cmu --input data\cmu.csv --output data\cmu_processed.csv
```

KeyRecs:

```powershell
python scripts/preprocess_datasets.py --dataset keyrecs --input data\keyrecs.csv --output data\keyrecs_processed.csv
```

## Academic Deliverables

- API documentation: [docs/api.md](docs/api.md)
- Database schema: [docs/schema.sql](docs/schema.sql)
- Architecture diagram: [docs/architecture.md](docs/architecture.md)
- Final report structure: [docs/report_structure.md](docs/report_structure.md)
