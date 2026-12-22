# MLOps Project - Vehicle Insurance Data Pipeline

An end-to-end MLOps pipeline for vehicle insurance cross-sell prediction featuring MongoDB Atlas ingestion, schema validation, feature transformation, Random Forest training, AWS S3 model registry/evaluation, a FastAPI prediction UI, and Docker/GitHub Actions CI/CD deployment to AWS ECR & EC2.

---

## 🏗️ 6-Stage Training Pipeline (`src/pipline/training_pipeline.py`)

1. **Data Ingestion** (`src/components/data_ingestion.py`): Pulls records from MongoDB (`Proj1` / `Proj1-Data`) via `src/data_access/proj1_data.py`, stores `feature_store/data.csv`, and splits into `train.csv` / `test.csv`.
2. **Data Validation** (`src/components/data_validation.py`): Validates column counts and required numerical/categorical columns against `config/schema.yaml`.
3. **Data Transformation** (`src/components/data_transformation.py`): Maps `Gender`, encodes vehicle age/damage dummies, scales features with `StandardScaler` + `MinMaxScaler`, and applies `SMOTEENN` strictly to the training split (leaving test data untouched).
4. **Model Trainer** (`src/components/model_trainer.py`): Trains `RandomForestClassifier`, verifies `MODEL_TRAINER_EXPECTED_SCORE` (`0.6`), and packages `MyModel(preprocessing_object, trained_model_object)`.
5. **Model Evaluation** (`src/components/model_evaluation.py`): Compares F1 against any existing production model in S3 (`my-mlops-bucket-dev`, `us-east-1`).
6. **Model Pusher** (`src/components/model_pusher.py`): Uploads accepted models to S3 via `src/cloud_storage/aws_storage.py` and `src/entity/s3_estimator.py`.

---

## 🛠️ Local Setup & Commands

1. **Create environment & install dependencies** (Python 3.10):
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Configure required environment variables**:
   - `MONGODB_URL`: MongoDB Atlas connection string
   - `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`: IAM credentials for S3 model storage (`MODEL_BUCKET_NAME = "my-mlops-bucket-dev"`, region `us-east-1`)
3. **Run the 6-stage training pipeline**:
   ```bash
   python demo.py
   ```
4. **Run the FastAPI web app** (`http://localhost:5000`):
   ```bash
   python app.py
   ```
   - `GET /`: Prediction form UI (`templates/vehicledata.html`)
   - `POST /`: Predicts `Response-Yes` / `Response-No` via `VehicleDataClassifier` (loads `model.pkl` from S3)
   - `GET /train`: Triggers `TrainPipeline().run_pipeline()`
5. **Run unit tests**:
   ```bash
   python -m pytest -v
   ```

---

## 🐳 Docker & AWS Deployment (`ECR` + `EC2` + `S3`)

- **Dockerfile**: Uses `python:3.10-slim`, installs `requirements.txt`, exposes port `5000`, and starts `python3 app.py`.
- **GitHub Actions CI**: `.github/workflows/ci.yml` runs `pytest -v` on pushes and PRs to `main`.
- **GitHub Actions CD (`.github/workflows/aws.yaml`)**:
  - Builds and pushes the Docker image to Amazon ECR on `main` pushes.
  - Deploys the container on a self-hosted EC2 runner (`-p 5000:5000`), forwarding `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, and `MONGODB_URL` from GitHub Secrets (`ECR_REPO` is also required for the ECR repository name).
  - Open inbound TCP port **`5000`** on the EC2 security group and access `http://<ec2-public-ip>:5000`.
