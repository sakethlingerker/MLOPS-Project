import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as fastapi_app_module  # noqa: E402
from src.components.data_transformation import DataTransformation  # noqa: E402
from src.components.data_validation import DataValidation  # noqa: E402
from src.constants import APP_HOST, APP_PORT, MODEL_BUCKET_NAME, SCHEMA_FILE_PATH, TARGET_COLUMN  # noqa: E402
from src.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact  # noqa: E402
from src.entity.config_entity import DataTransformationConfig, DataValidationConfig  # noqa: E402
from src.entity.estimator import MyModel  # noqa: E402
from src.pipline.prediction_pipeline import VehicleData  # noqa: E402
from src.utils.main_utils import read_yaml_file  # noqa: E402


def _synthetic_raw_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "id": 1,
            "Gender": "Male",
            "Age": 34,
            "Driving_License": 1,
            "Region_Code": 28.0,
            "Previously_Insured": 0,
            "Vehicle_Age": "< 1 Year",
            "Vehicle_Damage": "Yes",
            "Annual_Premium": 32000.0,
            "Policy_Sales_Channel": 26.0,
            "Vintage": 120,
            "Response": 1,
        },
        {
            "id": 2,
            "Gender": "Female",
            "Age": 45,
            "Driving_License": 1,
            "Region_Code": 8.0,
            "Previously_Insured": 1,
            "Vehicle_Age": "> 2 Years",
            "Vehicle_Damage": "No",
            "Annual_Premium": 28000.0,
            "Policy_Sales_Channel": 152.0,
            "Vintage": 200,
            "Response": 0,
        },
    ])


def test_schema_yaml_and_constants():
    schema = read_yaml_file(str(ROOT / SCHEMA_FILE_PATH))
    for key in ("columns", "numerical_columns", "categorical_columns", "num_features", "mm_columns", "drop_columns"):
        assert key in schema
    assert TARGET_COLUMN == "Response"
    assert APP_HOST == "0.0.0.0"
    assert APP_PORT == 5000
    assert MODEL_BUCKET_NAME == "my-mlops-bucket-dev"


def test_data_validation_checks_columns_on_synthetic_df(tmp_path):
    df = _synthetic_raw_df()
    ing_art = DataIngestionArtifact(
        trained_file_path=str(tmp_path / "train.csv"),
        test_file_path=str(tmp_path / "test.csv"),
    )
    dv = DataValidation(ing_art, DataValidationConfig())

    assert dv.validate_number_of_columns(df) is True
    assert dv.is_column_exist(df) is True
    assert dv.validate_number_of_columns(df.drop(columns=["Age"])) is False
    assert dv.is_column_exist(df.drop(columns=["Gender"])) is False


def test_data_transformation_and_my_model_predict():
    dt = DataTransformation(
        DataIngestionArtifact("train.csv", "test.csv"),
        DataTransformationConfig(),
        DataValidationArtifact(True, "", "report.yaml"),
    )
    raw = _synthetic_raw_df().drop(columns=["Response", "id"])
    transformed = dt._map_gender_column(raw.copy())
    transformed = dt._create_dummy_columns(transformed)
    transformed = dt._rename_columns(transformed)

    preprocessor = dt.get_data_transformer_object()
    X_arr = preprocessor.fit_transform(transformed)
    assert X_arr.shape[0] == 2

    dummy = DummyClassifier(strategy="most_frequent").fit(X_arr, np.array([1, 0]))
    model = MyModel(preprocessing_object=preprocessor, trained_model_object=dummy)

    vehicle = VehicleData(
        Gender=1,
        Age=34,
        Driving_License=1,
        Region_Code=28.0,
        Previously_Insured=0,
        Annual_Premium=32000.0,
        Policy_Sales_Channel=26.0,
        Vintage=120,
        Vehicle_Age_lt_1_Year=1,
        Vehicle_Age_gt_2_Years=0,
        Vehicle_Damage_Yes=1,
    )
    df_in = vehicle.get_vehicle_input_data_frame()
    for col in ("Vehicle_Age_lt_1_Year", "Vehicle_Age_gt_2_Years", "Vehicle_Damage_Yes"):
        assert col in df_in.columns
    preds = model.predict(df_in)
    assert len(preds) == 1


def test_fastapi_routes_render_and_predict(monkeypatch):
    class StubClassifier:
        def predict(self, dataframe):
            return [1]

    monkeypatch.setattr(fastapi_app_module, "VehicleDataClassifier", StubClassifier)

    client = TestClient(fastapi_app_module.app)
    get_resp = client.get("/")
    assert get_resp.status_code == 200
    assert "Vehicle Insurance Prediction" in get_resp.text

    post_resp = client.post(
        "/",
        data={
            "Gender": "1",
            "Age": "34",
            "Driving_License": "1",
            "Region_Code": "28.0",
            "Previously_Insured": "0",
            "Annual_Premium": "32000.0",
            "Policy_Sales_Channel": "26.0",
            "Vintage": "120",
            "Vehicle_Age_lt_1_Year": "1",
            "Vehicle_Age_gt_2_Years": "0",
            "Vehicle_Damage_Yes": "1",
        },
    )
    assert post_resp.status_code == 200
    assert "Response-Yes" in post_resp.text
