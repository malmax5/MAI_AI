"""Загрузка данных и общий экспериментальный протокол лабораторных работ."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
TEST_SIZE = 0.20

DATASETS = {
    "hr": {
        "kaggle_url": "https://www.kaggle.com/api/v1/datasets/download/jacksonchou/hr-data-for-analytics",
        "filename": "HR_comma_sep.csv",
        "mirror_url": "https://raw.githubusercontent.com/HRData1/HR_comma_sep/main/HR_comma_sep.csv",
    },
    "melbourne": {
        "kaggle_url": "https://www.kaggle.com/api/v1/datasets/download/dansbecker/melbourne-housing-snapshot",
        "filename": "melb_data.csv",
        "mirror_url": "https://raw.githubusercontent.com/Khumoyun-Abdiyev/data/main/melb_data.csv",
    },
}


def download_dataset(config, data_dir):
    """Скачивает CSV при первом запуске и сохраняет его в каталоге data."""
    destination = Path(data_dir) / config["filename"]
    if destination.exists():
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(config["kaggle_url"], timeout=120)
        response.raise_for_status()
        with ZipFile(BytesIO(response.content)) as archive:
            member = next(
                name for name in archive.namelist()
                if Path(name).name == config["filename"]
            )
            destination.write_bytes(archive.read(member))
    except (requests.RequestException, BadZipFile, StopIteration):
        response = requests.get(config["mirror_url"], timeout=120)
        response.raise_for_status()
        destination.write_bytes(response.content)
    return destination


def add_hr_features(frame):
    result = frame.copy()
    projects = result["number_project"].replace(0, np.nan)
    tenure = result["time_spend_company"].replace(0, np.nan)
    result["hours_per_project"] = result["average_montly_hours"] / projects
    result["project_intensity"] = result["number_project"] / tenure
    result["evaluation_satisfaction_gap"] = (
        result["last_evaluation"] - result["satisfaction_level"]
    )
    result["experienced_employee"] = (result["time_spend_company"] >= 5).astype(int)
    return result.replace([np.inf, -np.inf], np.nan)


def add_melbourne_features(frame):
    result = frame.copy()
    sale_year = pd.to_datetime(result["Date"], dayfirst=True, errors="coerce").dt.year
    result["SaleYear"] = sale_year
    result["PropertyAge"] = (sale_year - result["YearBuilt"]).clip(lower=0)
    result["RoomsPerBathroom"] = result["Rooms"] / result["Bathroom"].replace(0, np.nan)
    result["LandPerRoom"] = result["Landsize"] / result["Rooms"].replace(0, np.nan)
    result["BuildingToLandRatio"] = (
        result["BuildingArea"] / result["Landsize"].replace(0, np.nan)
    )
    result["DistancePerRoom"] = result["Distance"] / result["Rooms"].replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


CLS_NUMERIC_BASE = [
    "satisfaction_level", "last_evaluation", "number_project",
    "average_montly_hours", "time_spend_company", "Work_accident",
    "promotion_last_5years",
]
CLS_NUMERIC_IMPROVED = CLS_NUMERIC_BASE + [
    "hours_per_project", "project_intensity",
    "evaluation_satisfaction_gap", "experienced_employee",
]
CLS_CATEGORICAL = ["sales", "salary"]

REG_NUMERIC_BASE = [
    "Rooms", "Distance", "Bedroom2", "Bathroom", "Car", "Landsize",
    "BuildingArea", "YearBuilt", "Lattitude", "Longtitude", "Propertycount",
]
REG_NUMERIC_IMPROVED = REG_NUMERIC_BASE + [
    "SaleYear", "PropertyAge", "RoomsPerBathroom", "LandPerRoom",
    "BuildingToLandRatio", "DistancePerRoom",
]
REG_CATEGORICAL = ["Type", "Method", "Regionname"]


def make_preprocessor(numeric_features, categorical_features=(), scale=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers = [("numeric", Pipeline(numeric_steps), list(numeric_features))]
    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            list(categorical_features),
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def classification_metrics(y_true, y_pred, y_score):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_score),
    }


def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


@dataclass
class ExperimentData:
    hr: pd.DataFrame
    melbourne: pd.DataFrame
    hr_duplicates_removed: int
    X_cls_train: pd.DataFrame
    X_cls_test: pd.DataFrame
    y_cls_train: pd.Series
    y_cls_test: pd.Series
    X_reg_train: pd.DataFrame
    X_reg_test: pd.DataFrame
    y_reg_train: pd.Series
    y_reg_test: pd.Series

    @property
    def X_cls_train_eng(self):
        return add_hr_features(self.X_cls_train)

    @property
    def X_cls_test_eng(self):
        return add_hr_features(self.X_cls_test)

    @property
    def X_reg_train_eng(self):
        return add_melbourne_features(self.X_reg_train)

    @property
    def X_reg_test_eng(self):
        return add_melbourne_features(self.X_reg_test)


def prepare_experiment(data_dir="data"):
    """Удаляет HR-дубли до разбиения и создаёт единый train/test split."""
    hr_path = download_dataset(DATASETS["hr"], data_dir)
    melbourne_path = download_dataset(DATASETS["melbourne"], data_dir)

    hr = pd.read_csv(hr_path)
    melbourne = pd.read_csv(melbourne_path)
    hr.columns = hr.columns.str.strip()
    melbourne.columns = melbourne.columns.str.strip()
    hr = hr.rename(columns={"Department": "sales", "department": "sales"})

    required_hr = {"left", "sales", "salary"}
    required_melbourne = {"Price", "Type", "Method", "Regionname"}
    if not required_hr.issubset(hr.columns):
        raise ValueError(f"В HR-данных отсутствуют столбцы: {required_hr - set(hr.columns)}")
    if not required_melbourne.issubset(melbourne.columns):
        raise ValueError(
            f"В Melbourne Housing отсутствуют столбцы: "
            f"{required_melbourne - set(melbourne.columns)}"
        )

    duplicate_count = int(hr.duplicated().sum())
    hr = hr.drop_duplicates().reset_index(drop=True)
    melbourne = melbourne.dropna(subset=["Price"]).reset_index(drop=True)

    X_cls = hr.drop(columns="left")
    y_cls = hr["left"].astype(int)
    X_reg = melbourne.drop(columns="Price")
    y_reg = melbourne["Price"].astype(float)

    X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
        X_cls,
        y_cls,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )
    X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
        X_reg,
        y_reg,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    return ExperimentData(
        hr=hr,
        melbourne=melbourne,
        hr_duplicates_removed=duplicate_count,
        X_cls_train=X_cls_train,
        X_cls_test=X_cls_test,
        y_cls_train=y_cls_train,
        y_cls_test=y_cls_test,
        X_reg_train=X_reg_train,
        X_reg_test=X_reg_test,
        y_reg_train=y_reg_train,
        y_reg_test=y_reg_test,
    )


def classification_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def regression_cv():
    return KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
