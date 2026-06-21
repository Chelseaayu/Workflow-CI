"""
modelling.py (versi MLflow Project untuk Workflow CI)

Digunakan oleh MLProject agar dapat dijalankan via `mlflow run`.
Melatih RandomForest pada dataset Telco Customer Churn hasil preprocessing,
melakukan manual logging metrik & parameter, serta menyimpan artefak model.
"""

import argparse

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

TARGET_COL = "Churn"


def main(data_path, n_estimators, max_depth):
    df = pd.read_csv(data_path)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Saat dijalankan via `mlflow run`, run aktif sudah dibuat otomatis.
    with mlflow.start_run(run_name="ci_random_forest"):
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth if max_depth and max_depth > 0 else None,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("model_type", "RandomForestClassifier")

        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("precision", precision_score(y_test, y_pred))
        mlflow.log_metric("recall", recall_score(y_test, y_pred))
        mlflow.log_metric("f1_score", f1_score(y_test, y_pred))
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_proba))

        mlflow.sklearn.log_model(model, "model")

        print("[INFO] Akurasi:", accuracy_score(y_test, y_pred))

    print("[SELESAI] Training CI selesai.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str,
                        default="Telco-Customer-Churn_preprocessing.csv")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=10)
    args = parser.parse_args()

    main(args.data_path, args.n_estimators, args.max_depth)
