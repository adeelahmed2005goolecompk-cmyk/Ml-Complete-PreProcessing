
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

df = None
model_pipeline = None
feature_columns = []
feature_dtypes = {}
preprocess_settings = {
    "missing": "mean",
    "duplicates": "remove",
    "scaling": "standard"
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    global df, model_pipeline

    if "file" not in request.files:
        return jsonify({"message": "No file selected."}), 400

    file = request.files["file"]

    if not file.filename:
        return jsonify({"message": "Please select a CSV file."}), 400

    try:
        uploaded_df = pd.read_csv(file)

        if uploaded_df.empty:
            return jsonify({"message": "The uploaded dataset is empty."}), 400

        if len(uploaded_df.columns) < 2:
            return jsonify({
                "message": "Dataset must contain at least two columns."
            }), 400

        df = uploaded_df.copy()
        model_pipeline = None

        numeric_count = len(df.select_dtypes(include=np.number).columns)
        categorical_count = len(df.select_dtypes(exclude=np.number).columns)

        preview = df.head(5).replace({np.nan: None}).to_dict(orient="records")

        return jsonify({
            "message": "Dataset uploaded successfully!",
            "rows": int(len(df)),
            "column_count": int(len(df.columns)),
            "numeric_count": int(numeric_count),
            "categorical_count": int(categorical_count),
            "columns": df.columns.tolist(),
            "preview": preview
        })

    except Exception as error:
        return jsonify({"message": f"Upload error: {str(error)}"}), 400


@app.route("/preprocess", methods=["POST"])
def preprocess():
    global df, model_pipeline, preprocess_settings

    if df is None:
        return jsonify({"message": "Upload a dataset first."}), 400

    settings = request.get_json(silent=True) or {}

    preprocess_settings["missing"] = settings.get("missing", "mean")
    preprocess_settings["duplicates"] = settings.get("duplicates", "remove")
    preprocess_settings["scaling"] = settings.get("scaling", "standard")

    if preprocess_settings["duplicates"] == "remove":
        df = df.drop_duplicates().reset_index(drop=True)

    model_pipeline = None

    return jsonify({
        "message": "Preprocessing settings applied successfully.",
        "rows": int(len(df))
    })


@app.route("/train", methods=["POST"])
def train():
    global df, model_pipeline, feature_columns, feature_dtypes

    if df is None:
        return jsonify({"message": "Please upload a dataset first."}), 400

    data = request.get_json(silent=True) or {}

    target = data.get("target")
    model_name = data.get("model", "random_forest")

    try:
        train_size = float(data.get("train_size", 0.8))
    except (TypeError, ValueError):
        return jsonify({"message": "Invalid training split."}), 400

    if not target or target not in df.columns:
        return jsonify({"message": "Please select a valid target column."}), 400

    if not 0.5 <= train_size <= 0.9:
        return jsonify({"message": "Training split must be between 50% and 90%."}), 400

    working_df = df.copy()

    if preprocess_settings["missing"] == "drop":
        working_df = working_df.dropna()

    working_df = working_df.dropna(subset=[target])

    if len(working_df) < 5:
        return jsonify({"message": "Not enough complete rows to train the model."}), 400

    X = working_df.drop(columns=[target])
    y = working_df[target]

    if y.nunique() < 2:
        return jsonify({
            "message": "The target column must contain at least two different classes."
        }), 400

    feature_columns = X.columns.tolist()
    feature_dtypes = {
        column: str(X[column].dtype) for column in feature_columns
    }

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    missing_strategy = preprocess_settings["missing"]

    if missing_strategy not in ["mean", "median", "most_frequent", "drop"]:
        missing_strategy = "mean"

    numeric_steps = [
        ("imputer", SimpleImputer(strategy=(
            missing_strategy if missing_strategy != "drop" else "mean"
        )))
    ]

    scaling = preprocess_settings["scaling"]

    if scaling == "minmax":
        numeric_steps.append(("scaler", MinMaxScaler()))
    elif scaling == "standard":
        numeric_steps.append(("scaler", StandardScaler()))

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(steps=numeric_steps)
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    if not transformers:
        return jsonify({"message": "No usable feature columns found."}), 400

    preprocessing = ColumnTransformer(transformers=transformers)

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "logistic_regression": LogisticRegression(max_iter=1000),
        "knn": KNeighborsClassifier(n_neighbors=3)
    }

    if model_name not in models:
        return jsonify({"message": "Invalid model selection."}), 400

    model_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", models[model_name])
    ])

    try:
        stratify = None
        class_counts = y.value_counts()

        test_rows = int(np.ceil(len(y) * (1 - train_size)))

        if class_counts.min() >= 2 and test_rows >= y.nunique():
            stratify = y

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            train_size=train_size,
            random_state=42,
            stratify=stratify
        )

        model_pipeline.fit(X_train, y_train)
        predictions = model_pipeline.predict(X_test)

        metrics = {
            "accuracy": round(accuracy_score(y_test, predictions) * 100, 2),
            "precision": round(
                precision_score(
                    y_test, predictions, average="weighted",
                    zero_division=0
                ) * 100, 2
            ),
            "recall": round(
                recall_score(
                    y_test, predictions, average="weighted",
                    zero_division=0
                ) * 100, 2
            ),
            "f1_score": round(
                f1_score(
                    y_test, predictions, average="weighted",
                    zero_division=0
                ) * 100, 2
            )
        }

        return jsonify({
            "message": "Model trained successfully!",
            **metrics,
            "features": feature_columns
        })

    except Exception as error:
        model_pipeline = None
        return jsonify({"message": f"Training error: {str(error)}"}), 400


@app.route("/predict", methods=["POST"])
def predict():
    global model_pipeline, feature_columns, feature_dtypes

    if model_pipeline is None:
        return jsonify({"message": "Train a model before making predictions."}), 400

    data = request.get_json(silent=True) or {}
    inputs = data.get("inputs", {})

    try:
        input_data = {}

        for column in feature_columns:
            value = inputs.get(column, "")

            if value == "":
                value = np.nan
            elif "int" in feature_dtypes[column] or "float" in feature_dtypes[column]:
                value = float(value)

            input_data[column] = [value]

        input_df = pd.DataFrame(input_data)
        prediction = model_pipeline.predict(input_df)[0]

        return jsonify({
            "prediction": str(prediction),
            "message": "Prediction generated successfully."
        })

    except Exception as error:
        return jsonify({"message": f"Prediction error: {str(error)}"}), 400


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"message": "File is too large. Maximum size is 50 MB."}), 413


if __name__ == "__main__":
    app.run(debug=True)
