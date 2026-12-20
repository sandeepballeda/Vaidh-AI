import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)

from src.classification.meeting_classifier import (
    LABELS,
    prepare_examples,
)


MODEL_PATH = Path("models/meeting_baseline.joblib")


def evaluate(y_true, y_pred):
    print("\nAccuracy:", round(accuracy_score(y_true, y_pred), 4))
    print(
        "Macro F1:",
        round(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            4,
        ),
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            zero_division=0,
        )
    )


def main():
    print("Loading training and development datasets...")

    train = prepare_examples("train")
    dev = prepare_examples("dev")

    X_train = [example["text"] for example in train]
    y_train = [example["label"] for example in train]

    X_dev = [example["text"] for example in dev]
    y_dev = [example["label"] for example in dev]

    print("Training examples:", len(X_train))
    print("Development examples:", len(X_dev))

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=30000,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    print("\nTraining baseline classifier...")
    model.fit(X_train, y_train)

    print("\nEvaluating on development set...")
    predictions = model.predict(X_dev)

    evaluate(y_dev, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)
    print("Baseline training completed.")


if __name__ == "__main__":
    main()
