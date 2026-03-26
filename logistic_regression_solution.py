import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


DATASET_PATH = "dataset.csv"
FEATURE_COLUMNS = ["study_hours", "sleep_hours", "attendance", "previous_score", "coffee_cups"]
TARGET_SCORE_COLUMN = "final_score"
TARGET_CLASS_COLUMN = "passed"


def load_and_clean_data(path: str) -> pd.DataFrame:
    """Načte a vyčistí dataset pro logistickou regresi."""
    df = pd.read_csv(path)
    df = df.drop_duplicates()

    numeric_columns = FEATURE_COLUMNS + [TARGET_SCORE_COLUMN]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in FEATURE_COLUMNS:
        df[col] = df[col].fillna(df[col].median())

    # Pro vytvoření passed potřebujeme znát final_score
    df = df.dropna(subset=[TARGET_SCORE_COLUMN])

    # Klasifikační proměnná: 1 = prošel, 0 = neprošel
    df[TARGET_CLASS_COLUMN] = (df[TARGET_SCORE_COLUMN] >= 75).astype(int)

    return df


def main() -> None:
    df = load_and_clean_data(DATASET_PATH)

    print("=== ROZDÍLY MEZI SKUPINAMI ===")
    group_means = df.groupby(TARGET_CLASS_COLUMN)[FEATURE_COLUMNS + [TARGET_SCORE_COLUMN]].mean()
    print(group_means)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_CLASS_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\n=== VYHODNOCENÍ MODELU ===")
    comparison = pd.DataFrame({
        "real_passed": y_test.values,
        "predicted_passed": predictions,
        "probability_fail": probabilities[:, 0].round(3),
        "probability_pass": probabilities[:, 1].round(3)
    })
    print(comparison)
    print(f"\nAccuracy: {accuracy:.3f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("\n=== KOEFICIENTY MODELU ===")
    coef_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient": model.coef_[0]
    }).sort_values(by="coefficient", ascending=False)
    print(coef_df)
    print(f"Intercept: {model.intercept_[0]:.3f}")

    print("\nInterpretace:")
    print("- kladný koeficient zvyšuje šanci, že student projde")
    print("- záporný koeficient ji snižuje")
    print("- pravděpodobnost 0.80 znamená asi 80% šanci na úspěch")
    print("- například hranice 0.40 může sloužit jako varování pro rizikové studenty")


if __name__ == "__main__":
    main()
