import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATASET_PATH = "dataset.csv"
FEATURE_COLUMNS = ["study_hours", "sleep_hours", "attendance", "previous_score", "coffee_cups"]
TARGET_COLUMN = "final_score"


def load_and_clean_data(path: str) -> pd.DataFrame:
    """Načte a vyčistí dataset pro analýzu a lineární regresi."""
    df = pd.read_csv(path)

    # Odstranění duplicit
    df = df.drop_duplicates()

    # Převod problematických hodnot na čísla; neplatné hodnoty -> NaN
    numeric_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Doplnění chybějících hodnot u vstupních proměnných mediánem
    for col in FEATURE_COLUMNS:
        df[col] = df[col].fillna(df[col].median())

    # Řádky bez cílové proměnné nelze použít pro trénink modelu
    df = df.dropna(subset=[TARGET_COLUMN])

    return df


def main() -> None:
    df = load_and_clean_data(DATASET_PATH)

    print("=== ZÁKLADNÍ INFORMACE ===")
    print(df.head())
    print("\nPočet řádků a sloupců:", df.shape)
    print("\nDatové typy:\n", df.dtypes)

    print("\n=== KORELACE S final_score ===")
    correlations = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr(numeric_only=True)[TARGET_COLUMN].sort_values(ascending=False)
    print(correlations)

    print("\n=== VLASTNÍ ANALÝZA ===")
    high_attendance = df[df["attendance"] >= 85][TARGET_COLUMN].mean()
    low_attendance = df[df["attendance"] < 85][TARGET_COLUMN].mean()
    print(f"Průměrné skóre při docházce >= 85: {high_attendance:.2f}")
    print(f"Průměrné skóre při docházce < 85: {low_attendance:.2f}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\n=== VYHODNOCENÍ MODELU ===")
    comparison = pd.DataFrame({
        "real_score": y_test.values,
        "predicted_score": predictions.round(2),
        "absolute_error": abs(y_test.values - predictions).round(2)
    })
    print(comparison)
    print(f"\nMAE: {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R^2: {r2:.3f}")

    print("\n=== KOEFICIENTY MODELU ===")
    coef_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient": model.coef_
    }).sort_values(by="coefficient", ascending=False)
    print(coef_df)
    print(f"Intercept: {model.intercept_:.3f}")

    print("\nPoznámka: Dataset je velmi malý, takže výsledky vypadají velmi přesně, ale v praxi by bylo potřeba více dat.")


if __name__ == "__main__":
    main()
