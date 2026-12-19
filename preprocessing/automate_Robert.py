from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_PATH = BASE_DIR.parent / "hotelreservations_raw.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "hotelreservations_preprocessing"

ID_COL = "Booking_ID"
TARGET_COL = "booking_status"
TARGET_MAP = {"Not_Canceled": 0, "Canceled": 1}
CATEGORICAL_COLS = ["type_of_meal_plan", "room_type_reserved", "market_segment_type"]
IQR_COLS = ["lead_time", "avg_price_per_room"]
IQR_FACTOR = 3.0
SCALE_COLS = [
    "no_of_adults",
    "no_of_children",
    "no_of_weekend_nights",
    "no_of_week_nights",
    "lead_time",
    "arrival_year",
    "arrival_month",
    "arrival_date",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
    "avg_price_per_room",
    "no_of_special_requests",
]
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(input_path: Path) -> pd.DataFrame:
    return pd.read_csv(input_path)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna().copy()


def remove_duplicates_and_id(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(subset=[ID_COL], keep="first").drop(columns=[ID_COL])


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result[TARGET_COL] = result[TARGET_COL].map(TARGET_MAP)
    return result


def remove_outliers_iqr(
    df: pd.DataFrame, columns: list[str], factor: float = IQR_FACTOR
) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        mask &= df[col].between(lower, upper)
    return df.loc[mask].reset_index(drop=True)


def encode_categoricals(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return pd.get_dummies(df, columns=columns, dtype=int)


def split_and_scale(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS].astype(float))
    X_test[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS].astype(float))

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    return train_df, test_df


def preprocess_data(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_data(input_path)
    df = handle_missing_values(df)
    df = remove_duplicates_and_id(df)
    df = encode_target(df)
    df = remove_outliers_iqr(df, IQR_COLS, factor=IQR_FACTOR)
    df = encode_categoricals(df, CATEGORICAL_COLS)
    train_df, test_df = split_and_scale(df)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    return train_df, test_df


def main() -> None:
    train_df, test_df = preprocess_data()
    print(f"Saved train.csv: {train_df.shape}")
    print(f"Saved test.csv: {test_df.shape}")


if __name__ == "__main__":
    main()
