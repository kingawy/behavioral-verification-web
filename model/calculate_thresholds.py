import pandas as pd
import json
import sys
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
THRESHOLDS_PATH = (PROJECT_DIR / "model" / "saved_model" / "thresholds.json")


def main():

    if not CSV_PATH.exists():
        print(f"Nie znaleziono pliku: {CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    df["session_id"] = df["session_id"].astype(str)
    df["reconstruction_loss"] = pd.to_numeric(
        df["reconstruction_loss"],
        errors="coerce"
    )

    normal_sessions = (
        df.loc[df["label"] == "owner_normal", "session_id"]
        .drop_duplicates()
        .to_numpy()
    )

    split_idx = int(len(normal_sessions) * 0.8)
    validation_sessions = normal_sessions[split_idx:]

    validation_df = df[
        (df["label"] == "owner_normal")
        & (df["session_id"].isin(validation_sessions))
        & (df["reconstruction_loss"].notna())
        & (np.isfinite(df["reconstruction_loss"]))
    ].copy()

    validation_losses = validation_df["reconstruction_loss"]

    print(
        "Liczba normalnych sesji walidacyjnych: "
        f"{validation_df['session_id'].nunique()}"
    )
    print(f"Liczba kompletnych okien walidacyjnych: {len(validation_losses)}")

    if validation_losses.empty:
        print("Brak danych walidacyjnych. Nie zapisano nowych progów.")
        sys.exit(1)

    q95 = float(validation_losses.quantile(0.95))
    q99 = float(validation_losses.quantile(0.99))

    print(f"95. percentyl (próg ostrzegawczy): {q95}")
    print(f"99. percentyl (próg ryzyka): {q99}")



    if not np.isfinite(q95) or not np.isfinite(q99) or q95 >= q99:
        print(
            "Progi są nieprawidłowe lub równe. "
            "Nie zapisano nowych progów. Sprawdź rozkład MSE."
        )
        sys.exit(1)

    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)

    thresholds = {
        "THRESHOLD_WARNING": q95,
        "THRESHOLD_HIGH_RISK": q99
    }

    with THRESHOLDS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            thresholds,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nZapisano nowe progi w pliku: {THRESHOLDS_PATH}")

if __name__ == "__main__":
    main()
