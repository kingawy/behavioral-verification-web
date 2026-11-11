
import pandas as pd
import json
import sys
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
THRESHOLDS_PATH = (PROJECT_DIR / "model" / "saved_model" / "thresholds.json")


def main():

    # Sprawdzamy, czy istnieje plik z wynikami MSE.
    if not CSV_PATH.exists():
        print(f"Nie znaleziono pliku: {CSV_PATH}")
        sys.exit(1)

    # Wczytujemy wyniki obliczone przez aktualny trening.
    df = pd.read_csv(CSV_PATH)

    # Ujednolicamy typ identyfikatora sesji.
    df["session_id"] = df["session_id"].astype(str)

    # Zamieniamy MSE na wartości liczbowe.
    # Nieprawidłowe wartości będą potraktowane jako brak danych.
    df["reconstruction_loss"] = pd.to_numeric(
        df["reconstruction_loss"],
        errors="coerce"
    )

    # Pobieramy unikalne sesje normalnego zachowania.
    normal_sessions = (
        df.loc[df["label"] == "owner_normal", "session_id"]
        .drop_duplicates()
        .to_numpy()
    )

    # Pierwsze 88 sesji służy do treningu.
    # Pozostałe sesje normalne służą do walidacji.
    # Ten podział odpowiada obecnemu train.py.
    validation_sessions = normal_sessions[88:]

    # Zostawiamy WYŁĄCZNIE:
    # 1. normalne sesje walidacyjne,
    # 2. okna z prawidłowym, skończonym błędem MSE.
    validation_df = df[
        (df["label"] == "owner_normal")
        & (df["session_id"].isin(validation_sessions))
        & (df["reconstruction_loss"].notna())
        & (np.isfinite(df["reconstruction_loss"]))
    ].copy()

    # Błędy rekonstrukcji, na podstawie których wyznaczymy progi.
    validation_losses = validation_df["reconstruction_loss"]

    print(
        "Liczba normalnych sesji walidacyjnych: "
        f"{validation_df['session_id'].nunique()}"
    )
    print(f"Liczba kompletnych okien walidacyjnych: {len(validation_losses)}")

    # Bez prawidłowych wyników nie można wyznaczyć progów.
    if validation_losses.empty:
        print("Brak danych walidacyjnych. Nie zapisano nowych progów.")
        sys.exit(1)

    # Próg ostrzegawczy: 95. percentyl błędu na walidacji.
    q95 = float(validation_losses.quantile(0.95))

    # Próg wysokiego ryzyka: 99. percentyl błędu na walidacji.
    q99 = float(validation_losses.quantile(0.99))

    print(f"95. percentyl (próg ostrzegawczy): {q95}")
    print(f"99. percentyl (próg wysokiego ryzyka): {q99}")

    # Sprawdzamy, czy oba progi są prawidłowe i uporządkowane.
    if (
        not np.isfinite(q95)
        or not np.isfinite(q99)
        or q95 >= q99
    ):
        print(
            "Progi są nieprawidłowe lub równe. "
            "Nie zapisano nowych progów. Sprawdź rozkład MSE."
        )
        sys.exit(1)

    # -----------------------------------------------------
    # DODATKOWA ANALIZA — NIE SŁUŻY DO USTALANIA PROGÓW
    # -----------------------------------------------------

    # Sprawdzamy rozkład MSE dla zachowania pośpiesznego.
    rush_losses = df.loc[
        (df["label"] == "owner_rush")
        & df["reconstruction_loss"].notna(),
        "reconstruction_loss"
    ]

    # Sprawdzamy rozkład MSE dla zachowania zmęczonego.
    fatigue_losses = df.loc[
        (df["label"] == "owner_fatigue")
        & df["reconstruction_loss"].notna(),
        "reconstruction_loss"
    ]

    print("\nRozkład błędów MSE dla stanów zaburzonych:")

    if not rush_losses.empty:
        print(
            f"owner_rush — p90: {rush_losses.quantile(0.90)}, "
            f"max: {rush_losses.max()}"
        )
        print(f"owner_rush — p95: {rush_losses.quantile(0.95)}")
    else:
        print("Brak kompletnych wyników dla owner_rush.")

    if not fatigue_losses.empty:
        print(
            f"owner_fatigue — p90: {fatigue_losses.quantile(0.90)}, "
            f"max: {fatigue_losses.max()}"
        )
        print(
            f"owner_fatigue — p95: {fatigue_losses.quantile(0.95)}"
        )
    else:
        print("Brak kompletnych wyników dla owner_fatigue.")

    # -----------------------------------------------------
    # ZAPIS PROGÓW
    # Ten blok jest poza warunkami rush i fatigue.
    # -----------------------------------------------------

    THRESHOLDS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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
