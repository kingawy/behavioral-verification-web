"""
Kalibracja progów wyłącznie na 22 sesjach walidacyjnych owner_normal.

Uruchom po treningu:
    python .\\model\\calculate_thresholds.py

Progi są potem używane bez zmian w predykcji. Nie kalibruj ich na
owner_rush, owner_fatigue ani other_user.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
SAVE_DIR = PROJECT_DIR / "model" / "saved_model"
SPLIT_PATH = SAVE_DIR / "session_split.json"
METADATA_PATH = SAVE_DIR / "model_metadata.json"
THRESHOLDS_PATH = SAVE_DIR / "thresholds.json"

def main():
    for path in [CSV_PATH, SPLIT_PATH, METADATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Brakuje pliku {path}. Uruchom najpierw train.py.")

    df = pd.read_csv(CSV_PATH)
    with SPLIT_PATH.open("r", encoding="utf-8") as f:
        split_info = json.load(f)
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Zapobiega kalibracji progów na wynikach pochodzących z innej wersji modelu.
    if "model_run_id" not in df or not df["model_run_id"].eq(metadata["model_run_id"]).all():
        raise ValueError("CSV zawiera wyniki MSE z innej wersji modelu. Uruchom ponownie train.py tylko jeśli zamierzasz rozpocząć nowy eksperyment.")

    validation_sessions = [str(x) for x in split_info["validation_sessions"]]
    df["session_id"] = df["session_id"].astype(str)
    validation_df = df[
        df["label"].eq("owner_normal")
        & df["session_id"].isin(validation_sessions)
        & df["reconstruction_loss"].notna()
        & np.isfinite(pd.to_numeric(df["reconstruction_loss"], errors="coerce"))
    ].copy()
    validation_losses = pd.to_numeric(validation_df["reconstruction_loss"], errors="coerce").dropna()

    print(f"Sesje walidacyjne owner_normal: {len(set(validation_df['session_id']))} / {len(validation_sessions)}")
    print(f"Kompletne okna walidacyjne: {len(validation_losses)}")
    if validation_losses.empty:
        raise ValueError("Brak kompletnych okien walidacyjnych; nie można obliczyć progów.")

    # Progi definiują: normal < p95, observation od p95 do p99,
    # risk >= p99. To są progi operacyjne, nie dowód identyfikacji osoby.
    q95 = float(validation_losses.quantile(0.95))
    q99 = float(validation_losses.quantile(0.99))
    if not np.isfinite(q95) or not np.isfinite(q99) or q95 >= q99:
        raise ValueError(
            f"Progi są nieprawidłowe lub nierozróżnialne (p95={q95}, p99={q99}). "
            "Nie zapisano progów. Sprawdź rozkład MSE i liczebność walidacji."
        )

    thresholds = {
        "THRESHOLD_WARNING": q95,
        "THRESHOLD_HIGH_RISK": q99,
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_run_id": metadata["model_run_id"],
        "calibration_method": "95th and 99th percentile of complete owner_normal validation windows",
        "validation_session_count": len(validation_sessions),
        "validation_complete_window_count": int(len(validation_losses)),
        "warning_quantile": 0.95,
        "high_risk_quantile": 0.99,
    }

    # Zapis jest niezależny od tego, czy w CSV występują sesje rush/fatigue.
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    with THRESHOLDS_PATH.open("w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2, ensure_ascii=False)

    print(f"Próg ostrzegawczy p95: {q95:.8f}")
    print(f"Próg wysokiego ryzyka p99: {q99:.8f}")
    print(f"Zapisano progi: {THRESHOLDS_PATH}")

    # Te rozkłady są tylko opisową analizą eksploracyjną. Nie wpływają na progi.
    for label in ["owner_rush", "owner_fatigue", "other_user"]:
        values = pd.to_numeric(
            df.loc[df["label"].eq(label), "reconstruction_loss"], errors="coerce"
        ).dropna()
        if not values.empty:
            print(
                f"{label}: liczba okien={len(values)}, "
                f"mediana MSE={values.median():.6f}, "
                f"p90={values.quantile(0.90):.6f}, max={values.max():.6f}"
            )

if __name__ == "__main__":
    main()
