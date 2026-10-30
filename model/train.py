"""
Trening autoenkodera na 88 z 110 istniejących sesji owner_normal.

Pierwsze uruchomienie:
    python .\\model\\train.py

Celowe ponowne trenowanie na tym samym, zapisanym podziale:
    python .\\model\\train.py --force-retrain

Po zebraniu nowych sesji testowych NIE uruchamiaj treningu ponownie.
Wtedy wykonaj ponowny eksport CSV i uruchom wyłącznie evaluate_model.py.
"""

import sys
import json
import uuid
import joblib
import pandas as pd
import torch
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from huggingface_hub import snapshot_download


repo_dir = snapshot_download(
    repo_id="amaye15/autoencoder",
    repo_type="model",
    allow_patterns=["*.py", "config.json", "*.safetensors"],
)
sys.path.append(repo_dir)

from modeling_autoencoder import AutoencoderForReconstruction
from template import ClassicAutoencoderConfig


PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset.csv"
SCORED_CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
SAVE_DIR = PROJECT_DIR / "model" / "saved_model"
SPLIT_PATH = SAVE_DIR / "session_split.json"
METADATA_PATH = SAVE_DIR / "model_metadata.json"
WEIGHTS_PATH = SAVE_DIR / "autoencoder_weights.pt"
SCALER_PATH = SAVE_DIR / "scaler.pkl"

# Liczby dotyczą pierwszego, ustalonego eksperymentu.
EXPECTED_NORMAL_SESSIONS = 110
VALIDATION_SESSION_COUNT = 22
RANDOM_SEED = 42
EPOCHS = 100
LEARNING_RATE = 0.001

FEATURES = [
    "dwell_time_avg",
    "flight_time_avg",
    "mouse_velocity_avg",
    "click_interval_avg",
    "mouse_distance_avg",
    "click_counts",
]


def utc_now():
    """Zwraca czytelny znacznik czasu UTC do metadanych eksperymentu."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_or_create_split(df):
    """
    Tworzy losowy podział na poziomie session_id tylko przy pierwszym uruchomieniu.

    88 sesji trafia do treningu, a 22 do walidacji. Wszystkie okna z jednej
    sesji pozostają w tym samym zbiorze. Plik podziału zapisujemy na dysku,
    żeby późniejsze eksporty nowych sesji testowych nie zmieniły podziału.
    """
    normal_sessions = sorted(
        df.loc[df["label"].eq("owner_normal"), "session_id"].dropna().astype(str).unique()
    )
    current_session_ids = sorted(df["session_id"].dropna().astype(str).unique())

    if SPLIT_PATH.exists():
        with SPLIT_PATH.open("r", encoding="utf-8") as file:
            split_info = json.load(file)

        train_sessions = [str(value) for value in split_info.get("train_sessions", [])]
        validation_sessions = [str(value) for value in split_info.get("validation_sessions", [])]

        if not train_sessions or not validation_sessions:
            raise ValueError(
                f"Plik podziału {SPLIT_PATH} nie zawiera train_sessions/validation_sessions. "
                "Nie usuwaj go w ciemno; sprawdź, czy poprzedni eksperyment został już uruchomiony."
            )

        if set(train_sessions) & set(validation_sessions):
            raise ValueError("BŁĄD: sesje treningowe i walidacyjne nakładają się.")

        missing_ids = (set(train_sessions) | set(validation_sessions)) - set(current_session_ids)
        if missing_ids:
            raise ValueError(
                "W CSV brakuje sesji zapisanych w session_split.json. "
                f"Brakujące identyfikatory: {sorted(missing_ids)[:5]}"
            )

        labels_by_session = df.groupby("session_id")["label"].first().to_dict()
        wrong_labels = [
            session_id
            for session_id in train_sessions + validation_sessions
            if labels_by_session.get(session_id) != "owner_normal"
        ]
        if wrong_labels:
            raise ValueError(
                "Podział zawiera sesje, które nie mają etykiety owner_normal: "
                f"{wrong_labels[:5]}"
            )

        # Obsługa starszego pliku podziału: lista bazowa pozwala później
        # odróżnić stare sesje od nowych, zebranych już po zamrożeniu modelu.
        if not split_info.get("baseline_session_ids"):
            if METADATA_PATH.exists():
                raise ValueError(
                    "session_split.json nie zawiera baseline_session_ids, a model_metadata.json "
                    "już istnieje. Nie można bezpiecznie odtworzyć, które sesje były dostępne "
                    "przed zamrożeniem modelu. Zatrzymaj się i sprawdź pliki eksperymentu."
                )
            split_info["baseline_session_ids"] = current_session_ids
            split_info["created_at_utc"] = split_info.get("created_at_utc", utc_now())
            with SPLIT_PATH.open("w", encoding="utf-8") as file:
                json.dump(split_info, file, indent=2, ensure_ascii=False)

        print("Wczytano istniejący podział sesji z session_split.json.")
        return split_info, train_sessions, validation_sessions

    # Ten warunek chroni przed przypadkowym utworzeniem podziału, gdyby nowe
    # sesje testowe zostały zebrane przed pierwszym treningiem.
    if len(normal_sessions) != EXPECTED_NORMAL_SESSIONS:
        raise ValueError(
            f"Oczekiwano dokładnie {EXPECTED_NORMAL_SESSIONS} początkowych sesji "
            f"owner_normal, a znaleziono {len(normal_sessions)}. "
            "Sprawdź eksport CSV i upewnij się, że nowe sesje testowe nie zostały "
            "dodane przed pierwszym treningiem."
        )

    # Losowanie odbywa się na identyfikatorach sesji, a nie na pojedynczych oknach.
    # Ziarno losowości sprawia, że podział można odtworzyć.
    train_sessions, validation_sessions = train_test_split(
        normal_sessions,
        test_size=VALIDATION_SESSION_COUNT,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    train_sessions = sorted(str(value) for value in train_sessions)
    validation_sessions = sorted(str(value) for value in validation_sessions)

    split_info = {
        "split_version": 1,
        "strategy": "88_train_22_validation_from_110_owner_normal_sessions",
        "random_state": RANDOM_SEED,
        "created_at_utc": utc_now(),
        "initial_owner_normal_session_count": len(normal_sessions),
        "train_session_count": len(train_sessions),
        "validation_session_count": len(validation_sessions),
        "initial_owner_normal_sessions": normal_sessions,
        "train_sessions": train_sessions,
        "validation_sessions": validation_sessions,
        # Wszystkie identyfikatory istniejące przed treningiem, w tym
        # owner_rush/owner_fatigue/other_user. Nowe identyfikatory będą testowe.
        "baseline_session_ids": current_session_ids,
    }

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    with SPLIT_PATH.open("w", encoding="utf-8") as file:
        json.dump(split_info, file, indent=2, ensure_ascii=False)

    print(f"Zapisano stały podział sesji: {SPLIT_PATH}")
    return split_info, train_sessions, validation_sessions


def train():
    """Trenuje model, zapisuje skaler/wagi i oblicza MSE dla aktualnego eksportu CSV."""
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Nie znaleziono pliku CSV: {CSV_PATH}. Najpierw uruchom app/export_dataset.py."
        )

    force_retrain = "--force-retrain" in sys.argv[1:]

    # Po zakończonym treningu blokujemy przypadkowe ponowne nadpisanie modelu.
    # --force-retrain służy wyłącznie do świadomego rozpoczęcia nowego eksperymentu.
    if METADATA_PATH.exists() and not force_retrain:
        print("W saved_model istnieją metadane wytrenowanego modelu.")
        print("Aby zachować zamrożony model, nie uruchamiaj ponownie treningu.")
        print("Jeśli naprawdę chcesz rozpocząć nowy eksperyment, użyj:")
        print("python .\\model\\train.py --force-retrain")
        return

    df = pd.read_csv(CSV_PATH)
    required_columns = {"session_id", "label", *FEATURES}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Brakuje wymaganych kolumn w CSV: {sorted(missing_columns)}")

    # Normalizujemy typ identyfikatora, aby porównywanie ID nie zależało od typu w CSV.
    df["session_id"] = df["session_id"].astype(str)
    for feature in FEATURES:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    split_info, train_sessions, validation_sessions = load_or_create_split(df)

    if len(train_sessions) != 88 or len(validation_sessions) != 22:
        raise ValueError(
            "Zapisany podział nie ma oczekiwanych rozmiarów 88 sesji treningowych i 22 walidacyjnych."
        )

    # Do treningu wykorzystujemy wyłącznie kompletne okna z sesji treningowych
    # oznaczonych owner_normal. Sesje walidacyjne i anomalie nie uczą sieci.
    train_df = df[
        df["label"].eq("owner_normal") & df["session_id"].isin(train_sessions)
    ].copy()

    values = train_df[FEATURES].to_numpy(dtype=float)
    finite_mask = np.isfinite(values).all(axis=1)
    clean_train_df = train_df.loc[finite_mask].copy()

    print(f"Liczba sesji treningowych: {len(train_sessions)}")
    print(f"Liczba sesji walidacyjnych: {len(validation_sessions)}")
    print(f"Kompletne okna treningowe: {len(clean_train_df)}")
    print(f"Pominięte niekompletne/nieprawidłowe okna treningowe: {len(train_df) - len(clean_train_df)}")

    if clean_train_df.empty:
        raise ValueError("Brak kompletnych okien w zbiorze treningowym.")

    # Stałe ziarna losowości ułatwiają odtworzenie eksperymentu.
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Najważniejsza zasada: scaler.fit wykonujemy wyłącznie na treningu.
    # Walidacja i przyszłe testy mogą być tylko transformowane tym scalerem.
    X_train = clean_train_df[FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Architektura autoenkodera: 6 cech wejściowych, 3 wymiary przestrzeni ukrytej.
    cfg = ClassicAutoencoderConfig(input_dim=len(FEATURES), latent_dim=3)
    model = AutoencoderForReconstruction(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    inputs = torch.tensor(X_train_scaled, dtype=torch.float32)
    model.train()

    print("Rozpoczęcie treningu autoenkodera:")
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        outputs = model(input_values=inputs, return_dict=True)
        loss = torch.nn.functional.mse_loss(outputs.reconstructed, inputs)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoka [{epoch + 1}/{EPOCHS}], loss: {loss.item():.6f}")

    # Każdy zestaw wag, skalera i progów musi należeć do tej samej wersji modelu.
    model_run_id = uuid.uuid4().hex
    trained_at_utc = utc_now()
    torch.save(model.state_dict(), WEIGHTS_PATH)
    joblib.dump(scaler, SCALER_PATH)

    metadata = {
        "model_run_id": model_run_id,
        "trained_at_utc": trained_at_utc,
        "features": FEATURES,
        "input_dim": len(FEATURES),
        "latent_dim": 3,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "random_seed": RANDOM_SEED,
        "train_session_count": len(train_sessions),
        "validation_session_count": len(validation_sessions),
        "train_complete_window_count": len(clean_train_df),
        "split_file": str(SPLIT_PATH.relative_to(PROJECT_DIR)),
        "note": "Autoenkoder uczony wyłącznie na kompletnych oknach owner_normal z train_sessions.",
    }
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print(f"Zapisano wagi: {WEIGHTS_PATH}")
    print(f"Zapisano scaler: {SCALER_PATH}")
    print(f"Zapisano metadane wersji modelu: {METADATA_PATH}")
    print(f"Identyfikator eksperymentu: {model_run_id}")

    # Wyliczamy błędy rekonstrukcji dla wszystkich aktualnie wyeksportowanych okien.
    # Kolumna analysis_decision z bazy nie jest eksportowana, a jeśli została
    # dołączona do CSV z innego źródła, usuwamy ją, by nie pomylić starych decyzji z nowymi.
    model.eval()
    all_values = df[FEATURES].to_numpy(dtype=float)
    score_mask = np.isfinite(all_values).all(axis=1)
    mse_losses = np.full(len(df), np.nan, dtype=float)

    if score_mask.any():
        all_scaled = scaler.transform(all_values[score_mask])
        all_inputs = torch.tensor(all_scaled, dtype=torch.float32)
        with torch.no_grad():
            outputs = model(input_values=all_inputs, return_dict=True)
            per_window_mse = torch.mean(
                (outputs.reconstructed - all_inputs) ** 2, dim=1
            ).cpu().numpy()
        mse_losses[score_mask] = per_window_mse

    df["reconstruction_loss"] = mse_losses
    df["model_run_id"] = model_run_id
    df = df.drop(columns=["analysis_decision"], errors="ignore")
    df.to_csv(SCORED_CSV_PATH, index=False, encoding="utf-8")

    print(f"Zapisano wyniki MSE: {SCORED_CSV_PATH}")
    print(f"Okna z policzonym MSE: {int(np.isfinite(mse_losses).sum())}")
    print(f"Okna pominięte z powodu brakujących/nieprawidłowych cech: {int((~np.isfinite(mse_losses)).sum())}")
    print("\nPodsumowanie MSE według etykiety:")
    print(df.groupby("label")["reconstruction_loss"].agg(["count", "mean", "std", "min", "max"]))


if __name__ == "__main__":
    train()
