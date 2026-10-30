"""
Ewaluacja bez ponownego treningu ani zmiany progów.

Użycie:
  python .\\model\\evaluate_model.py

Dla aktualnego, zamrożonego modelu nowe session_id, których nie było w bazowym
eksporcie, są traktowane jako prospektywne sesje testowe. Istniejące przed
zamrożeniem sesje anomalii raportujemy osobno jako analizę eksploracyjną.
Po dodaniu nowych sesji uruchom najpierw app/export_dataset.py, ale NIE uruchamiaj
ponownie train.py ani calculate_thresholds.py.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from predict import BehaviorEvaluator

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset.csv"
SCORED_CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
SAVE_DIR = PROJECT_DIR / "model" / "saved_model"
SPLIT_PATH = SAVE_DIR / "session_split.json"
METADATA_PATH = SAVE_DIR / "model_metadata.json"

def main():
    for path in [CSV_PATH, SPLIT_PATH, METADATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Brakuje pliku {path}. Sprawdź kolejność uruchomienia skryptów.")

    # Używamy surowego CSV i predyktora zamrożonego modelu, aby wynik nie zależał
    # od starych kolumn MSE/decyzji zapisanych wcześniej w bazie.
    df = pd.read_csv(CSV_PATH)
    df["session_id"] = df["session_id"].astype(str)

    with SPLIT_PATH.open("r", encoding="utf-8") as f:
        split_info = json.load(f)
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    baseline_ids = set(str(x) for x in split_info["baseline_session_ids"])
    train_ids = set(str(x) for x in split_info["train_sessions"])
    validation_ids = set(str(x) for x in split_info["validation_sessions"])

    evaluator = BehaviorEvaluator()
    if not evaluator.is_ready:
        raise RuntimeError("Model nie jest gotowy. Sprawdź wagi, scaler, metadane i progi.")
    if evaluator.model_run_id != metadata.get("model_run_id"):
        raise RuntimeError("Wczytany model nie zgadza się z metadanymi eksperymentu.")

    # Nowe sesje muszą mieć session_id nieobecne w zbiorze dostępnym podczas treningu.
    new_ids = set(df["session_id"].unique()) - baseline_ids
    if new_ids:
        new_df = df[df["session_id"].isin(new_ids)].copy()
        print("\n=== PROSPEKTYWNY ZBIÓR TESTOWY (nowe session_id) ===")
        print(f"Liczba nowych sesji: {len(new_ids)}")
        print("Etykiety nowych sesji:")
        print(new_df.groupby("label")["session_id"].nunique().to_string())
    else:
        new_df = df.iloc[0:0].copy()
        print("\nNie znaleziono nowych sesji testowych. Zbierz nowe sesje po zamrożeniu modelu.")

    # Wszystkie istniejące przed zamrożeniem sesje, w tym stare rush/fatigue/other_user,
    # służą wyłącznie do analizy eksploracyjnej. Nie nazywamy ich świeżym testem.
    exploratory_df = df[df["session_id"].isin(baseline_ids)].copy()
    exploratory_df = exploratory_df[
        ~exploratory_df["session_id"].isin(train_ids | validation_ids)
        | exploratory_df["label"].ne("owner_normal")
    ].copy()

    def score_rows(data):
        if data.empty:
            return data.copy()
        results = [evaluator.predict_window(row.to_dict()) for _, row in data.iterrows()]
        data = data.copy()
        data["reconstruction_loss"] = [result[0] for result in results]
        data["prediction"] = [result[1] for result in results]
        return data

    def report(data, title):
        print(f"\n=== {title} ===")
        if data.empty:
            print("Brak danych do raportu.")
            return
        data = score_rows(data)
        evaluated = data[data["prediction"].isin(["normal", "observation", "risk"])].copy()
        skipped = int(data["prediction"].eq("skipped_incomplete_window").sum())
        print(f"Wszystkie okna: {len(data)}")
        print(f"Ocenione kompletne okna: {len(evaluated)}")
        print(f"Pominięte niekompletne okna: {skipped}")
        if evaluated.empty:
            print("Brak kompletnych okien do oceny.")
            return

        print("\nTabela: etykieta rzeczywista vs decyzja modelu (liczby okien)")
        print(pd.crosstab(evaluated["label"], evaluated["prediction"]))
        print("\nProcenty w obrębie etykiety rzeczywistej")
        print((pd.crosstab(evaluated["label"], evaluated["prediction"], normalize="index") * 100).round(2))

        print("\nOdsetek okien oznaczonych jako observation/risk")
        for label, group in evaluated.groupby("label"):
            flagged = group["prediction"].isin(["observation", "risk"]).mean() * 100
            print(f"{label}: {flagged:.2f}% ({int(group['prediction'].isin(['observation', 'risk']).sum())}/{len(group)})")

        # Wskaźniki na poziomie okien, z wyraźnym zaznaczeniem małej próby.
        normal_test = evaluated[evaluated["label"].eq("owner_normal")]
        if not normal_test.empty:
            frr = normal_test["prediction"].isin(["observation", "risk"]).mean() * 100
            print(f"FRR operacyjny owner_normal (observation lub risk): {frr:.2f}%")
            print("Uwaga: to odsetek oznaczeń jako nietypowe, a nie koniecznie blokada dostępu.")
        impostor = evaluated[evaluated["label"].eq("other_user")]
        if not impostor.empty:
            far = impostor["prediction"].eq("normal").mean() * 100
            detection = impostor["prediction"].isin(["observation", "risk"]).mean() * 100
            print(f"Odsetek other_user zaakceptowany jako normal (FAR proxy): {far:.2f}%")
            print(f"Odsetek other_user oznaczony jako nietypowy: {detection:.2f}%")

        # Dodatkowo wynik na poziomie sesji: alarm, jeśli choć jedno kompletne okno
        # sesji otrzymało observation lub risk. Jest to surowsze niż wynik okienkowy.
        if "session_id" in evaluated.columns:
            session_rows = []
            for session_id, group in evaluated.groupby("session_id"):
                label = group["label"].iloc[0]
                flagged = group["prediction"].isin(["observation", "risk"]).any()
                session_rows.append({"session_id": session_id, "label": label, "session_flagged": flagged})
            session_df = pd.DataFrame(session_rows)
            print("\nSesje z co najmniej jednym alarmem / liczba sesji")
            for label, group in session_df.groupby("label"):
                flagged_count = int(group["session_flagged"].sum())
                print(f"{label}: {flagged_count}/{len(group)} ({100 * group['session_flagged'].mean():.2f}%)")

    # Jeżeli dodano świeże sesje testowe, raportujemy je osobno jako główną ewaluację.
    if not new_df.empty:
        report(new_df, "PROSPEKTYWNA EWALUACJA — NOWE SESJE")
    report(exploratory_df, "ANALIZA EKSPLORACYJNA — SESJE ISTNIEJĄCE PRZED ZAMROŻENIEM")

if __name__ == "__main__":
    main()
