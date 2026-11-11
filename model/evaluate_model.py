import pandas as pd
from pathlib import Path
from predict import BehaviorEvaluator

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"

evaluator = BehaviorEvaluator()

if not evaluator.is_ready:
    print("Model nie jest gotowy do predykcji.")
    exit()

df = pd.read_csv(CSV_PATH)

normal_sessions = df[df['label'] == 'owner_normal']['session_id'].unique()
validation_sessions = normal_sessions[88:]  # 20% sesji do walidacji

df = df[(df["label"] != "owner_normal") | (df["session_id"].isin(validation_sessions))].copy()
df = df.dropna(subset=evaluator.features).copy()

df["prediction"] = [evaluator.predict_window(row.to_dict())[1] for _, row in df.iterrows()]

print("\nOkna w poszczególnych kategoriach:")
print(pd.crosstab(df["label"], df["prediction"], rownames=["Prawdziwa etykieta"], colnames=["Przewidywana etykieta"]))

print("\nProcentowe rozkłady przewidywanych etykiet w poszczególnych kategoriach:")
percentages = pd.crosstab(df["label"], df["prediction"], normalize="index") * 100
print(percentages.round(2))


print("\nOdsetek okien oznaczonych jako nietypowe:")
for label, group in df.groupby("label"):
    flagged = group["prediction"].isin(["observation", "risk"]).mean() * 100

    print(f"{label}: {flagged:.2f}%")