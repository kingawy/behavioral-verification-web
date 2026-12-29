import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "data" / "behavioral_data.db"
SCORED_CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
SESSIONS_TEST_PATH = PROJECT_DIR / "data" / "sessions_test.csv"

SAMPLE_COLS = ["dwell_samples_count", "flight_samples_count", "mouse_samples_count"]


def map_group(val: str) -> str | None:
    s = str(val).strip()
    if s == "owner_test":
        return "owner_test"
    if s.startswith("other_user_") and s.removeprefix("other_user_").isdigit():
        return s
    if s.startswith("user_") and s.removeprefix("user_").isdigit():
        return f"other_{s}"
    return None


def load_val_df() -> pd.DataFrame:
    df = pd.read_csv(SCORED_CSV_PATH)
    loss_col = next(c for c in ("reconstruction_loss", "mse", "loss") if c in df.columns)
    df["reconstruction_loss"] = pd.to_numeric(df[loss_col], errors="coerce")

    normal_sessions = df[df["label"] == "owner_normal"]["session_id"].unique()
    split_idx = int(len(normal_sessions) * 0.8)
    val_sessions = normal_sessions[split_idx:]

    val = df[
        (df["label"] == "owner_normal")
        & (df["session_id"].isin(val_sessions))
        & (df["reconstruction_loss"].notna())
    ].copy()

    # Jeśli w CSV brakuje kolumn z licznikami, dociągnij je z bazy SQLite
    if not all(c in val.columns for c in SAMPLE_COLS):
        with sqlite3.connect(DB_PATH) as conn:
            counts = pd.read_sql_query(
                f"SELECT session_id, window_index, {', '.join(SAMPLE_COLS)} FROM behavior_windows",
                conn,
            )
        val = val.drop(columns=[c for c in SAMPLE_COLS if c in val.columns]).merge(
            counts, on=["session_id", "window_index"], how="left"
        )
    return val


def load_test_df() -> pd.DataFrame:
    df = pd.read_csv(SESSIONS_TEST_PATH)
    df["reconstruction_loss"] = pd.to_numeric(df["reconstruction_loss"], errors="coerce")
    df["group"] = df["user_id"].apply(map_group)
    df = df[df["group"].notna() & df["reconstruction_loss"].notna()].copy()

    with sqlite3.connect(DB_PATH) as conn:
        counts = pd.read_sql_query(
            f"SELECT session_id, window_index, {', '.join(SAMPLE_COLS)} FROM behavior_windows",
            conn,
        )

    merged = df.merge(counts, on=["session_id", "window_index"], how="left")
    return merged


def session_escalated(sub: pd.DataFrame, tau1: float, tau2: float) -> bool:
    if sub.empty:
        return False
    sub = sub.sort_values("window_index")
    losses = sub["reconstruction_loss"].to_numpy()
    idxs = sub["window_index"].to_numpy()

    if np.any(losses >= tau2):
        return True

    obs_mask = (losses >= tau1) & (losses < tau2)
    for i in range(len(losses) - 1):
        if obs_mask[i] and obs_mask[i + 1] and (idxs[i + 1] == idxs[i] + 1):
            return True
    return False


def evaluate_threshold(val_all: pd.DataFrame, test_all: pd.DataFrame, k: int):
    val_f = val_all[
        (val_all["dwell_samples_count"] >= k) & (val_all["flight_samples_count"] >= k)
    ]
    test_f = test_all[
        (test_all["dwell_samples_count"] >= k) & (test_all["flight_samples_count"] >= k)
    ]

    tau1 = float(np.percentile(val_f["reconstruction_loss"], 95))
    tau2 = float(np.percentile(val_f["reconstruction_loss"], 99))

    owner_w = test_f[test_f["group"] == "owner_test"]
    other_w = test_f[test_f["group"] != "owner_test"]

    y_w = np.concatenate([np.zeros(len(owner_w)), np.ones(len(other_w))])
    s_w = np.concatenate([owner_w["reconstruction_loss"], other_w["reconstruction_loss"]])
    auc_w = roc_auc_score(y_w, s_w) if len(np.unique(y_w)) == 2 else float("nan")

    frr_tau1 = float((owner_w["reconstruction_loss"] >= tau1).mean() * 100) if len(owner_w) else float("nan")
    frr_tau2 = float((owner_w["reconstruction_loss"] >= tau2).mean() * 100) if len(owner_w) else float("nan")
    tpr_tau1 = float((other_w["reconstruction_loss"] >= tau1).mean() * 100) if len(other_w) else float("nan")

    # Ocena na poziomie wszystkich 33 sesji testowych
    all_sessions = test_all[["session_id", "group"]].drop_duplicates()
    sess_scores, sess_labels = [], []
    owner_esc, other_esc = 0, 0
    owner_zero, other_zero = 0, 0
    detected_users = set()

    for _, row in all_sessions.iterrows():
        sid, grp = row["session_id"], row["group"]
        sub = test_f[test_f["session_id"] == sid]
        is_other = grp != "owner_test"

        if sub.empty:
            if is_other:
                other_zero += 1
            else:
                owner_zero += 1
        else:
            sess_scores.append(float(sub["reconstruction_loss"].mean()))
            sess_labels.append(1 if is_other else 0)

        esc = session_escalated(sub, tau1, tau2)
        if esc:
            if is_other:
                other_esc += 1
                detected_users.add(grp)
            else:
                owner_esc += 1

    auc_s = (
        roc_auc_score(sess_labels, sess_scores)
        if len(set(sess_labels)) == 2
        else float("nan")
    )

    print(
        f"k >= {k:2d} | "
        f"Val: {len(val_f):3d}/111 ({len(val_f)/111*100:5.1f}%), max={val_f['reconstruction_loss'].max():.4f}, "
        f"sr={val_f['reconstruction_loss'].mean():.4f}, med={val_f['reconstruction_loss'].median():.4f}, "
        f"tau1={tau1:.4f}, tau2={tau2:.4f}"
    )
    print(
        f"        | Test okna: owner={len(owner_w):2d}/43, other={len(other_w):2d}/96 | "
        f"AUC_okno={auc_w:.4f}, AUC_sesja={auc_s:.4f} | "
        f"FRR(t1)={frr_tau1:4.1f}%, FRR(t2)={frr_tau2:4.1f}%, TPR(t1)={tpr_tau1:4.1f}%"
    )
    print(
        f"        | Regula 2-stopn.: owner={owner_esc}/9 (puste sesje: {owner_zero}), "
        f"other={other_esc}/24 ({other_esc/24*100:4.1f}%, puste: {other_zero}), osoby={len(detected_users)}/8\n"
    )


def main():
    val_all = load_val_df()
    test_all = load_test_df()

    print(f"Sprawdzenie bazy: val={len(val_all)} okien | test={len(test_all)} okien")
    print(
        "Min. liczniki w walidacji:",
        {c: int(val_all[c].min()) for c in SAMPLE_COLS},
    )
    print(
        "Min. liczniki w tescie:   ",
        {c: int(test_all[c].min()) for c in SAMPLE_COLS},
    )
    print("\nTop 5 najwiekszych bledow MSE w walidacji:")
    print(
        val_all.nlargest(5, "reconstruction_loss")[
            ["session_id", "window_index", "reconstruction_loss"] + SAMPLE_COLS
        ].to_string(index=False)
    )
    print("\n--- Analiza progu minimalnej liczby zdarzen klawiaturowych (dwell i flight >= k) ---\n")
    for k in (1, 3, 5, 10):
        evaluate_threshold(val_all, test_all, k)


if __name__ == "__main__":
    main()