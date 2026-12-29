"""Porównanie autoenkodera prototypu z metodami referencyjnymi (OCSVM, IF, Mahalanobis)."""

import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "data" / "behavioral_data.db"
TEST_CSV_PATH = PROJECT_DIR / "data" / "sessions_test.csv"

FEATURES = [
    "dwell_time_avg",
    "flight_time_avg",
    "mouse_velocity_avg",
    "click_interval_avg",
    "mouse_distance_avg",
    "click_counts",
]


def hanley_mcneil_ci(auc: float, n_pos: int, n_neg: int) -> tuple[float, float]:
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    se = math.sqrt(
        (auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc))
        / (n_pos * n_neg)
    )
    return max(0.0, auc - 1.96 * se), min(1.0, auc + 1.96 * se)


def compute_eer(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0 * 100.0)


def evaluate_model(
    name: str,
    val_scores: np.ndarray,
    test_full_df: pd.DataFrame,
    test_comp_scores: np.ndarray,
    train_time_s: float,
    t1_override: float | None = None,
    t2_override: float | None = None,
) -> dict:
    # Kalibracja progów P95 i P99 na zbiorze walidacyjnym (identycznie jak calculate_thresholds.py)
    t1 = float(pd.Series(val_scores).quantile(0.95)) if t1_override is None else t1_override
    t2 = float(pd.Series(val_scores).quantile(0.99)) if t2_override is None else t2_override

    df = test_full_df.copy()
    comp_mask = df["is_complete"].values
    df["score"] = np.nan
    df.loc[comp_mask, "score"] = test_comp_scores

    def classify(val: float) -> str:
        if pd.isna(val):
            return "skipped_incomplete_window"
        if val < t1:
            return "normal"
        if val < t2:
            return "observation"
        return "risk"

    df["pred_decision"] = df["score"].apply(classify)

    # 1. Metryki na poziomie pojedynczego okna kompletnego
    comp = df[df["is_complete"]].copy()
    y_w = (comp["user_id"] != "owner_test").astype(int).values
    s_w = comp["score"].values
    auc_w = roc_auc_score(y_w, s_w)
    ci_w = hanley_mcneil_ci(auc_w, int(y_w.sum()), int((1 - y_w).sum()))
    eer_w = compute_eer(y_w, s_w)

    owner_w = comp[comp["user_id"] == "owner_test"]
    other_w = comp[comp["user_id"] != "owner_test"]
    frr_w_t1 = (owner_w["pred_decision"] != "normal").mean() * 100.0
    frr_w_t2 = (owner_w["pred_decision"] == "risk").mean() * 100.0
    tpr_w_t1 = (other_w["pred_decision"] != "normal").mean() * 100.0
    far_w_t1 = 100.0 - tpr_w_t1

    # 2. Metryki na poziomie średniej sesyjnej
    sess_scores = comp.groupby(["user_id", "session_id"], sort=False)["score"].mean().reset_index()
    y_s = (sess_scores["user_id"] != "owner_test").astype(int).values
    s_s = sess_scores["score"].values
    auc_s = roc_auc_score(y_s, s_s)
    ci_s = hanley_mcneil_ci(auc_s, int(y_s.sum()), int((1 - y_s).sum()))
    eer_s = compute_eer(y_s, s_s)

    # 3. Reguła dwustopniowa (>= 1 risk lub 2 kolejne observation; skipped przerywa ciągłość)
    sess_rows = []
    for (uid, sid), g in df.groupby(["user_id", "session_id"], sort=False):
        g = g.sort_values("window_index")
        decs = g["pred_decision"].tolist()
        has_risk = "risk" in decs
        has_two_obs = any(
            decs[i] == "observation" and decs[i + 1] == "observation"
            for i in range(len(decs) - 1)
        )
        sess_rows.append({"user_id": uid, "session_id": sid, "escalated": has_risk or has_two_obs})

    res = pd.DataFrame(sess_rows)
    own_s = res[res["user_id"] == "owner_test"]
    oth_s = res[res["user_id"] != "owner_test"]
    oth_u = oth_s.groupby("user_id")["escalated"].any()

    return {
        "Model": name,
        "AUC_okna": f"{auc_w:.2f} [{ci_w[0]:.2f}–{ci_w[1]:.2f}]",
        "EER_okna_%": f"{eer_w:.1f}",
        "AUC_sesji": f"{auc_s:.2f} [{ci_s[0]:.2f}–{ci_s[1]:.2f}]",
        "EER_sesji_%": f"{eer_s:.1f}",
        "Okna_FRR_t1_%": f"{frr_w_t1:.1f}",
        "Okna_risk_owner_%": f"{frr_w_t2:.1f}",
        "Okna_TPR_t1_%": f"{tpr_w_t1:.1f}",
        "Okna_FAR_t1_%": f"{far_w_t1:.1f}",
        "2st_owner_FRR": f"{int(own_s['escalated'].sum())}/{len(own_s)} ({own_s['escalated'].mean()*100:.1f}%)",
        "2st_other_sesje": f"{int(oth_s['escalated'].sum())}/{len(oth_s)} ({oth_s['escalated'].mean()*100:.1f}%)",
        "2st_other_osoby": f"{int(oth_u.sum())}/{len(oth_u)} ({oth_u.mean()*100:.1f}%)",
        "Czas_treningu_ms": f"{train_time_s * 1000:.1f}",
        "tau1": t1,
        "tau2": t2,
    }


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Brak bazy danych: {DB_PATH}")
    if not TEST_CSV_PATH.exists():
        raise FileNotFoundError(f"Skopiuj sessions_test.csv do: {TEST_CSV_PATH}")

    conn = sqlite3.connect(DB_PATH)
    db_df = pd.read_sql_query(
        """
        SELECT
            s.session_id,
            s.user_id AS db_user_id,
            s.label,
            s.started_at,
            bw.window_index,
            bw.dwell_time_avg,
            bw.flight_time_avg,
            bw.mouse_velocity_avg,
            bw.click_interval_avg,
            bw.mouse_distance_avg,
            bw.click_counts,
            bw.reconstruction_loss AS db_loss,
            bw.analysis_decision AS db_decision
        FROM behavior_windows bw
        INNER JOIN sessions s ON bw.session_id = s.session_id
        ORDER BY s.started_at, bw.window_index
        """,
        conn,
    )
    conn.close()

    # 1. Chronologiczny podział 80/20 zbioru owner_normal (identycznie jak model/train.py)
    normal_df = db_df[db_df["label"] == "owner_normal"].copy()
    normal_sessions = normal_df["session_id"].unique()
    split_idx = int(len(normal_sessions) * 0.8)
    train_sessions = normal_sessions[:split_idx]
    val_sessions = normal_sessions[split_idx:]

    train_df = normal_df[normal_df["session_id"].isin(train_sessions)].dropna(subset=FEATURES).copy()
    val_df = normal_df[normal_df["session_id"].isin(val_sessions)].dropna(subset=FEATURES).copy()

    # 2. Dopasowanie dokładnych 33 sesji testowych z sessions_test.csv do cech z bazy SQLite
    test_meta = pd.read_csv(TEST_CSV_PATH)
    test_full = test_meta.merge(
        db_df[["session_id", "window_index"] + FEATURES + ["db_loss"]],
        on=["session_id", "window_index"],
        how="left",
        validate="one_to_one",
    )
    test_full["is_complete"] = test_full[FEATURES].notna().all(axis=1)

    # Kontrola spójności z Tabelami 5–7 w pracy
    print("=== KONTROLA SPÓJNOŚCI DANYCH ===")
    print(f"owner_normal trening:   {len(train_sessions)} sesji, {len(train_df)} okien kompletnych (oczekiwane: 88 / 389)")
    print(f"owner_normal walidacja: {len(val_sessions)} sesji, {len(val_df)} okien kompletnych (oczekiwane: 22 / 111)")
    n_own = test_full.loc[test_full["user_id"] == "owner_test", "is_complete"].sum()
    n_oth = test_full.loc[test_full["user_id"] != "owner_test", "is_complete"].sum()
    print(f"owner_test:             9 sesji, {n_own} okien kompletnych (oczekiwane: 43)")
    print(f"other_user:             24 sesje, {n_oth} okien kompletnych (oczekiwane: 96)")

    ae_diff = (test_full.loc[test_full["is_complete"], "reconstruction_loss"] - test_full.loc[test_full["is_complete"], "db_loss"]).abs().max()
    print(f"Maks. różnica MSE (CSV vs baza): {ae_diff:.2e}\n")

    # 3. Standaryzacja Z-score dopasowana wyłącznie na 389 oknach treningowych
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURES].values)
    X_val = scaler.transform(val_df[FEATURES].values)
    X_test_comp = scaler.transform(test_full.loc[test_full["is_complete"], FEATURES].values)

    results = []

    # Model 1: Autoenkoder (zamrożone wyniki z prototypu)
    results.append(
        evaluate_model(
            name="Autoenkoder (prototyp)",
            val_scores=np.array([0.0]),
            test_full_df=test_full,
            test_comp_scores=test_full.loc[test_full["is_complete"], "reconstruction_loss"].values,
            train_time_s=3.38,  # mediana z Tabeli 8
            t1_override=0.3921334594488144,
            t2_override=0.7849809646606447,
        )
    )

    # Model 2: One-Class SVM (jądro RBF, nu=0.05)
    t0 = time.perf_counter()
    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
    ocsvm.fit(X_train)
    t_ocsvm = time.perf_counter() - t0
    results.append(
        evaluate_model(
            name="One-Class SVM (RBF, nu=0,05)",
            val_scores=-ocsvm.decision_function(X_val),
            test_full_df=test_full,
            test_comp_scores=-ocsvm.decision_function(X_test_comp),
            train_time_s=t_ocsvm,
        )
    )

    # Model 3: Isolation Forest
    t0 = time.perf_counter()
    iso = IsolationForest(n_estimators=100, random_state=42)
    iso.fit(X_train)
    t_iso = time.perf_counter() - t0
    results.append(
        evaluate_model(
            name="Isolation Forest (100 drzew)",
            val_scores=-iso.score_samples(X_val),
            test_full_df=test_full,
            test_comp_scores=-iso.score_samples(X_test_comp),
            train_time_s=t_iso,
        )
    )

    # Model 4: Odległość Mahalanobisa (kowariancja empiryczna)
    t0 = time.perf_counter()
    cov = EmpiricalCovariance().fit(X_train)
    t_mah = time.perf_counter() - t0
    results.append(
        evaluate_model(
            name="Odległość Mahalanobisa",
            val_scores=cov.mahalanobis(X_val),
            test_full_df=test_full,
            test_comp_scores=cov.mahalanobis(X_test_comp),
            train_time_s=t_mah,
        )
    )

    res_df = pd.DataFrame(results)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print("=== PORÓWNANIE MODELI ===")
    print(res_df.drop(columns=["tau1", "tau2"]).to_string(index=False))
    print("\n=== PROGI WALIDACYJNE (P95 / P99) ===")
    print(res_df[["Model", "tau1", "tau2"]].to_string(index=False))


if __name__ == "__main__":
    main()