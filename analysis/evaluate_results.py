"""Analiza wyników eksperymentalnych."""

import json
import math
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))

DB_PATH = PROJECT_DIR / "data" / "behavioral_data.db"
SCORED_CSV_PATH = PROJECT_DIR / "data" / "behavior_dataset_scored.csv"
TEST_CSV_PATH = PROJECT_DIR / "data" / "sessions_test.csv"
SAVE_DIR = PROJECT_DIR / "model" / "saved_model"
THRESHOLDS_PATH = SAVE_DIR / "thresholds.json"

FEATURES = [
    "dwell_time_avg",
    "flight_time_avg",
    "mouse_distance_avg",
    "mouse_velocity_avg",
    "click_interval_avg",
    "click_counts",
]


def map_group(val: str) -> str | None:
    s = str(val).strip()
    if s == "owner_test":
        return "owner_test"
    if s.startswith("other_user_") and s.removeprefix("other_user_").isdigit():
        return s
    if s.startswith("user_") and s.removeprefix("user_").isdigit():
        return f"other_{s}"
    return None


def classify_loss(loss: float, tau1: float, tau2: float) -> str:
    if pd.isna(loss):
        return "skipped_incomplete_window"
    if loss < tau1:
        return "normal"
    if loss < tau2:
        return "observation"
    return "risk"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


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


def main():
    with THRESHOLDS_PATH.open("r", encoding="utf-8") as f:
        th = json.load(f)
    tau1 = float(th["THRESHOLD_WARNING"])
    tau2 = float(th["THRESHOLD_HIGH_RISK"])
    print(f"Progi z thresholds.json: tau1 = {tau1:.4f}, tau2 = {tau2:.4f}\n")

    # 1. Zbiór owner_normal z bazy SQLite: daty, kompletność (Tabela 6) i korelacje (Tabela 7)
    train_df = None
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            norm_df = pd.read_sql_query(
                """
                SELECT s.session_id, s.started_at, bw.window_index,
                       bw.dwell_time_avg, bw.flight_time_avg,
                       bw.mouse_distance_avg, bw.mouse_velocity_avg,
                       bw.click_interval_avg, bw.click_counts
                FROM behavior_windows bw
                INNER JOIN sessions s ON bw.session_id = s.session_id
                WHERE s.label = 'owner_normal'
                ORDER BY s.started_at, bw.window_index
                """,
                conn,
            )

        norm_sessions_df = norm_df[["session_id", "started_at"]].drop_duplicates()
        norm_sessions_df["date"] = pd.to_datetime(norm_sessions_df["started_at"]).dt.date
        per_day = norm_sessions_df.groupby("date")["session_id"].nunique()

        all_sids = norm_sessions_df["session_id"].to_numpy()
        split_idx = int(len(all_sids) * 0.8)
        train_sids, val_sids = all_sids[:split_idx], all_sids[split_idx:]

        train_all = norm_df[norm_df["session_id"].isin(train_sids)]
        val_all = norm_df[norm_df["session_id"].isin(val_sids)]
        train_df = train_all.dropna(subset=FEATURES)
        val_comp = val_all.dropna(subset=FEATURES)

        print("=== ZBIÓR WZORCOWY owner_normal (TABELA 6) ===")
        print(
            f"Okres: {per_day.index.min()} .. {per_day.index.max()} ({len(per_day)} dni; "
            f"{per_day.min()}–{per_day.max()} sesji/dzień, śr. {per_day.mean():.1f})"
        )
        print(
            f"Trening:   {len(train_sids)} sesji | {len(train_all)} okien | "
            f"kompletne: {len(train_df)} ({len(train_df)/len(train_all)*100:.1f}%)"
        )
        print(
            f"Walidacja: {len(val_sids)} sesji | {len(val_all)} okien | "
            f"kompletne: {len(val_comp)} ({len(val_comp)/len(val_all)*100:.1f}%)\n"
        )

        print(f"=== MACIERZ KORELACJI CECH (TABELA 7, n = {len(train_df)}) ===")
        print(train_df[FEATURES].corr().round(2).to_string())
        print()

    # 2. Rozkład walidacyjny MSE i bootstrap progów po sesjach (podrozdział 4.2)
    if SCORED_CSV_PATH.exists():
        scored = pd.read_csv(SCORED_CSV_PATH)
        scored["reconstruction_loss"] = pd.to_numeric(scored["reconstruction_loss"], errors="coerce")
        norm_s = scored[scored["label"] == "owner_normal"]["session_id"].unique()
        val_s = norm_s[int(len(norm_s) * 0.8) :]
        val_df = scored[
            (scored["label"] == "owner_normal")
            & (scored["session_id"].isin(val_s))
            & (scored["reconstruction_loss"].notna())
        ].copy()
        val_losses = val_df["reconstruction_loss"].to_numpy()
        val_decs = pd.Series([classify_loss(v, tau1, tau2) for v in val_losses])

        by_sess = [g["reconstruction_loss"].to_numpy() for _, g in val_df.groupby("session_id")]
        rng = np.random.default_rng(42)
        b_t1, b_t2 = [], []
        for _ in range(10_000):
            idx = rng.integers(0, len(by_sess), size=len(by_sess))
            sample = np.concatenate([by_sess[i] for i in idx])
            b_t1.append(np.quantile(sample, 0.95))
            b_t2.append(np.quantile(sample, 0.99))

        print("=== WALIDACJA I BOOTSTRAP PROGÓW (10 000 LOSOWAŃ PO SESJACH) ===")
        print(
            f"n={len(val_losses)} okien | śr.={val_losses.mean():.4f} | "
            f"mediana={np.median(val_losses):.4f} | maks.={val_losses.max():.4f}"
        )
        for st in ("normal", "observation", "risk"):
            cnt = int((val_decs == st).sum())
            print(f"  {st:11s}: {cnt:3d} ({cnt/len(val_losses)*100:.1f}%)")
        print(f"tau1 95% CI: [{np.quantile(b_t1, 0.025):.2f}; {np.quantile(b_t1, 0.975):.2f}]")
        print(f"tau2 95% CI: [{np.quantile(b_t2, 0.025):.2f}; {np.quantile(b_t2, 0.975):.2f}]\n")

    # 3. Niezależny zbiór testowy (podrozdział 4.3, Tabele 6, 8, 9)
    test_df = pd.read_csv(TEST_CSV_PATH)
    test_df["group"] = test_df["user_id"].apply(map_group)
    test_df = test_df[test_df["group"].notna()].copy()
    test_df["reconstruction_loss"] = pd.to_numeric(test_df["reconstruction_loss"], errors="coerce")
    test_df["decision"] = test_df["reconstruction_loss"].apply(lambda v: classify_loss(v, tau1, tau2))

    print("=== KOMPLETNOŚĆ ZBIORU TESTOWEGO (TABELA 6) ===")
    for label_name, sub in [
        ("owner_test", test_df[test_df["group"] == "owner_test"]),
        ("other_user", test_df[test_df["group"] != "owner_test"]),
    ]:
        n_s = sub["session_id"].nunique()
        n_w = len(sub)
        n_c = int(sub["reconstruction_loss"].notna().sum())
        print(f"{label_name:10s}: {n_s:2d} sesji | {n_w:3d} okien | kompletne: {n_c:2d} ({n_c/n_w*100:.1f}%)")

    comp = test_df[test_df["reconstruction_loss"].notna()].copy()
    per_sess_comp = comp.groupby("session_id").size()
    print(f"Zakres kompletnych okien w 33 sesjach testowych: {per_sess_comp.min()}–{per_sess_comp.max()}\n")

    owner_w = comp[comp["group"] == "owner_test"]["reconstruction_loss"].to_numpy()
    other_w = comp[comp["group"] != "owner_test"]["reconstruction_loss"].to_numpy()
    y_w = np.concatenate([np.zeros(len(owner_w)), np.ones(len(other_w))])
    s_w = np.concatenate([owner_w, other_w])
    auc_w = roc_auc_score(y_w, s_w)
    ci_w = hanley_mcneil_ci(auc_w, len(other_w), len(owner_w))
    eer_w = compute_eer(y_w, s_w)
    u_w_1 = mannwhitneyu(other_w, owner_w, alternative="greater")
    u_w_2 = mannwhitneyu(other_w, owner_w, alternative="two-sided")

    k_own_t1 = int((owner_w >= tau1).sum())
    k_own_t2 = int((owner_w >= tau2).sum())
    ci_own_t1 = wilson_ci(k_own_t1, len(owner_w))
    ci_own_t2 = wilson_ci(k_own_t2, len(owner_w))
    tpr_t1 = (other_w >= tau1).mean() * 100.0
    far_t1 = 100.0 - tpr_t1
    far_t2 = (other_w < tau2).mean() * 100.0

    print("=== POJEDYNCZE OKNA KOMPLETNE ===")
    print(f"owner_test (n={len(owner_w)}): śr.={owner_w.mean():.4f} (+/- {owner_w.std(ddof=1)/math.sqrt(len(owner_w)):.4f})")
    print(f"other_user (n={len(other_w)}): śr.={other_w.mean():.4f} (+/- {other_w.std(ddof=1)/math.sqrt(len(other_w)):.4f})")
    print(f"owner_test FRR(tau1)={k_own_t1}/{len(owner_w)} ({k_own_t1/len(owner_w)*100:.1f}%, Wilson 95% CI: {ci_own_t1[0]:.1f}–{ci_own_t1[1]:.1f}%)")
    print(f"owner_test risk(tau2)={k_own_t2}/{len(owner_w)} ({k_own_t2/len(owner_w)*100:.1f}%, Wilson 95% CI: {ci_own_t2[0]:.1f}–{ci_own_t2[1]:.1f}%)")
    print(f"other_user TPR(tau1)={tpr_t1:.1f}% | FAR(tau1)={far_t1:.1f}% | FAR(tau2)={far_t2:.1f}%")
    print(f"Mann-Whitney U={u_w_1.statistic:.1f}, p(1-str)={u_w_1.pvalue:.4f}, p(2-str)={u_w_2.pvalue:.4f}")
    print(f"ROC AUC={auc_w:.4f} (95% CI: {ci_w[0]:.2f}–{ci_w[1]:.2f}), EER={eer_w:.1f}%\n")

    # 4. Poziom średniej sesyjnej
    sess = comp.groupby(["group", "session_id"], sort=False)["reconstruction_loss"].mean().reset_index()
    owner_s = sess[sess["group"] == "owner_test"]["reconstruction_loss"].to_numpy()
    other_s = sess[sess["group"] != "owner_test"]["reconstruction_loss"].to_numpy()
    y_s = np.concatenate([np.zeros(len(owner_s)), np.ones(len(other_s))])
    s_s = np.concatenate([owner_s, other_s])
    auc_s = roc_auc_score(y_s, s_s)
    ci_s = hanley_mcneil_ci(auc_s, len(other_s), len(owner_s))
    eer_s = compute_eer(y_s, s_s)
    u_s_1 = mannwhitneyu(other_s, owner_s, alternative="greater")
    u_s_2 = mannwhitneyu(other_s, owner_s, alternative="two-sided")

    print("=== ŚREDNIA SESYJNA (33 SESJE) ===")
    print(f"owner_test (n={len(owner_s)}): śr.={owner_s.mean():.4f} | other_user (n={len(other_s)}): śr.={other_s.mean():.4f}")
    print(f"Mann-Whitney U={u_s_1.statistic:.1f}, p(1-str)={u_s_1.pvalue:.4f}, p(2-str)={u_s_2.pvalue:.4f}")
    print(f"ROC AUC={auc_s:.4f} (95% CI: {ci_s[0]:.2f}–{ci_s[1]:.2f}), EER={eer_s:.1f}%\n")

    # 5. Wyniki indywidualne i micro/macro (Tabela 8)
    other_groups = sorted(
        [g for g in test_df["group"].unique() if g != "owner_test"],
        key=lambda x: int(x.split("_")[-1]),
    )
    tab8_rows = []
    macro_collect = []

    for grp in ["owner_test"] + other_groups:
        sub_all = test_df[test_df["group"] == grp]
        sub_c = comp[comp["group"] == grp]
        n_c, n_all = len(sub_c), len(sub_all)
        p_norm = (sub_c["decision"] == "normal").mean() * 100.0
        p_obs = (sub_c["decision"] == "observation").mean() * 100.0
        p_risk = (sub_c["decision"] == "risk").mean() * 100.0
        p_alert = p_obs + p_risk
        mean_mse = float(sub_c["reconstruction_loss"].mean())

        if grp == "owner_test":
            u_auc_str = "—"
        else:
            u_s = sess[sess["group"] == grp]["reconstruction_loss"].to_numpy()
            u_auc = roc_auc_score(
                np.concatenate([np.zeros(len(owner_s)), np.ones(len(u_s))]),
                np.concatenate([owner_s, u_s]),
            )
            u_auc_str = f"{u_auc:.2f}"
            macro_collect.append((n_c, n_c / n_all * 100.0, mean_mse, p_norm, p_obs, p_risk, p_alert, u_auc))

        tab8_rows.append(
            {
                "Zbiór": grp,
                "Okna_kompl": f"{n_c} ({n_c/n_all*100:.1f}%)",
                "Sr_MSE": f"{mean_mse:.4f}",
                "normal_%": f"{p_norm:.1f}%",
                "obs_%": f"{p_obs:.1f}%",
                "risk_%": f"{p_risk:.1f}%",
                "Alerty_%": f"{p_alert:.1f}%",
                "AUC_sesji": u_auc_str,
            }
        )

    oth_all = test_df[test_df["group"] != "owner_test"]
    oth_c = comp[comp["group"] != "owner_test"]
    tab8_rows.append(
        {
            "Zbiór": "other_user (micro)",
            "Okna_kompl": f"{len(oth_c)} ({len(oth_c)/len(oth_all)*100:.1f}%)",
            "Sr_MSE": f"{oth_c['reconstruction_loss'].mean():.4f}",
            "normal_%": f"{(oth_c['decision']=='normal').mean()*100:.1f}%",
            "obs_%": f"{(oth_c['decision']=='observation').mean()*100:.1f}%",
            "risk_%": f"{(oth_c['decision']=='risk').mean()*100:.1f}%",
            "Alerty_%": f"{(oth_c['decision']!='normal').mean()*100:.1f}%",
            "AUC_sesji": f"{auc_s:.2f}",
        }
    )
    m_arr = np.array(macro_collect)
    tab8_rows.append(
        {
            "Zbiór": "other_user (macro)",
            "Okna_kompl": f"{m_arr[:,0].mean():.0f} ({m_arr[:,1].mean():.1f}%)",
            "Sr_MSE": f"{m_arr[:,2].mean():.4f}",
            "normal_%": f"{m_arr[:,3].mean():.1f}%",
            "obs_%": f"{m_arr[:,4].mean():.1f}%",
            "risk_%": f"{m_arr[:,5].mean():.1f}%",
            "Alerty_%": f"{m_arr[:,6].mean():.1f}%",
            "AUC_sesji": f"{m_arr[:,7].mean():.2f}",
        }
    )

    print("=== WYNIKI INDYWIDUALNE (TABELA 8) ===")
    print(pd.DataFrame(tab8_rows).to_string(index=False))
    print()

    # 6. Reguły decyzyjne na poziomie sesji (Tabela 9)
    rows = []
    for (grp, sid), g in test_df.groupby(["group", "session_id"], sort=False):
        g = g.sort_values("window_index")
        decs = g["decision"].tolist()
        idxs = g["window_index"].tolist()
        comp_decs = [d for d in decs if d != "skipped_incomplete_window"]
        n_alerts = sum(d in ("observation", "risk") for d in comp_decs)
        has_risk = "risk" in comp_decs
        obs_idxs = [idx for idx, d in zip(idxs, decs) if d == "observation"]
        two_obs_strict = any(obs_idxs[i + 1] == obs_idxs[i] + 1 for i in range(len(obs_idxs) - 1))
        two_obs_skip = any(
            comp_decs[i] == "observation" and comp_decs[i + 1] == "observation"
            for i in range(len(comp_decs) - 1)
        )
        rows.append(
            {
                "group": grp,
                "session_id": sid,
                "ge1_alert": n_alerts >= 1,
                "ge1_risk": has_risk,
                "ge2_alerts": n_alerts >= 2,
                "two_step_strict": has_risk or two_obs_strict,
                "two_step_ignore_skipped": has_risk or two_obs_skip,
                "two_obs_only": (not has_risk) and two_obs_strict,
            }
        )
    rdf = pd.DataFrame(rows)
    own_r = rdf[rdf["group"] == "owner_test"]
    oth_r = rdf[rdf["group"] != "owner_test"]

    print("=== REGUŁY SESYJNE (TABELA 9, 95% PRZEDZIAŁY WILSONA) ===")
    for col, label in [
        ("ge1_alert", ">= 1 alert"),
        ("ge1_risk", ">= 1 okno risk"),
        ("ge2_alerts", ">= 2 dowolne alerty"),
        ("two_step_strict", "Reguła dwustopniowa (ścisła)"),
        ("two_step_ignore_skipped", "Reguła dwustopniowa (ignorując NULL)"),
    ]:
        k_o, n_o = int(own_r[col].sum()), len(own_r)
        k_s, n_s = int(oth_r[col].sum()), len(oth_r)
        u_det = oth_r.groupby("group")[col].any()
        k_u, n_u = int(u_det.sum()), len(u_det)
        ci_o, ci_s_w, ci_u = wilson_ci(k_o, n_o), wilson_ci(k_s, n_s), wilson_ci(k_u, n_u)
        print(
            f"{label:38s} | owner: {k_o}/{n_o} ({k_o/n_o*100:4.1f}%) [{ci_o[0]:.1f}–{ci_o[1]:.1f}%] | "
            f"other sesje: {k_s:2d}/{n_s} ({k_s/n_s*100:4.1f}%) [{ci_s_w[0]:.1f}–{ci_s_w[1]:.1f}%] | "
            f"osoby: {k_u}/{n_u} ({k_u/n_u*100:5.1f}%) [{ci_u[0]:.1f}–{ci_u[1]:.1f}%]"
        )

    # 7. Podstawowe parametry wydajnościowe modułu oceny na CPU (Tabela 11)
    print("\n=== PARAMETRY WYDAJNOŚCIOWE MODUŁU OCENY (TABELA 11) ===")
    try:
        from model.predict import BehaviorEvaluator

        evaluator = BehaviorEvaluator()
        n_params = sum(p.numel() for p in evaluator.model.parameters())
        artifact_bytes = sum(
            (SAVE_DIR / fname).stat().st_size
            for fname in ("autoencoder_weights.pt", "scaler.pkl", "thresholds.json")
        )
        sample_vec = {
            "dwell_time_avg": 130.0,
            "flight_time_avg": 250.0,
            "mouse_velocity_avg": 400.0,
            "click_interval_avg": 3500.0,
            "mouse_distance_avg": 20.0,
            "click_counts": 4,
        }
        evaluator.predict_window(sample_vec)  # rozgrzewka
        times_ms = []
        for _ in range(100):
            t0 = time.perf_counter()
            evaluator.predict_window(sample_vec)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        print(f"Liczba parametrów modelu: {n_params:,}".replace(",", " "))
        print(f"Rozmiar plików artefaktów: {artifact_bytes / 1_000_000:.2f} MB ({artifact_bytes} B)")
        print(f"Czas oceny 1 okna (100 prób): mediana {np.median(times_ms):.2f} ms (maks. {np.max(times_ms):.2f} ms)")
    except Exception as exc:
        print(f"Pominięto benchmark CPU: {exc}")


if __name__ == "__main__":
    main()