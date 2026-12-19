"""Proof Before Payout urgency model, built from scratch for this project.

Data: official PetFinder.my AI Fur Good starter archive, downloaded from the
competition data page by a joined participant.
Licence: Subject to Competition Rules. No participant notebooks, code,
models, or findings used. Live petfinder.my was not scraped.

Target: AdoptionSpeed == 4, the slowest adoption category in the starter
labels (long-stay / not adopted within the observation window). The archive
ships no data dictionary, so day boundaries per class are not asserted from
the archive itself; class 4 is used as the explicit long-stay label.

Validation: 5-fold GroupKFold by RescuerID. Rationale from the data itself:
train and test RescuerID sets have zero overlap, so production scoring faces
unseen rescuers; random folds would let the model memorise rescuers.
Rescuer listing-count features are computed inside each training fold only,
so validation rescuers correctly appear as unseen (count 0).
"""
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL = ROOT / "data" / "official" / "petfinder-adoption-prediction"
DERIVED = ROOT / "data" / "official" / "derived"
OUT = ROOT / "outputs"
DERIVED.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)
ZIP = Path.home() / ("workspace/browser_downloads/sess-3390544988/"
                     "browser-download-20261216T041316.593766091Z-0-"
                     "petfinder-ai-fur-good.zip")


def aggregate_sentiment_metadata(pet_ids):
    """Stream sentiment + first-photo metadata JSONs from the archive.

    Only compact numeric summaries are kept; images are never extracted.
    Results are cached as CSV so reruns do not rescan the 3 GB archive.
    """
    cache = DERIVED / "sentiment_metadata_summary.csv"
    if cache.exists():
        return pd.read_csv(cache)
    wanted = set(pet_ids)
    rows = {}
    with zipfile.ZipFile(ZIP) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith("petfinder-adoption-prediction/train_sentiment/"):
                pid = Path(name).stem
                if pid not in wanted:
                    continue
                obj = json.loads(z.read(name))
                ds = obj.get("documentSentiment") or {}
                rows.setdefault(pid, {}).update(
                    sent_score=ds.get("score"), sent_magnitude=ds.get("magnitude"),
                    sent_entities=len(obj.get("entities") or []),
                    sent_sentences=len(obj.get("sentences") or []))
            elif name.startswith("petfinder-adoption-prediction/train_metadata/"):
                stem = Path(name).stem
                if not stem.endswith("-1"):
                    continue
                pid = stem[:-2]
                if pid not in wanted:
                    continue
                obj = json.loads(z.read(name))
                labels = obj.get("labelAnnotations") or []
                colors = ((obj.get("imagePropertiesAnnotation") or {})
                          .get("dominantColors") or {}).get("colors") or []
                crops = ((obj.get("cropHintsAnnotation") or {})
                         .get("cropHints") or [])
                rows.setdefault(pid, {}).update(
                    meta_label_count=len(labels),
                    meta_top_label_score=max((l.get("score", 0) for l in labels),
                                             default=np.nan),
                    meta_color_count=len(colors),
                    meta_top_color_frac=max((c.get("pixelFraction", 0)
                                             for c in colors), default=np.nan),
                    meta_crop_conf=(crops[0].get("confidence")
                                    if crops else np.nan))
    df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("PetID")
    df = df.reset_index()
    df.to_csv(cache, index=False)
    return df


def add_features(df):
    d = df.copy()
    desc = d["Description"].fillna("")
    d["desc_chars"] = desc.str.len()
    d["desc_words"] = desc.str.split().str.len().fillna(0)
    d["desc_has_digit"] = desc.str.contains(r"\d").astype(int)
    d["desc_exclaim"] = desc.str.count("!")
    d["name_missing"] = d["Name"].isna().astype(int)
    d["name_len"] = d["Name"].fillna("").str.len()
    d["age_log"] = np.log1p(d["Age"].clip(upper=240))
    d["fee_log"] = np.log1p(d["Fee"])
    d["fee_free"] = (d["Fee"] == 0).astype(int)
    d["photo_zero"] = (d["PhotoAmt"] == 0).astype(int)
    d["mixed_breed"] = ((d["Breed2"] > 0) & (d["Breed2"] != d["Breed1"])).astype(int)
    d["color_count"] = ((d["Color1"] > 0).astype(int) + (d["Color2"] > 0).astype(int)
                        + (d["Color3"] > 0).astype(int))
    return d


CAT = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
       "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
       "Health", "State"]
NUM_BASE = ["Age", "age_log", "Quantity", "Fee", "fee_log", "fee_free",
            "VideoAmt", "PhotoAmt", "photo_zero", "mixed_breed", "color_count"]
# NOTE: rescuer listing count is deliberately NOT a model feature. Under the
# unseen-rescuer regime (train/test RescuerID overlap is zero) it shifts
# distribution between folds and hurt grouped-CV AUC and calibration in our
# own test (0.7305 with it vs 0.7566 without). It stays an EDA finding.
NUM_TEXT = ["desc_chars", "desc_words", "desc_has_digit", "desc_exclaim",
            "name_missing", "name_len", "sent_score", "sent_magnitude",
            "sent_entities", "sent_sentences", "meta_label_count",
            "meta_top_label_score", "meta_color_count", "meta_top_color_frac",
            "meta_crop_conf", "has_sentiment", "has_metadata"]


def metrics(y, p):
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
    }


def decile_table(y, p):
    order = np.argsort(-p)
    y = np.asarray(y)[order]
    p = np.asarray(p)[order]
    rows = []
    for i in range(10):
        lo, hi = i * len(y) // 10, (i + 1) * len(y) // 10
        rows.append({"decile": i + 1, "n": int(hi - lo),
                     "mean_pred": round(float(p[lo:hi].mean()), 4),
                     "actual_rate": round(float(y[lo:hi].mean()), 4)})
    base = float(np.mean(y))
    rows[0]["lift_top_decile"] = round(rows[0]["actual_rate"] / base, 3)
    return rows


def main():
    train = pd.read_csv(OFFICIAL / "train" / "train.csv")
    test = pd.read_csv(OFFICIAL / "test" / "test.csv")
    states = pd.read_csv(OFFICIAL / "state_labels.csv")
    train["long_stay"] = (train["AdoptionSpeed"] == 4).astype(int)

    # ---------- EDA (our own counts) ----------
    eda = {}
    eda["train_rows"], eda["test_rows"] = len(train), len(test)
    eda["adoption_speed_counts"] = {int(k): int(v) for k, v in
                                    train.AdoptionSpeed.value_counts().sort_index().items()}
    eda["adoption_speed_share_pct"] = {int(k): round(float(v), 2) for k, v in
                                       (train.AdoptionSpeed.value_counts(normalize=True)
                                        .sort_index() * 100).items()}
    eda["long_stay_rate"] = round(float(train.long_stay.mean()), 4)
    eda["rescuer_unique_train"] = int(train.RescuerID.nunique())
    eda["rescuer_unique_test"] = int(test.RescuerID.nunique())
    eda["rescuer_overlap_train_test"] = int(len(set(train.RescuerID) & set(test.RescuerID)))

    def rate_by(col, labels=None, min_n=30):
        g = train.groupby(col).long_stay.agg(["mean", "count"])
        g = g[g["count"] >= min_n].sort_values("mean", ascending=False)
        out = {}
        for k, r in g.iterrows():
            key = labels.get(k, k) if labels else k
            out[str(key)] = {"rate": round(float(r["mean"]), 4), "n": int(r["count"])}
        return out

    state_map = dict(zip(states.StateID, states.StateName))
    eda["rate_by_type"] = rate_by("Type", {1: "dog", 2: "cat"})
    train["age_band"] = pd.cut(train.Age, [-1, 1, 3, 6, 12, 24, 60, 1000],
                               labels=["0-1mo", "2-3mo", "4-6mo", "7-12mo",
                                       "13-24mo", "25-60mo", "61mo+"])
    eda["rate_by_age_band"] = rate_by("age_band")
    train["photo_band"] = pd.cut(train.PhotoAmt, [-1, 0, 1, 3, 5, 100],
                                 labels=["0", "1", "2-3", "4-5", "6+"])
    eda["rate_by_photo_band"] = rate_by("photo_band")
    desc_len = train.Description.fillna("").str.len()
    train["desc_band"] = pd.qcut(desc_len.rank(method="first"), 4,
                                 labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
    eda["rate_by_desc_quartile"] = rate_by("desc_band")
    rescuer_n = train.RescuerID.value_counts()
    train["rescuer_size"] = train.RescuerID.map(rescuer_n)
    train["rescuer_band"] = pd.cut(train.rescuer_size, [0, 1, 2, 5, 20, 100000],
                                   labels=["1", "2", "3-5", "6-20", "21+"])
    eda["rate_by_rescuer_band"] = rate_by("rescuer_band")
    eda["rate_by_state"] = rate_by("State", state_map)
    eda["fee_free_share"] = round(float((train.Fee == 0).mean()), 4)
    eda["fee_median_paid"] = float(train.loc[train.Fee > 0, "Fee"].median())
    train["fee_band"] = pd.cut(train.Fee, [-1, 0, 50, 150, 100000],
                               labels=["free", "1-50", "51-150", "151+"])
    eda["rate_by_fee_band"] = rate_by("fee_band")
    for c in ["Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
              "Sterilized", "Health"]:
        eda[f"rate_by_{c.lower()}"] = rate_by(c)
    eda["missing"] = {c: int(train[c].isna().sum())
                      for c in train.columns if train[c].isna().any()}

    # ---------- Features ----------
    agg = aggregate_sentiment_metadata(train.PetID)
    eda["sentiment_coverage"] = int(agg.sent_score.notna().sum()) if "sent_score" in agg else 0
    eda["metadata_coverage"] = int(agg.meta_label_count.notna().sum()) if "meta_label_count" in agg else 0
    d = add_features(train.merge(agg, on="PetID", how="left"))
    d["has_sentiment"] = d.get("sent_score", pd.Series(index=d.index)).notna().astype(int)
    d["has_metadata"] = d.get("meta_label_count", pd.Series(index=d.index)).notna().astype(int)
    for c in NUM_TEXT:
        if c not in d:
            d[c] = np.nan
    y = d["long_stay"].values
    groups = d["RescuerID"].values

    def run_cv(feature_set, model_fn):
        oof = np.zeros(len(d))
        gkf = GroupKFold(5)
        for tr_idx, va_idx in gkf.split(d, y, groups):
            counts = d.iloc[tr_idx].RescuerID.value_counts()
            dd = d.copy()
            dd["rescuer_count_log"] = np.log1p(
                dd.RescuerID.map(counts).fillna(0))
            X = dd[feature_set].copy()
            for c in CAT:
                if c in X:
                    X[c] = X[c].astype("category")
            model = model_fn()
            model.fit(X.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        return oof

    def lgbm():
        # Small, heavily regularised trees: our own grouped-CV test showed
        # this beats a 500-tree/63-leaf config (AUC 0.7566 vs 0.7426) and
        # keeps the serving artifact small for client-side inference.
        return LGBMClassifier(n_estimators=300, learning_rate=0.03,
                              num_leaves=15, min_child_samples=80,
                              subsample=0.85, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=5.0,
                              random_state=42, n_jobs=4, verbose=-1)

    results = {}
    oof_tab = run_cv(CAT + NUM_BASE, lgbm)
    results["lgbm_tabular"] = metrics(y, oof_tab)
    oof_full = run_cv(CAT + NUM_BASE + NUM_TEXT, lgbm)
    results["lgbm_tabular_text_meta"] = metrics(y, oof_full)

    # Logistic baseline on the full feature set (one-hot, fold-safe pipeline)
    def logit():
        pre = ColumnTransformer([
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore",
                                                min_frequency=20)), CAT),
            ("num", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), NUM_BASE + NUM_TEXT)])
        return make_pipeline(pre, LogisticRegression(max_iter=1000, C=0.1))

    oof_log = run_cv(CAT + NUM_BASE + NUM_TEXT, logit)
    results["logistic_full"] = metrics(y, oof_log)

    # Random-fold comparison, reported only to quantify leakage optimism
    from sklearn.model_selection import StratifiedKFold
    oof_rand = np.zeros(len(d))
    counts_all = d.RescuerID.value_counts()
    dd = d.copy()
    dd["rescuer_count_log"] = np.log1p(dd.RescuerID.map(counts_all).fillna(0))
    X = dd[CAT + NUM_BASE + NUM_TEXT].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    for tr_idx, va_idx in StratifiedKFold(5, shuffle=True,
                                          random_state=42).split(X, y):
        m = lgbm(); m.fit(X.iloc[tr_idx], y[tr_idx])
        oof_rand[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
    results["lgbm_random_fold_for_comparison_only"] = metrics(y, oof_rand)

    oof_blend = 0.5 * oof_full + 0.5 * oof_log
    results["blend_lgbm_logistic"] = metrics(y, oof_blend)
    best = oof_blend if results["blend_lgbm_logistic"]["auc"] >= max(
        results["lgbm_tabular_text_meta"]["auc"],
        results["logistic_full"]["auc"]) else oof_full
    subgroups = {}
    for name, mask in [("dog", d.Type == 1), ("cat", d.Type == 2),
                       ("photo_zero", d.PhotoAmt == 0),
                       ("photo_1plus", d.PhotoAmt >= 1),
                       ("age_0_3mo", d.Age <= 3), ("age_4_12mo", d.Age.between(4, 12)),
                       ("age_13mo_plus", d.Age >= 13),
                       ("rescuer_single", d.rescuer_size == 1),
                       ("rescuer_21plus", d.rescuer_size >= 21)]:
        m = mask.values
        if y[m].sum() >= 20 and y[m].sum() <= m.sum() - 20:
            subgroups[name] = {"n": int(m.sum()),
                               "base_rate": round(float(y[m].mean()), 4),
                               "auc": round(float(roc_auc_score(y[m], best[m])), 4)}
    top_states = train.State.value_counts().head(4).index
    for s in top_states:
        m = (d.State == s).values
        subgroups[f"state_{state_map.get(s, s)}"] = {
            "n": int(m.sum()), "base_rate": round(float(y[m].mean()), 4),
            "auc": round(float(roc_auc_score(y[m], best[m])), 4)}

    # Final model on all train for artifact size / serving check
    dd["rescuer_count_log"] = np.log1p(dd.RescuerID.map(counts_all).fillna(0))
    final = lgbm(); final.fit(X, y)
    model_path = OUT / "phase2_urgency_lightgbm.txt"
    final.booster_.save_model(str(model_path))
    imp = pd.DataFrame({"feature": X.columns,
                        "gain": final.booster_.feature_importance("gain")})
    imp = imp.sort_values("gain", ascending=False)
    imp.to_csv(OUT / "phase2_feature_importance.csv", index=False)

    scores = d[["PetID", "Type", "Age", "State", "RescuerID", "AdoptionSpeed",
                "long_stay"]].copy()
    scores["oof_urgency"] = best
    scores.sort_values("oof_urgency", ascending=False).head(1000).to_csv(
        OUT / "phase2_oof_urgency_top1000.csv", index=False)

    out = {
        "phase": 2,
        "target": "AdoptionSpeed == 4 (long-stay category)",
        "validation": "5-fold GroupKFold by RescuerID, rescuer count fold-internal",
        "eda": eda,
        "models_oof": results,
        "deciles_best_model": decile_table(y, best),
        "subgroups_best_model": subgroups,
        "top_features_gain": imp.head(15).assign(
            gain=lambda t: t.gain.round(1)).to_dict("records"),
        "model_file_kb": round(model_path.stat().st_size / 1024, 1),
        "phase1_austin_reference": {"auc": 0.7570, "note":
            "different population and target (>60d adopted, temporal split); "
            "not directly comparable, transfer unproven"},
    }
    (OUT / "phase2_metrics.json").write_text(json.dumps(out, indent=2,
                                                        ensure_ascii=False))
    print(json.dumps({"eda_key": {k: eda[k] for k in
                                  ["train_rows", "long_stay_rate",
                                   "rescuer_overlap_train_test",
                                   "sentiment_coverage", "metadata_coverage"]},
                      "models": results,
                      "decile_top": out["deciles_best_model"][0],
                      "decile_bottom": out["deciles_best_model"][-1],
                      "subgroups": subgroups,
                      "model_kb": out["model_file_kb"]}, indent=2))


if __name__ == "__main__":
    main()
