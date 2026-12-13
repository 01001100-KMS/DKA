from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

CSV = Path(__file__).parent / "ckd_bersih.csv"
NUM = ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc", "sg", "al", "su"]
CAT = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
ENC = {"normal": 0, "abnormal": 1, "notpresent": 0, "present": 1,
       "no": 0, "yes": 1, "good": 0, "poor": 1}


def muat_data():
    """Baca CSV mentah dan encode. Selalu mulai dari file, jadi aman dijalankan berulang."""
    df = pd.read_csv(CSV)
    X = df.drop(columns="class").copy()
    X[CAT] = X[CAT].apply(lambda c: c.map(ENC))
    y = (df["class"] == "ckd").astype(int)
    assert X[CAT].notna().any().all(), "Ada kolom kategorikal kosong semua - cek encoding!"
    return X, y


def buat_model():
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM),
        ("cat", SimpleImputer(strategy="most_frequent"), CAT),
    ])
    return Pipeline([("pre", pre),
                     ("rf", RandomForestClassifier(n_estimators=200, random_state=42))])


def metrik(y_true, y_pred, judul):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n = tp + tn + fp + fn
    acc, prec, rec = (tp + tn) / n, tp / (tp + fp), tp / (tp + fn)
    spec = tn / (tn + fp)
    f1 = 2 * prec * rec / (prec + rec)
    print(f"\n--- {judul} ---")
    print(f"TP={tp} TN={tn} FP={fp} FN={fn}  (N={n})")
    print(f"Accuracy={acc:.4f}  Error={1 - acc:.4f}  Precision={prec:.4f}  "
          f"Recall={rec:.4f}  Specificity={spec:.4f}  F1={f1:.4f}")


if __name__ == "__main__":
    X, y = muat_data()
    print("Fitur:", X.shape[1], "| Baris:", len(X))

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Train:", Xtr.shape, "| Test:", Xte.shape)

    model = buat_model()
    model.fit(Xtr, ytr)

    n_fitur = model.named_steps["pre"].transform(Xte).shape[1]
    print("Kolom setelah preprocessing:", n_fitur)
    assert n_fitur == 24, "Ada kolom yang terbuang saat imputasi!"

    metrik(yte, model.predict(Xte), "Data uji (80:20)")

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    metrik(y, cross_val_predict(model, X, y, cv=cv), "Validasi silang 5-fold")

    imp = pd.Series(model.named_steps["rf"].feature_importances_, index=NUM + CAT)
    print("\n--- 10 fitur terpenting ---")
    print(imp.sort_values(ascending=False).head(10).round(3))