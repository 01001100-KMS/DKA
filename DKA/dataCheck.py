from pathlib import Path
import pandas as pd

CSV = Path(__file__).parent / "ckd_bersih.csv"

NUM = ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc", "sg", "al", "su"]
CAT = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
VALID = {
    "rbc": {"normal", "abnormal"}, "pc": {"normal", "abnormal"},
    "pcc": {"present", "notpresent"}, "ba": {"present", "notpresent"},
    "htn": {"yes", "no"}, "dm": {"yes", "no"}, "cad": {"yes", "no"},
    "appet": {"good", "poor"}, "pe": {"yes", "no"}, "ane": {"yes", "no"},
}

df = pd.read_csv(CSV)

print("1. Ukuran data")
print("Baris x kolom:", df.shape)

print("\n2. Kolom sesuai daftar NUM + CAT + class")
print("Sesuai:", set(NUM + CAT + ["class"]) == set(df.columns))

print("\n3. Distribusi kelas")
print(df["class"].value_counts())
print((df["class"].value_counts(normalize=True) * 100).round(1))

print("\n4. Nilai hilang (NaN)")
na = df.isna().sum().sort_values(ascending=False)
print(na[na > 0])
print("Total sel kosong :", int(df.isna().sum().sum()),
      f"({df.isna().sum().sum() / df.size * 100:.2f}% dari {df.size} sel)")   # harapan: 1012
print("Baris yang punya NaN:", int(df.isna().any(axis=1).sum()), "dari", len(df))

print("\n5. Duplikat")
print("Baris ganda:", int(df.duplicated().sum()))

print("\n6. Tipe kolom numerik (numb only)")
bukan_angka = [c for c in NUM if not pd.api.types.is_numeric_dtype(df[c])]
print("Kolom numerik yang BUKAN angka:", bukan_angka or "tidak ada")

print("\n7. Spasi/tab nyasar di kolom teks")
for c in CAT + ["class"]:
    s = df[c].dropna().astype(str)
    n = int((s != s.str.strip()).sum())
    if n:
        print(f"  {c}: {n} nilai bermasalah")
print("(tidak ada output di atas = bersih)")

print("\n8. Nilai kategori di luar kamus encoding")
masalah = False
for c, ok in VALID.items():
    asing = set(df[c].dropna().unique()) - ok
    if asing:
        masalah = True
        print(f"  {c}: {asing}")
print("Semua nilai valid." if not masalah else "Perbaiki nilai di atas dulu.")

print("\n9. Ringkasan statistik numerik")
print(df[NUM].describe().T[["min", "mean", "max"]].round(2))