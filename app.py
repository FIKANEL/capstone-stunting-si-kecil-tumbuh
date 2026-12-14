"""Streamlit app: early stunting risk screening (Capstone CAMP Batch 5 DSGA)."""
import ast
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"

st.set_page_config(page_title="Cek Risiko Stunting", page_icon="🌱", layout="wide")

# ---------------------------------------------------------------- labels (UI in Indonesian)
LEVEL_ID = {"Low": "Rendah", "Medium": "Sedang", "High": "Tinggi"}
LEVEL_COLOR = {"Low": "#2e7d4f", "Medium": "#b7791f", "High": "#c0392b"}
YES_NO = {"1": "Ya", "0": "Tidak"}
CHOICES = {
    "gender": {"M": "Laki-laki", "F": "Perempuan"},
    "mother_education": {"none": "Tidak sekolah", "primary": "SD", "secondary": "SMP/SMA",
                         "higher": "Perguruan tinggi"},
    "father_education": {"none": "Tidak sekolah", "primary": "SD", "secondary": "SMP/SMA",
                         "higher": "Perguruan tinggi"},
    "mother_working": YES_NO, "father_working": YES_NO,
    "family_income": {"very_low": "Sangat rendah", "low": "Rendah", "medium": "Menengah",
                      "high": "Tinggi"},
    "sanitation": {"poor": "Buruk", "fair": "Cukup", "good": "Baik"},
    "clean_water": YES_NO, "electricity": YES_NO,
    "house_density": {"low": "Longgar", "medium": "Sedang", "high": "Padat"},
    "exclusive_breastfeeding": YES_NO,
    "protein_intake": {"low": "Kurang", "medium": "Cukup", "high": "Baik"},
    "vitamin_intake": {"low": "Kurang", "medium": "Cukup", "high": "Baik"},
    "immunization": {"none": "Belum pernah", "partial": "Sebagian", "complete": "Lengkap"},
    "diarrhea_history": YES_NO,
    "healthcare_access": {"poor": "Sulit", "fair": "Cukup", "good": "Mudah"},
}
QUESTION = {
    "age_month": "Umur anak (bulan)", "gender": "Jenis kelamin",
    "birth_weight": "Berat lahir (kg)", "birth_length": "Panjang lahir (cm)",
    "mother_age": "Usia ibu (tahun)", "mother_education": "Pendidikan terakhir ibu",
    "mother_working": "Ibu bekerja?", "father_education": "Pendidikan terakhir ayah",
    "father_working": "Ayah bekerja?", "family_income": "Pendapatan keluarga per bulan",
    "sanitation": "Kualitas sanitasi (jamban, saluran limbah)", "clean_water": "Ada akses air bersih?",
    "electricity": "Ada listrik di rumah?", "house_density": "Kepadatan penghuni rumah",
    "exclusive_breastfeeding": "ASI eksklusif 6 bulan?", "protein_intake": "Kecukupan asupan protein",
    "vitamin_intake": "Kecukupan vitamin & mineral", "immunization": "Status imunisasi",
    "diarrhea_history": "Pernah diare dalam 3 bulan terakhir?",
    "healthcare_access": "Akses ke posyandu/puskesmas",
}
GROUPS = [
    ("👶 Anak", ["age_month", "gender", "birth_weight", "birth_length"]),
    ("👨‍👩‍👧 Orang tua", ["mother_age", "mother_education", "mother_working",
                       "father_education", "father_working"]),
    ("🏠 Rumah tangga", ["family_income", "sanitation", "clean_water", "electricity", "house_density"]),
    ("🥗 Gizi & kesehatan", ["exclusive_breastfeeding", "protein_intake", "vitamin_intake",
                            "immunization", "diarrhea_history", "healthcare_access"]),
]
LEVEL_ICON = {"Low": "✅", "Medium": "⚠️", "High": "🚨"}
LEVEL_NOTE = {
    "Low": "Lanjutkan pemantauan rutin bulanan di posyandu.",
    "Medium": "Perlu perhatian: pantau lebih sering dan tindak lanjuti faktor risiko di bawah.",
    "High": "Prioritaskan: rujuk ke tenaga kesehatan dan lakukan kunjungan rumah.",
}

CSS = """
<style>
:root { --green:#2e7d4f; --green-d:#1f5c39; --soft:#f1f5f0; --line:#dfe8e0; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 2.2rem; max-width: 1250px; }
header[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
h1, h2, h3 { letter-spacing: -0.01em; }
.hero { background: linear-gradient(120deg, #1f5c39 0%, #2e7d4f 55%, #4f9d6c 100%);
        color: #fff; border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
        box-shadow: 0 8px 24px rgba(31,92,57,.18); }
.hero .eyebrow { font-size: 13px; text-transform: uppercase; letter-spacing: .08em; opacity: .85; }
.hero h1 { color: #fff; font-size: 30px; margin: 4px 0 6px; padding: 0; line-height: 1.2; }
.hero p { margin: 0; opacity: .92; font-size: 15.5px; max-width: 760px; }
[data-testid="stForm"] { background: #fff; border: 1px solid var(--line); border-radius: 16px;
        padding: 6px 20px 18px; box-shadow: 0 2px 10px rgba(0,0,0,.04); }
[data-baseweb="tab-list"] { gap: 4px; }
[data-baseweb="tab"] { font-weight: 600; padding: 10px 14px; border-radius: 10px 10px 0 0; }
[data-baseweb="tab"][aria-selected="true"] { background: var(--soft); color: var(--green-d); }
[data-testid="stMetric"] { background: #fff; border: 1px solid var(--line); border-radius: 14px;
        padding: 14px 18px; box-shadow: 0 2px 8px rgba(0,0,0,.03); }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.stButton button, .stDownloadButton button { border-radius: 10px; font-weight: 600; }
.card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:18px 20px;
        box-shadow: 0 2px 10px rgba(0,0,0,.04); margin-bottom: 14px; }
.card h4 { margin: 0 0 10px; font-size: 16px; }
.empty { text-align:center; color:#5b6b5e; padding: 40px 20px; border: 2px dashed var(--line);
         border-radius: 16px; background: #fafcfa; }
.empty .big { font-size: 40px; }
.result { border-radius: 16px; padding: 20px 22px; margin-bottom: 14px; color: #fff; }
.result .lbl { font-size: 13px; opacity: .9; text-transform: uppercase; letter-spacing: .06em; }
.result .lvl { font-size: 38px; font-weight: 800; line-height: 1.15; }
.result .conf { font-size: 14px; opacity: .95; }
.result .note { margin-top: 10px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,.35);
                font-size: 14.5px; }
.bar { margin: 8px 0 12px; }
.bar .top { display:flex; justify-content:space-between; font-size: 14px; margin-bottom: 4px; }
.bar .track { height: 10px; background: #edf1ee; border-radius: 99px; overflow: hidden; }
.bar .fill { height: 100%; border-radius: 99px; }
.factor { display:flex; gap:10px; padding: 10px 0; border-bottom: 1px solid #eef2ef; }
.factor:last-child { border-bottom: 0; }
.factor .dot { flex: 0 0 26px; height: 26px; border-radius: 50%; background: #fdecea; color:#c0392b;
               display:flex; align-items:center; justify-content:center; font-size: 13px; font-weight: 700; }
.factor b { display:block; font-size: 14.5px; }
.factor span { font-size: 13.5px; color: #4a564c; }
.sidebrand { font-size: 20px; font-weight: 800; color: var(--green-d); margin-bottom: 2px; }
</style>
"""
NUM_STEP = {"age_month": 1, "birth_weight": 0.1, "birth_length": 0.5, "mother_age": 1}

PRESETS = {
    "Contoh risiko rendah": {
        "age_month": 24, "gender": "F", "birth_weight": 3.3, "birth_length": 50.0, "mother_age": 29,
        "mother_education": "higher", "mother_working": "1", "father_education": "higher",
        "father_working": "1", "family_income": "high", "sanitation": "good", "clean_water": "1",
        "electricity": "1", "house_density": "low", "exclusive_breastfeeding": "1",
        "protein_intake": "high", "vitamin_intake": "high", "immunization": "complete",
        "diarrhea_history": "0", "healthcare_access": "good"},
    "Contoh risiko tinggi": {
        "age_month": 18, "gender": "M", "birth_weight": 2.3, "birth_length": 45.0, "mother_age": 19,
        "mother_education": "primary", "mother_working": "0", "father_education": "primary",
        "father_working": "1", "family_income": "very_low", "sanitation": "poor", "clean_water": "0",
        "electricity": "1", "house_density": "high", "exclusive_breastfeeding": "0",
        "protein_intake": "low", "vitamin_intake": "low", "immunization": "partial",
        "diarrhea_history": "1", "healthcare_access": "poor"},
}


# ---------------------------------------------------------------- model loading
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    try:
        model = joblib.load(MODEL_DIR / "stunting_model.joblib")
        source = "file"
    except Exception:  # library version mismatch on the server: retrain from the bundled data
        model = retrain(meta)
        source = "retrain"
    return model, meta, source


def to_model_frame(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Cast raw rows to the exact types used in training (binary flags as '0'/'1' strings)."""
    X = df[meta["num_features"] + meta["cat_features"]].copy()
    for c in meta["num_features"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in meta["cat_features"]:
        X[c] = X[c].map(lambda v: v if pd.isna(v) else
                        str(int(float(v))) if str(v).replace(".", "", 1).isdigit() else str(v))
    return X


def retrain(meta: dict):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBClassifier

    df = pd.concat([pd.read_csv(DATA_DIR / "train.csv"), pd.read_csv(DATA_DIR / "validation.csv")],
                   ignore_index=True)
    X = to_model_frame(df, meta)
    labels = meta["labels"]
    y = df["risk_level"].map({k: i for i, k in enumerate(labels)})
    freq = df["risk_level"].value_counts(normalize=True)
    weights = df["risk_level"].map(lambda k: 1.0 / (len(freq) * freq[k])).values
    params = ast.literal_eval(pd.read_csv(MODEL_DIR / "model_comparison.csv")
                              .query("model == 'XGBoost'")["parameter_terbaik"].iloc[0])
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), meta["num_features"]),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), meta["cat_features"]),
    ])
    model = Pipeline([("prep", pre), ("clf", XGBClassifier(objective="multi:softprob",
                      eval_metric="mlogloss", random_state=42, tree_method="hist", **params))])
    model.fit(X, y, clf__sample_weight=weights)
    return model


def predict(model, meta, df: pd.DataFrame) -> pd.DataFrame:
    proba = model.predict_proba(to_model_frame(df, meta))
    out = pd.DataFrame(proba, columns=meta["labels"], index=df.index)
    out["prediksi"] = out[meta["labels"]].idxmax(axis=1)
    return out


def risk_factors(row: dict) -> list[tuple[str, str]]:
    """Plain-language risk factors and suggested actions, based on the EDA findings."""
    f = []
    if row["clean_water"] == "0":
        f.append(("Tidak ada akses air bersih", "Pastikan air minum dimasak; usulkan bantuan sarana air bersih ke desa."))
    if row["sanitation"] == "poor":
        f.append(("Sanitasi buruk", "Dorong jamban sehat dan cuci tangan pakai sabun (program STBM)."))
    if row["diarrhea_history"] == "1":
        f.append(("Ada riwayat diare 3 bulan terakhir", "Pantau berat dan tinggi badan rutin; periksakan ke puskesmas bila berulang."))
    if row["protein_intake"] == "low":
        f.append(("Asupan protein kurang", "Edukasi menu protein hewani harian (telur, ikan, ayam) sesuai kemampuan keluarga."))
    if row["family_income"] in ("very_low", "low"):
        f.append(("Pendapatan keluarga rendah", "Prioritaskan untuk bantuan sosial atau pemberian makanan tambahan (PMT)."))
    if row["immunization"] in ("none", "partial"):
        f.append(("Imunisasi belum lengkap", "Jadwalkan imunisasi kejar di posyandu atau puskesmas."))
    if row["healthcare_access"] == "poor":
        f.append(("Akses layanan kesehatan sulit", "Jadwalkan kunjungan rumah oleh kader."))
    if float(row["birth_weight"]) < 2.5:
        f.append(("Berat lahir rendah (< 2,5 kg)", "Pantau pertumbuhan lebih sering dari jadwal biasa."))
    if row["mother_education"] in ("none", "primary"):
        f.append(("Pendidikan ibu rendah", "Berikan edukasi gizi dengan bahasa sederhana dan contoh langsung."))
    return f


model, meta, model_source = load_model()
st.markdown(CSS, unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str):
    st.markdown(f"<div class='hero'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1>"
                f"<p>{text}</p></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div class='sidebrand'>🌱 Si Kecil Tumbuh</div>", unsafe_allow_html=True)
    st.caption("Alat bantu skrining dini risiko stunting untuk kader posyandu dan pemerintah desa.")
    page = st.radio("Menu", ["Cek satu balita", "Cek banyak balita (CSV)", "Performa model",
                             "Data & alur sistem"], label_visibility="collapsed")
    st.divider()
    st.caption(f"Model: **{meta['model_name']}** · data sintetis Kaggle (MIT)")
    if model_source == "retrain":
        st.caption("Model dilatih ulang saat aplikasi dimulai (versi library server berbeda).")
    st.caption("⚠️ Hasil ini bukan diagnosis medis. Pengukuran tinggi badan oleh tenaga kesehatan tetap diperlukan.")


def pct(p: float) -> str:
    # Avoid showing 100% / 0%: the model is never certain
    return ">99%" if p >= 0.995 else "<1%" if p < 0.005 else f"{p:.0%}"


def show_result(row: dict, res: pd.Series):
    level = res["prediksi"]
    color = LEVEL_COLOR[level]
    st.markdown(
        f"<div class='result' style='background:linear-gradient(135deg,{color},{color}cc)'>"
        f"<div class='lbl'>Perkiraan tingkat risiko stunting</div>"
        f"<div class='lvl'>{LEVEL_ICON[level]} {LEVEL_ID[level]}</div>"
        f"<div class='conf'>Keyakinan model: {pct(res[level])}</div>"
        f"<div class='note'>{LEVEL_NOTE[level]}</div></div>", unsafe_allow_html=True)

    bars = "".join(
        f"<div class='bar'><div class='top'><span>{LEVEL_ID[lv]}</span><b>{pct(res[lv])}</b></div>"
        f"<div class='track'><div class='fill' style='width:{max(res[lv], 0.01) * 100:.1f}%;"
        f"background:{LEVEL_COLOR[lv]}'></div></div></div>" for lv in meta["labels"])
    st.markdown(f"<div class='card'><h4>Peluang tiap kategori</h4>{bars}</div>", unsafe_allow_html=True)

    factors = risk_factors(row)
    if factors:
        items = "".join(f"<div class='factor'><div class='dot'>{i}</div><div><b>{name}</b>"
                        f"<span>{action}</span></div></div>" for i, (name, action) in enumerate(factors, 1))
        st.markdown(f"<div class='card'><h4>Faktor risiko & saran tindak lanjut</h4>{items}</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<div class='card'><h4>Faktor risiko & saran tindak lanjut</h4>"
                    "✅ Tidak ada faktor risiko utama yang terdeteksi dari isian ini.</div>",
                    unsafe_allow_html=True)


# ---------------------------------------------------------------- page: single child
if page == "Cek satu balita":
    hero("Skrining dini · 1 balita", "Cek risiko stunting balita",
         "Isi data anak dan keluarganya di 4 tab, lalu tekan <b>Cek risiko</b>. "
         "Hasil, peluang, dan saran tindak lanjut langsung muncul di sebelah kanan.")

    defaults = {c: (meta["num_ranges"][c][2] if c in meta["num_features"] else meta["cat_options"][c][0])
                for c in meta["num_features"] + meta["cat_features"]}
    defaults.update(PRESETS["Contoh risiko rendah"])
    for k, v in defaults.items():
        st.session_state.setdefault(f"in_{k}", v)

    def apply_preset(name):
        for k, v in PRESETS[name].items():
            st.session_state[f"in_{k}"] = v
        st.session_state.pop("last_result", None)

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        b1, b2 = st.columns(2)
        b1.button("🟢 Isi contoh risiko rendah", on_click=apply_preset, args=("Contoh risiko rendah",),
                  use_container_width=True)
        b2.button("🔴 Isi contoh risiko tinggi", on_click=apply_preset, args=("Contoh risiko tinggi",),
                  use_container_width=True)

        with st.form("single"):
            tabs = st.tabs([title for title, _ in GROUPS])
            for tab, (_, fields) in zip(tabs, GROUPS):
                with tab:
                    cols = st.columns(2)
                    for j, c in enumerate(fields):
                        with cols[j % 2]:
                            if c in meta["num_features"]:
                                lo, hi, _ = meta["num_ranges"][c]
                                is_int = NUM_STEP[c] == 1
                                st.number_input(QUESTION[c], min_value=int(lo) if is_int else float(lo),
                                                max_value=int(hi) if is_int else float(hi),
                                                step=NUM_STEP[c], key=f"in_{c}")
                            else:
                                opts = list(CHOICES[c].keys())
                                st.selectbox(QUESTION[c], opts, format_func=CHOICES[c].get, key=f"in_{c}")
            st.caption("Semua tab sudah terisi nilai awal. Periksa tiap tab sebelum menekan Cek risiko.")
            submitted = st.form_submit_button("🔍 Cek risiko", type="primary", use_container_width=True)

    if submitted:
        row = {c: st.session_state[f"in_{c}"] for c in meta["num_features"] + meta["cat_features"]}
        res = predict(model, meta, pd.DataFrame([row])).iloc[0]
        st.session_state["last_result"] = (row, res)

    with right:
        if "last_result" in st.session_state:
            show_result(*st.session_state["last_result"])
        else:
            st.markdown("<div class='empty'><div class='big'>🩺</div><b>Hasil akan muncul di sini</b><br>"
                        "Isi form di sebelah kiri atau pakai tombol contoh, lalu tekan <b>Cek risiko</b>."
                        "</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- page: batch CSV
elif page == "Cek banyak balita (CSV)":
    hero("Skrining massal · rekap posyandu", "Cek banyak balita sekaligus",
         "Unggah file CSV dengan kolom yang sama seperti template. Aplikasi mengurutkan balita "
         "dari yang paling perlu diprioritaskan.")
    template = pd.read_csv(BASE / "contoh_input_balita.csv")
    st.download_button("Unduh template CSV", template.to_csv(index=False).encode(),
                       "template_input_balita.csv", "text/csv")
    with st.expander("Kode isian kolom"):
        st.dataframe(pd.DataFrame([{"kolom": c, "pertanyaan": QUESTION[c],
                                    "isi yang valid": ", ".join(f"{k} = {v}" for k, v in CHOICES[c].items())
                                    if c in CHOICES else "angka"}
                                   for c in meta["num_features"] + meta["cat_features"]]),
                     hide_index=True, use_container_width=True)

    up = st.file_uploader("Unggah CSV", type=["csv"])
    df = pd.read_csv(up) if up else None
    if df is None and st.toggle("Coba dengan contoh data (10 balita)"):
        df = template.copy()
    if df is not None:
        missing = [c for c in meta["num_features"] + meta["cat_features"] if c not in df.columns]
        if missing:
            st.error("Kolom berikut tidak ditemukan di file: " + ", ".join(missing))
        else:
            res = predict(model, meta, df)
            out = df.copy()
            out.insert(0, "risiko", res["prediksi"].map(LEVEL_ID))
            out.insert(1, "peluang_tinggi", (res["High"] * 100).round(1))
            rank = res["prediksi"].map({"High": 0, "Medium": 1, "Low": 2})
            out = out.assign(_r=rank, _m=res["Medium"]).sort_values(
                ["_r", "peluang_tinggi", "_m"], ascending=[True, False, False]).drop(columns=["_r", "_m"])
            counts = res["prediksi"].value_counts()
            m1, m2, m3 = st.columns(3)
            m1.metric("Risiko tinggi", int(counts.get("High", 0)))
            m2.metric("Risiko sedang", int(counts.get("Medium", 0)))
            m3.metric("Risiko rendah", int(counts.get("Low", 0)))
            st.dataframe(out, hide_index=True, use_container_width=True)
            st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode(),
                               "hasil_cek_risiko.csv", "text/csv", type="primary")

# ---------------------------------------------------------------- page: model performance
elif page == "Performa model":
    tm = meta["test_metrics"]
    hero("Evaluasi", "Performa model",
         f"Model yang dipakai: <b>{meta['model_name']}</b>, dipilih dari 3 model berdasarkan macro-F1 di data "
         "validation, lalu diuji sekali di data test (1.500 balita yang belum pernah dilihat model).")
    m1, m2, m3 = st.columns(3)
    m1.metric("Akurasi (test)", f"{tm['accuracy']:.1%}")
    m2.metric("Macro-F1 (test)", f"{tm['macro_f1']:.3f}")
    m3.metric("Recall risiko tinggi (test)", f"{tm['recall_high']:.1%}")

    st.subheader("Perbandingan 3 model (data validation)")
    comp = pd.read_csv(MODEL_DIR / "model_comparison.csv").rename(columns={
        "model": "Model", "parameter_terbaik": "Parameter terbaik", "cv_macro_f1_train": "Macro-F1 CV (train)",
        "val_accuracy": "Akurasi", "val_macro_f1": "Macro-F1", "val_recall_high": "Recall High",
        "val_precision_high": "Presisi High"})
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.image(str(FIG_DIR / "06_perbandingan_model.png"))
    st.caption("Logistic Regression paling sering menemukan balita berisiko tinggi, tetapi juga paling banyak "
               "salah menandai. XGBoost memberi keseimbangan terbaik, sehingga dipilih.")
    c1, c2 = st.columns(2)
    c1.image(str(FIG_DIR / "07_confusion_matrix.png"), caption="Kesalahan hanya terjadi antar kategori yang bersebelahan.")
    c2.image(str(FIG_DIR / "08_feature_importance.png"), caption="Faktor yang paling diandalkan model.")

# ---------------------------------------------------------------- page: data & system flow
else:
    hero("Tentang aplikasi", "Data & alur sistem",
         "Dari input kader sampai rekomendasi tindak lanjut, plus sumber data dan keterbatasannya.")
    st.subheader("Alur sistem")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef5ef", color="#2e7d4f", fontname="Helvetica"];
  a [label="Input\\nform 1 balita\\natau CSV"];
  b [label="Validasi & penyesuaian\\ntipe data"];
  c [label="Preprocessing\\n(imputasi, scaling,\\none-hot)"];
  d [label="Model XGBoost\\n(.joblib)"];
  e [label="Output\\ntingkat risiko, peluang,\\nfaktor & saran"];
  a -> b -> c -> d -> e;
}
""")
    st.caption("Preprocessing dan model disimpan dalam satu pipeline, sehingga input mentah dari form "
               "langsung diproses dengan aturan yang sama seperti saat pelatihan.")
    st.subheader("Tentang data")
    st.markdown(
        "- **Sumber:** Early Stunting Risk Prediction Dataset (Kaggle, Hamzah Abdillah Gabriela, lisensi MIT).\n"
        "- **Ukuran:** 10.000 balita (7.000 train, 1.500 validation, 1.500 test), 20 fitur.\n"
        "- **Sifat data:** sintetis, dibuat meniru konteks kesehatan masyarakat Indonesia, **bukan data lapangan**.\n"
        "- **Target:** tingkat risiko Rendah (skor ≤ 35), Sedang (35–65), Tinggi (> 65).")
    st.subheader("Temuan utama dari data")
    st.image(str(FIG_DIR / "02_ekonomi_lingkungan.png"),
             caption="Pendapatan rendah, tanpa air bersih, dan sanitasi buruk menaikkan porsi balita berisiko tinggi.")
    st.image(str(FIG_DIR / "03_gizi_kesehatan.png"),
             caption="Asupan protein kurang, imunisasi tidak lengkap, dan riwayat diare juga menaikkan risiko.")
    st.subheader("Keterbatasan")
    st.markdown(
        "- Data sintetis, sehingga pola bisa berbeda dengan kondisi lapangan.\n"
        "- Beberapa faktor yang penting di literatur (misalnya ASI eksklusif) tidak berpengaruh di data ini.\n"
        "- Aplikasi tidak memakai tinggi badan saat ini, jadi tidak menggantikan pengukuran di posyandu.")
