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

st.set_page_config(page_title="Si Kecil Tumbuh", page_icon=None, layout="wide")

# ---------------------------------------------------------------- labels (UI in Indonesian)
LEVEL_ID = {"Low": "Rendah", "Medium": "Sedang", "High": "Tinggi"}
LEVEL_COLOR = {"Low": "#3D7A5F", "Medium": "#C4883A", "High": "#B8453A"}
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
    ("Anak", ["age_month", "gender", "birth_weight", "birth_length"]),
    ("Orang tua", ["mother_age", "mother_education", "mother_working",
                       "father_education", "father_working"]),
    ("Rumah tangga", ["family_income", "sanitation", "clean_water", "electricity", "house_density"]),
    ("Gizi & kesehatan", ["exclusive_breastfeeding", "protein_intake", "vitamin_intake",
                            "immunization", "diarrhea_history", "healthcare_access"]),
]
LEVEL_NOTE = {
    "Low": "Lanjutkan pemantauan rutin bulanan di posyandu.",
    "Medium": "Perlu perhatian: pantau lebih sering dan tindak lanjuti faktor risiko di bawah.",
    "High": "Prioritaskan: rujuk ke tenaga kesehatan dan lakukan kunjungan rumah.",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root {
  --bg:#FAFAF8; --surface:#FFFFFF; --border:#E8E5E0; --text:#1A1A1A; --text2:#6B6560; --muted:#9C9690;
  --accent:#2D5A3D; --accent-h:#234A31; --accent-l:#E8F0EB; --track:#F0EDEA;
  --side:#F2F0ED; --side-text:#4A4540;
}
.stApp { background: var(--bg); }
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp button, .stApp [data-baseweb] {
  font-family: 'Inter', sans-serif; }
.stApp { color: var(--text); font-size: 0.9375rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: 'DM Sans', sans-serif; color: var(--text); letter-spacing: -0.01em; }
.stApp h2 { font-size: 1.25rem; font-weight: 600; }
.stApp h3 { font-size: 1rem; font-weight: 600; }
[data-testid="stMainBlockContainer"], .block-container { padding: 2rem 2rem 3rem; max-width: 1180px; }
header[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stBaseButton-tertiary"] p { white-space: nowrap; }

/* page header */
.ph { margin: 0 0 1.5rem; padding-bottom: 1rem; border-bottom: 1px solid var(--border); }
.ph .eyebrow { font-size: 0.75rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); font-weight: 500; }
.ph h1 { font-size: 1.75rem; font-weight: 700; margin: .25rem 0 .35rem; padding: 0; line-height: 1.25; }
.ph p { margin: 0; color: var(--text2); font-size: 0.9375rem; max-width: 720px; }

/* sidebar */
[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] * { color: var(--side-text); }
.sidebrand { font-family: 'DM Sans', sans-serif; font-size: 1.25rem; font-weight: 600; color: var(--text) !important; }
.sidedesc { font-size: 0.8125rem; color: var(--text2) !important; margin: .25rem 0 1rem; line-height: 1.45; }
.sidefoot { font-size: 0.75rem; color: var(--muted) !important; line-height: 1.5; margin-bottom: .5rem; }
[data-testid="stSidebar"] hr { border-color: var(--border); }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 0.9375rem; }

/* form & cards */
[data-testid="stForm"] { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 0.5rem 1.5rem 1.5rem; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 1.5rem;
  box-shadow: 0 1px 2px rgba(0,0,0,.04); margin-bottom: 1.5rem; }
.card .ttl { font-family: 'DM Sans', sans-serif; font-size: 1rem; font-weight: 600; margin: 0 0 1rem; color: var(--text); }
.empty { border: 1px dashed var(--border); border-radius: 8px; padding: 2.5rem 1.5rem; text-align: center;
  color: var(--text2); background: var(--surface); font-size: 0.875rem; line-height: 1.6; }
.empty b { color: var(--text); font-weight: 600; }

/* tabs: underline */
.stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { background: transparent; color: var(--text2); font-size: 0.9375rem;
  padding: 0.6rem 1rem; border-radius: 0; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { color: var(--text); font-weight: 500; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* inputs */
.stApp label p { font-size: 0.8125rem; font-weight: 500; color: var(--text2); letter-spacing: 0.01em; }
[data-testid="stNumberInput"] button { display: none; }
[data-baseweb="input"], [data-baseweb="select"] > div {
  background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 6px !important;
  transition: border-color 150ms ease; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent); }
[data-baseweb="input"] input { background: var(--surface); padding: 0.625rem 0.75rem; }
[data-testid="stNumberInputContainer"], [data-baseweb="input"] > div, [data-baseweb="base-input"],
[data-baseweb="select"] > div > div { background: var(--surface) !important; }
[data-baseweb="select"] div, [data-testid="stSelectbox"] div { background-color: var(--surface) !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div { border: 1px solid var(--border) !important; border-radius: 6px !important; }
[data-testid="stNumberInputContainer"] { border: 1px solid var(--border); border-radius: 6px; transition: border-color 150ms ease; }
[data-testid="stNumberInputContainer"]:focus-within { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
[data-testid="stNumberInput"] [data-baseweb="input"] > div { background: var(--surface); }

/* primary actions */
[data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stBaseButton-primary"] {
  background: var(--accent); border: none; color: #fff; border-radius: 6px; font-weight: 500;
  letter-spacing: 0.02em; padding: 0.625rem 1.5rem; transition: background-color 150ms ease; }
[data-testid="stBaseButton-primaryFormSubmit"]:hover, [data-testid="stBaseButton-primary"]:hover {
  background: var(--accent-h); color: #fff; }
[data-testid="stForm"] [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]) {
  width: 100% !important; display: flex; justify-content: center; }
[data-testid="stFormSubmitButton"] button { width: 280px; max-width: 100%; }
[data-testid="stBaseButton-secondary"] { border: 1px solid var(--border); border-radius: 6px; background: var(--surface);
  color: var(--text); font-weight: 500; }
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--accent); color: var(--accent); }
/* quick-fill text buttons */
[data-testid="stBaseButton-tertiary"] { color: var(--text2); font-size: 0.8125rem; padding: 0; min-height: 0; }
[data-testid="stBaseButton-tertiary"]:hover { color: var(--accent); text-decoration: underline; }
[data-testid="stBaseButton-tertiary"] p { font-size: 0.8125rem; }
.qf-label { font-size: 0.8125rem; color: var(--muted); text-align: right; }
@media (max-width: 640px) { .qf-label { text-align: left; } }

/* metrics */
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 1rem 1.25rem; }
[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; font-size: 1.6rem; }
[data-testid="stMetricLabel"] p { color: var(--text2); }
[data-testid="stExpander"] details { border: 1px solid var(--border); border-radius: 8px; background: var(--surface); }
[data-testid="stFileUploaderDropzone"] { background: var(--surface); border: 1px dashed var(--border); border-radius: 8px; }

/* result */
.result { background: var(--surface); border: 1px solid var(--border); border-left-width: 4px;
  border-radius: 8px; padding: 1.25rem 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
.result .lbl { font-family: 'DM Sans', sans-serif; font-size: 0.8125rem; text-transform: uppercase;
  letter-spacing: 0.05em; color: var(--text2); font-weight: 400; }
.result .lvl { font-family: 'DM Sans', sans-serif; font-size: 1.75rem; font-weight: 700; line-height: 1.2; margin: .2rem 0; }
.result .conf { font-size: 0.8125rem; color: var(--muted); }
.result .note { margin-top: .9rem; padding-top: .9rem; border-top: 1px solid var(--border); font-size: 0.9375rem;
  color: var(--text); line-height: 1.5; }
.bar { margin-bottom: 0.75rem; }
.bar:last-child { margin-bottom: 0; }
.bar .top { display: flex; justify-content: space-between; margin-bottom: 0.35rem; }
.bar .top span { font-size: 0.8125rem; color: var(--text); }
.bar .top code { font-family: 'JetBrains Mono', monospace; font-size: 0.8125rem; color: var(--text2);
  background: none; padding: 0; }
.bar .track { height: 6px; background: var(--track); border-radius: 3px; overflow: hidden; }
.bar .fill { height: 100%; border-radius: 3px; }
ol.factors { list-style: none; margin: 0; padding: 0; counter-reset: f; }
ol.factors li { counter-increment: f; display: grid; grid-template-columns: 1.75rem 1fr; padding: 0.75rem 0;
  border-bottom: 1px solid var(--border); margin: 0; }
ol.factors li:first-child { padding-top: 0; }
ol.factors li:last-child { border-bottom: 0; padding-bottom: 0; }
ol.factors li::before { content: counter(f, decimal-leading-zero); font-family: 'JetBrains Mono', monospace;
  font-size: 0.8125rem; color: var(--muted); padding-top: 0.1rem; }
ol.factors b { display: block; font-weight: 600; font-size: 0.9375rem; color: var(--text); }
ol.factors span { display: block; font-size: 0.8125rem; color: var(--text2); line-height: 1.5; margin-top: .15rem; }
.plain { font-size: 0.875rem; color: var(--text2); margin: 0; }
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
    """Flat page header: eyebrow, title, one-line description."""
    st.markdown(f"<div class='ph'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1>"
                f"<p>{text}</p></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div class='sidebrand'>Si Kecil Tumbuh</div>"
                "<div class='sidedesc'>Skrining dini risiko stunting untuk kader posyandu "
                "dan pemerintah desa.</div>", unsafe_allow_html=True)
    page = st.radio("Menu", ["Cek satu balita", "Cek banyak balita (CSV)", "Performa model",
                             "Data & alur sistem"], label_visibility="collapsed")
    st.divider()
    st.markdown(f"<div class='sidefoot'>Model: {meta['model_name']} — data sintetis Kaggle (MIT)</div>",
                unsafe_allow_html=True)
    if model_source == "retrain":
        st.markdown("<div class='sidefoot'>Model dilatih ulang saat aplikasi dimulai "
                    "(versi library server berbeda).</div>", unsafe_allow_html=True)
    st.markdown("<div class='sidefoot'>Hasil ini bukan diagnosis medis. Pengukuran oleh tenaga "
                "kesehatan tetap diperlukan.</div>", unsafe_allow_html=True)


def pct(p: float) -> str:
    # Avoid showing 100% / 0%: the model is never certain
    return ">99%" if p >= 0.995 else "<1%" if p < 0.005 else f"{p:.0%}"


def show_result(row: dict, res: pd.Series):
    level = res["prediksi"]
    color = LEVEL_COLOR[level]
    st.markdown(
        f"<div class='result' style='border-left-color:{color}'>"
        f"<div class='lbl'>Perkiraan risiko</div>"
        f"<div class='lvl' style='color:{color}'>{LEVEL_ID[level]}</div>"
        f"<div class='conf'>Keyakinan model: {pct(res[level])}</div>"
        f"<div class='note'>{LEVEL_NOTE[level]}</div></div>", unsafe_allow_html=True)

    bars = "".join(
        f"<div class='bar'><div class='top'><span>{LEVEL_ID[lv]}</span><code>{pct(res[lv])}</code></div>"
        f"<div class='track'><div class='fill' style='width:{max(res[lv], 0.005) * 100:.1f}%;"
        f"background:{LEVEL_COLOR[lv]}'></div></div></div>" for lv in meta["labels"])
    st.markdown(f"<div class='card'><div class='ttl'>Peluang tiap kategori</div>{bars}</div>",
                unsafe_allow_html=True)

    factors = risk_factors(row)
    if factors:
        items = "".join(f"<li><div><b>{name}</b><span>{action}</span></div></li>" for name, action in factors)
        body = f"<ol class='factors'>{items}</ol>"
    else:
        body = "<p class='plain'>Tidak ada faktor risiko utama yang terdeteksi dari isian ini.</p>"
    st.markdown(f"<div class='card'><div class='ttl'>Faktor risiko & saran tindak lanjut</div>{body}</div>",
                unsafe_allow_html=True)


# ---------------------------------------------------------------- page: single child
if page == "Cek satu balita":
    hero("Skrining dini · 1 balita", "Cek risiko stunting balita",
         "Isi data anak dan keluarganya di empat tab, lalu tekan Cek risiko. "
         "Hasil, peluang, dan saran tindak lanjut muncul di sebelah kanan.")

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
        _, q0, q1, q2 = st.columns([0.4, 0.8, 1.4, 1.4], vertical_alignment="center")
        q0.markdown("<div class='qf-label'>Isi otomatis:</div>", unsafe_allow_html=True)
        q1.button("Contoh: risiko rendah", type="tertiary", on_click=apply_preset,
                  args=("Contoh risiko rendah",))
        q2.button("Contoh: risiko tinggi", type="tertiary", on_click=apply_preset,
                  args=("Contoh risiko tinggi",))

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
            submitted = st.form_submit_button("Cek risiko", type="primary")

    if submitted:
        row = {c: st.session_state[f"in_{c}"] for c in meta["num_features"] + meta["cat_features"]}
        res = predict(model, meta, pd.DataFrame([row])).iloc[0]
        st.session_state["last_result"] = (row, res)

    with right:
        if "last_result" in st.session_state:
            show_result(*st.session_state["last_result"])
        else:
            st.markdown("<div class='empty'><b>Belum ada hasil</b><br>"
                        "Isi form di sebelah kiri atau pakai isian contoh, lalu tekan Cek risiko."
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
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#2D5A3D", fontcolor="#1A1A1A", fontname="Helvetica", penwidth=1];
  a [label="Input\\nform 1 balita\\natau CSV"];
  b [label="Validasi & penyesuaian\\ntipe data"];
  c [label="Preprocessing\\n(imputasi, scaling,\\none-hot)"];
  d [label="Model XGBoost\\n(.joblib)"];
  e [label="Output\\ntingkat risiko, peluang,\\nfaktor & saran"];
  edge [color="#9C9690"];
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
