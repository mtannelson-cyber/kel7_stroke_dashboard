import streamlit as st
import pandas as pd
import numpy as np
import joblib
import math

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

# -------------------------------------------------
# OPSIONAL: NAVIGASI INTERAKTIF (OPTION MENU)
# -------------------------------------------------
try:
    from streamlit_option_menu import option_menu
    HAS_OPTION_MENU = True
except ImportError:
    HAS_OPTION_MENU = False

# -------------------------------------------------
# KONFIGURASI HALAMAN
# -------------------------------------------------
st.set_page_config(
    page_title="Stroke Prediction Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =================================================
# THEME ENGINE: LIGHT MODE & DARK MODE
# =================================================

theme_choice = st.sidebar.radio(
    "Tema tampilan",
    ["Mode terang", "Mode gelap"],
    index=0
)

if theme_choice == "Mode gelap":
    BG_MAIN = "#0f172a"
    SIDEBAR_BG = "#020617"
    TEXT_MAIN = "#f9fafb"
    CARD_BG = "#020617"
    CARD_BORDER = "#1e293b"
    PRIMARY_COLOR = "#f97373"
    HERO_CARD_BG = "rgba(15,23,42,0.85)"
    HERO_CARD_TEXT = "#f9fafb"
    CHIP_BG = "rgba(15,23,42,0.75)"
    CHIP_TEXT = "#e5e7eb"
    TAG_TEXT = "#e5e7eb"
    DF_HEADER_BG = "#0b1120"
    DF_HEADER_TEXT = "#e5e7eb"
else:
    BG_MAIN = "#f8fafc"
    SIDEBAR_BG = "#ffffff"
    TEXT_MAIN = "#111827"
    CARD_BG = "#ffffff"
    CARD_BORDER = "#e5e7eb"
    PRIMARY_COLOR = "#e63946"
    HERO_CARD_BG = "#f9fafb"
    HERO_CARD_TEXT = "#111827"
    CHIP_BG = "#e5e7eb"
    CHIP_TEXT = "#111827"
    TAG_TEXT = "#111827"
    DF_HEADER_BG = "#e5e7eb"
    DF_HEADER_TEXT = "#111827"

BG_LIGHT = SIDEBAR_BG

# ================= CSS GLOBAL ====================
st.markdown(
    f"""
    <style>
    /* ===== AREA UTAMA ===== */
    .stApp {{
        background-color: {BG_MAIN} !important;
        color: {TEXT_MAIN} !important;
    }}

    .block-container {{
        padding-top: 2rem;
        background-color: {BG_MAIN} !important;
        color: {TEXT_MAIN} !important;
        max-width: 1200px;
    }}

    .block-container p,
    .block-container span,
    .block-container label,
    .block-container li,
    .block-container h1,
    .block-container h2,
    .block-container h3,
    .block-container h4,
    .block-container h5,
    .block-container h6 {{
        color: {TEXT_MAIN} !important;
    }}

    /* ===== SIDEBAR ===== */
    section[data-testid="stSidebar"] {{
        background-color: {SIDEBAR_BG} !important;
    }}
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{
        color: {TEXT_MAIN} !important;
    }}

    /* ===== HERO SECTION ===== */
    .hero-container {{
        display: flex;
        flex-wrap: wrap;
        gap: 1.75rem;
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        border: 1px solid {CARD_BORDER};
        background: radial-gradient(circle at top left, rgba(248,250,252,0.07), transparent 55%),
                    radial-gradient(circle at bottom right, rgba(248,113,113,0.08), transparent 55%),
                    {CARD_BG};
        box-shadow: 0 14px 30px rgba(15,23,42,0.45);
        align-items: center;
        margin-bottom: 1.6rem;
    }}
    .hero-left {{
        flex: 1.4;
        min-width: 260px;
    }}
    .hero-right {{
        flex: 1;
        min-width: 260px;
    }}
    .hero-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.2rem 0.75rem;
        border-radius: 999px;
        background-color: rgba(248,113,113,0.15);
        color: {PRIMARY_COLOR};
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 0.45rem;
    }}
    .hero-title {{
        font-size: 30px;
        font-weight: 800;
        margin: 0.1rem 0 0.4rem 0;
    }}
    .hero-subtitle {{
        font-size: 14px;
        max-width: 460px;
        opacity: 0.9;
        margin-bottom: 0.8rem;
    }}
    .hero-tags {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.2rem;
    }}
    .pill-tag {{
        padding: 0.15rem 0.7rem;
        border-radius: 999px;
        border: 1px solid rgba(148,163,184,0.6);
        font-size: 11px;
        color: {TAG_TEXT};
        backdrop-filter: blur(4px);
        background-color: rgba(148,163,184,0.12);
    }}
    .hero-list {{
        list-style: none;
        padding-left: 0;
        margin: 0.4rem 0 0.9rem 0;
        font-size: 13px;
    }}
    .hero-list li {{
        margin-bottom: 0.25rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }}
    .hero-list li span.icon-circle {{
        width: 20px;
        height: 20px;
        border-radius: 999px;
        background-color: rgba(15,23,42,0.6);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 11px;
        color: #f9fafb;
    }}

    /* ===== KARTU KANAN DI HERO ===== */
    .hero-mini-card {{
        border-radius: 14px;
        padding: 0.85rem 0.9rem;
        border: 1px dashed rgba(148,163,184,0.7);
        background-color: {HERO_CARD_BG};
        font-size: 12px;
        color: {HERO_CARD_TEXT};
    }}
    .hero-mini-card * {{
        color: {HERO_CARD_TEXT} !important;
    }}
    .hero-mini-title {{
        font-weight: 600;
        font-size: 12px;
        margin-bottom: 0.15rem;
    }}
    .hero-mini-points {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.3rem 0.6rem;
        margin-top: 0.25rem;
    }}
    .mini-dot {{
        font-size: 11px;
    }}

    /* ===== METRIC CARD / KPI ===== */
    .metric-card {{
        padding: 12px 16px;
        border-radius: 16px;
        border: 1px solid {CARD_BORDER};
        background-color: {CARD_BG};
        transition: box-shadow 0.2s ease, transform 0.2s ease, border-color 0.2s ease;
    }}
    .metric-card:hover {{
        border-color: {PRIMARY_COLOR};
        box-shadow: 0 8px 20px rgba(15,23,42,0.55);
        transform: translateY(-3px);
    }}

    .kpi-card {{
        position: relative;
        overflow: hidden;
    }}
    .kpi-icon {{
        width: 30px;
        height: 30px;
        border-radius: 999px;
        background-color: rgba(248,113,113,0.18);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
        margin-bottom: 0.4rem;
    }}
    .kpi-label {{
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9ca3af;
    }}
    .kpi-value {{
        font-size: 24px;
        font-weight: 700;
        margin-top: 0.05rem;
    }}
    .kpi-caption {{
        font-size: 11px;
        color: #9ca3af;
        margin-top: 0.1rem;
    }}

    /* label dan nilai metric bawaan */
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] * {{
        font-size: 14px !important;
        color: {TEXT_MAIN} !important;
    }}
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {{
        font-size: 26px !important;
        font-weight: 700 !important;
        color: {TEXT_MAIN} !important;
    }}

    /* ===== CHIP BAR HIGHLIGHT ===== */
    .chip-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.4rem 0 1.0rem 0;
    }}
    .chip-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.18rem 0.7rem;
        border-radius: 999px;
        border: 1px solid rgba(148,163,184,0.6);
        font-size: 11px;
        background-color: {CHIP_BG};
        color: {CHIP_TEXT};
    }}
    .chip-pill span.dot {{
        width: 7px;
        height: 7px;
        border-radius: 999px;
        background-color: {PRIMARY_COLOR};
    }}

    /* ===== DATAFRAME ===== */
    .stDataFrame, .dataframe {{
        background-color: {CARD_BG} !important;
        color: {TEXT_MAIN} !important;
    }}
    .stDataFrame thead tr th {{
        background-color: {DF_HEADER_BG} !important;
        color: {DF_HEADER_TEXT} !important;
    }}

    /* ===== TABS ===== */
    div[role="tablist"] > button {{
        background-color: {CARD_BG} !important;
        color: {TEXT_MAIN} !important;
        border: 1px solid {CARD_BORDER};
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        font-size: 14px;
    }}
    div[role="tablist"] > button[data-selected="true"] {{
        background-color: {PRIMARY_COLOR} !important;
        color: #ffffff !important;
        border-color: {PRIMARY_COLOR} !important;
    }}

    hr {{
        margin: 0.5rem 0 1.2rem 0;
        border-color: {CARD_BORDER};
    }}

    /* ===== KARTU BERITA ===== */
    .news-card {{
        border-radius: 12px;
        border: 1px solid {CARD_BORDER};
        padding: 14px 16px;
        background: {CARD_BG};
        color: {TEXT_MAIN};
        box-shadow: 0 4px 10px rgba(15,23,42,0.25);
        height: 100%;
        transition: 0.25s ease;
    }}
    .news-card:hover {{
        border-color: {PRIMARY_COLOR};
        box-shadow: 0 8px 20px rgba(15,23,42,0.6);
        transform: translateY(-4px);
    }}
    .news-chip {{
        display: inline-block;
        font-size: 11px;
        padding: 2px 8px;
        border-radius: 999px;
        background: #fecaca;
        color: #7f1d1d;
        margin-bottom: 4px;
    }}
    .news-card h4 {{
        font-size: 14px;
        margin: 4px 0 6px 0;
        color: {TEXT_MAIN};
    }}
    .news-card p {{
        font-size: 12px;
        color: #9ca3af;
        margin: 0 0 8px 0;
    }}
    .news-link {{
        font-size: 12px;
        color: {PRIMARY_COLOR};
    }}

    /* ===== TITLE SECTION ===== */
    .section-title {{
        font-size: 20px;
        font-weight: 700;
        margin-top: 0.5rem;
        margin-bottom: 0.4rem;
    }}
    .section-sub {{
        font-size: 12px;
        color: #9ca3af;
        margin-bottom: 0.6rem;
    }}

    /* ===== BUTTON: st.button ===== */
    div.stButton > button {{
        background-color: {PRIMARY_COLOR} !important;
        color: #ffffff !important;
        border-radius: 999px !important;
        padding: 0.45rem 1.3rem !important;
        border: 1px solid {PRIMARY_COLOR} !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        box-shadow: 0 4px 10px rgba(15,23,42,0.45);
        cursor: pointer;
    }}
    div.stButton > button:hover {{
        background-color: transparent !important;
        color: {PRIMARY_COLOR} !important;
        border-color: {PRIMARY_COLOR} !important;
        box-shadow: 0 6px 14px rgba(15,23,42,0.55);
    }}
    div.stButton > button:focus {{ 
        outline: none !important;
        box-shadow: 0 0 0 2px rgba(248,250,252,0.4);
    }}

    /* ===== BUTTON: download_button ===== */
    div.stDownloadButton > button {{
        background-color: {PRIMARY_COLOR} !important;
        color: #ffffff !important;
        border-radius: 999px !important;
        padding: 0.35rem 1.1rem !important;
        border: 1px solid {PRIMARY_COLOR} !important;
        font-weight: 500 !important;
        font-size: 13px !important;
        box-shadow: 0 3px 8px rgba(15,23,42,0.45);
        cursor: pointer;
    }}
    div.stDownloadButton > button:hover {{
        background-color: transparent !important;
        color: {PRIMARY_COLOR} !important;
        border-color: {PRIMARY_COLOR} !important;
        box-shadow: 0 5px 12px rgba(15,23,42,0.6);
    }}

    /* ===== BEST MODEL CARD ===== */
    .best-model-card {{
        border-radius: 16px;
        border: 1px solid {CARD_BORDER};
        background: {CARD_BG};
        padding: 0.9rem 1.1rem;
        display: flex;
        flex-direction: column;
        gap: 0.4rem;
    }}
    .best-model-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
    }}
    .best-model-badge {{
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        background-color: rgba(248,113,113,0.15);
        color: {PRIMARY_COLOR};
        font-size: 11px;
        font-weight: 600;
    }}
    .best-model-title {{
        font-size: 15px;
        font-weight: 700;
    }}
    .best-model-metrics {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem 1.2rem;
        font-size: 12px;
    }}
    .best-model-metrics span.label {{
        color: #9ca3af;
        font-size: 11px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------
# OPSIONAL: SHAP UNTUK EXPLAINABILITY
# -------------------------------------------------
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# -------------------------------------------------
# LOAD DATA & MODELS
# -------------------------------------------------
@st.cache_data
def load_clean_data():
    df = pd.read_csv("data/stroke_data_clean.csv")
    return df

@st.cache_data
def load_raw_data():
    raw = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
    return raw

@st.cache_resource
def load_models():
    logreg = joblib.load("models/logreg_ridge_smote.pkl")
    catboost = joblib.load("models/catboost_stroke.pkl")
    return logreg, catboost


df = load_clean_data()
raw_df = load_raw_data()
logreg_model, cat_model = load_models()

# -------------------------------------------------
# PERSIAPKAN DATA UNTUK EVALUASI MODEL
# -------------------------------------------------
numeric_features = ["age", "avg_glucose_level", "bmi"]
categorical_features = [
    "gender", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "smoking_status"
]
feature_cols = numeric_features + categorical_features

X = df[feature_cols].copy()
y = df["stroke"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

y_proba_logreg = logreg_model.predict_proba(X_test)[:, 1]
y_proba_cat = cat_model.predict_proba(X_test)[:, 1]

# -------------------------------------------------
# FUNGSI BANTUAN
# -------------------------------------------------
def specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp)


def compute_metrics(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred)
    spec = specificity(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    cm = confusion_matrix(y_true, y_pred)
    return acc, sens, spec, f1, auc, cm


def plot_confusion(cm):
    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Pred 0", "Pred 1"]
    )
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix")
    st.pyplot(fig, use_container_width=False)


def render_news_card(title, source, desc, url):
    st.markdown(
        f"""
        <a href="{url}" target="_blank" style="text-decoration:none;">
          <div class="news-card">
            <div class="news-chip">{source}</div>
            <h4>{title}</h4>
            <p>{desc}</p>
            <span class="news-link">Baca selengkapnya →</span>
          </div>
        </a>
        """,
        unsafe_allow_html=True,
    )

# -------------------------------------------------
# SHAP UNTUK CATBOOST
# -------------------------------------------------
if SHAP_AVAILABLE:

    @st.cache_resource
    def get_catboost_explainer():
        return shap.TreeExplainer(cat_model)

    def get_shap_values_global(X_sample):
        explainer = get_catboost_explainer()
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        return shap_vals

    def get_shap_values_single(input_df):
        explainer = get_catboost_explainer()
        shap_vals = explainer.shap_values(input_df)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        return shap_vals[0]

# -------------------------------------------------
# RINGKASAN METRIK MODEL UNTUK PANEL "MODEL TERBAIK"
# -------------------------------------------------
log_acc, log_sens, log_spec, log_f1, log_auc, _ = compute_metrics(
    y_test, y_proba_logreg, threshold=0.5
)
cat_acc, cat_sens, cat_spec, cat_f1, cat_auc, _ = compute_metrics(
    y_test, y_proba_cat, threshold=0.5
)

model_summaries = {
    "Logistic Regression": {
        "Accuracy": log_acc,
        "Sensitivity": log_sens,
        "Specificity": log_spec,
        "F1": log_f1,
        "AUC": log_auc,
    },
    "CatBoost": {
        "Accuracy": cat_acc,
        "Sensitivity": cat_sens,
        "Specificity": cat_spec,
        "F1": cat_f1,
        "AUC": cat_auc,
    },
}

best_model_name = max(model_summaries.keys(), key=lambda m: model_summaries[m]["AUC"])
best_model = model_summaries[best_model_name]

# tabel deskripsi variabel
var_desc = pd.DataFrame([
    ["id", "ID unik tiap observasi", "Numerik (int)"],
    ["gender", "Jenis kelamin", "Kategorik"],
    ["age", "Umur (tahun)", "Numerik (float)"],
    ["hypertension", "Riwayat hipertensi (0=tidak,1=ya)", "Biner (0/1)"],
    ["heart_disease", "Riwayat penyakit jantung (0=tidak,1=ya)", "Biner (0/1)"],
    ["ever_married", "Status pernah menikah", "Kategorik"],
    ["work_type", "Tipe pekerjaan", "Kategorik"],
    ["Residence_type", "Tipe tempat tinggal (Urban/Rural)", "Kategorik"],
    ["avg_glucose_level", "Rata-rata kadar glukosa darah", "Numerik (float)"],
    ["bmi", "Body Mass Index", "Numerik (float)"],
    ["smoking_status", "Status merokok", "Kategorik"],
    ["stroke", "Kejadian stroke (0=tidak,1=ya)", "Target (biner)"],
], columns=["Variabel", "Deskripsi", "Tipe Data"])

# -------------------------------------------------
# SIDEBAR NAVIGASI
# -------------------------------------------------
options = [
    "Home",
    "Dataset",
    "EDA",
    "Model Performance",
    "Threshold Tuning",
    "Feature Importance (CatBoost)",
    "Predict New Patient"
]
icons = [
    "house-fill",
    "folder2-open",
    "search",
    "bar-chart-line",
    "sliders",
    "stars",
    "person-check"
]
labels_radio = {
    "Home": "🏠 Home",
    "Dataset": "📁 Dataset",
    "EDA": "🔍 EDA",
    "Model Performance": "📈 Model Performance",
    "Threshold Tuning": "🎚️ Threshold Tuning",
    "Feature Importance (CatBoost)": "⭐ Feature Importance (CatBoost)",
    "Predict New Patient": "🧪 Predict New Patient",
}

if HAS_OPTION_MENU:
    with st.sidebar:
        st.markdown("## 🧠 Stroke Dashboard")
        page = option_menu(
            "",
            options,
            icons=icons,
            menu_icon="heart-pulse",
            default_index=0,
            styles={
                "container": {
                    "padding": "0!important",
                    "background-color": SIDEBAR_BG
                },
                "icon": {"color": PRIMARY_COLOR, "font-size": "18px"},
                "nav-link": {
                    "font-size": "14px",
                    "text-align": "left",
                    "margin": "2px",
                    "padding": "8px 12px",
                    "border-radius": "6px",
                    "color": TEXT_MAIN,
                },
                "nav-link-selected": {
                    "background-color": PRIMARY_COLOR,
                    "color": "white",
                },
            },
        )

        with st.expander("Tentang dashboard"):
            st.write(
                "Dashboard ini membantu mengeksplorasi data pasien dan memprediksi risiko stroke "
                "menggunakan Logistic Regression dan CatBoost."
            )

        st.markdown("---")
        st.markdown("### 👥 Tim penyusun")
        st.markdown(
            """
**Kelompok Stroke Prediction**

- Ferdian Dhanino Rachmawan (5003231102)  
- Kresna Wijaya (5003231105)  
- Michael Tannelson (5003231120)  
"""
        )

        st.markdown("---")
        st.markdown("Made with ❤️ using Streamlit")
else:
    st.sidebar.markdown("### 🧠 Stroke Prediction Dashboard")
    st.sidebar.markdown("Gunakan menu di bawah untuk berpindah halaman.")
    page = st.sidebar.radio(
        "Navigation",
        options,
        format_func=lambda x: labels_radio[x]
    )

    with st.sidebar.expander("Tentang dashboard"):
        st.write(
            "Dashboard ini membantu mengeksplorasi data pasien dan memprediksi risiko stroke "
            "menggunakan Logistic Regression dan CatBoost."
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 👥 Tim penyusun")
    st.sidebar.markdown(
        """
**Kelompok Stroke Prediction**

- Ferdian Dhanino Rachmawan (5003231102)  
- Kresna Wijaya (5003231105)  
- Michael Tannelson (5003231120)  
"""
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("Made with ❤️ using Streamlit")

# -------------------------------------------------
# 1. HOME
# -------------------------------------------------
if page == "Home":
    total_obs = len(df)
    total_stroke = int(df["stroke"].sum())
    prevalence = df["stroke"].mean() * 100
    mean_age_stroke = df[df["stroke"] == 1]["age"].mean()

    st.markdown(
        f"""
        <div class="hero-container">
          <div class="hero-left">
            <div class="hero-badge">
              <span>🧠</span> Prediksi Risiko Stroke
            </div>
            <div class="hero-title">Dashboard Risiko Stroke</div>
            <p class="hero-subtitle">
              Kamu bisa melihat pola faktor risiko, membandingkan model machine learning,
              dan menguji probabilitas stroke untuk pasien baru secara interaktif.
            </p>
            <ul class="hero-list">
              <li>
                <span class="icon-circle">📊</span>
                <span>Eksplorasi distribusi umur, BMI, dan kadar glukosa.</span>
              </li>
              <li>
                <span class="icon-circle">🤖</span>
                <span>Bandingkan Logistic Regression dan CatBoost di data imbalanced.</span>
              </li>
              <li>
                <span class="icon-circle">🩺</span>
                <span>Masukkan profil pasien dan lihat estimasi probabilitas stroke.</span>
              </li>
            </ul>
            <div class="hero-tags">
              <span class="pill-tag">Machine learning klinis</span>
              <span class="pill-tag">Imbalanced data</span>
              <span class="pill-tag">Explainable AI</span>
            </div>
          </div>
          <div class="hero-right">
            <div class="hero-mini-card">
              <div class="hero-mini-title">Bagaimana cara membaca dashboard ini?</div>
              <div class="hero-mini-points">
                <span class="mini-dot">• Mulai dari ringkasan dataset di bawah.</span>
                <span class="mini-dot">• Cek pola di menu EDA.</span>
                <span class="mini-dot">• Pilih model terbaik di Model Performance.</span>
                <span class="mini-dot">• Sesuaikan threshold di Threshold Tuning.</span>
                <span class="mini-dot">• Uji pasien baru di Predict New Patient.</span>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-title">Ringkasan dataset</div>'
        '<div class="section-sub">Angka dasar yang menjadi fondasi pemodelan risiko stroke.</div>',
        unsafe_allow_html=True,
    )

    kpi1, kpi2, kpi3 = st.columns(3)
    with kpi1:
        st.markdown(
            f"""
            <div class="metric-card kpi-card">
              <div class="kpi-icon">👥</div>
              <div class="kpi-label">Jumlah pasien</div>
              <div class="kpi-value">{total_obs:,}</div>
              <div class="kpi-caption">Observasi yang digunakan untuk melatih model.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            f"""
            <div class="metric-card kpi-card">
              <div class="kpi-icon">⚡</div>
              <div class="kpi-label">Jumlah kasus stroke</div>
              <div class="kpi-value">{total_stroke:,}</div>
              <div class="kpi-caption">Pasien dengan label stroke = 1 pada dataset.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            f"""
            <div class="metric-card kpi-card">
              <div class="kpi-icon">📉</div>
              <div class="kpi-label">Prevalensi stroke</div>
              <div class="kpi-value">{prevalence:.2f}%</div>
              <div class="kpi-caption">Proporsi kasus stroke di seluruh pasien.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="chip-row">
          <div class="chip-pill">
            <span class="dot"></span>
            <span>Rata-rata umur pasien stroke sekitar {mean_age_stroke:.1f} tahun.</span>
          </div>
          <div class="chip-pill">
            <span class="dot"></span>
            <span>Dataset imbalanced, sehingga threshold dan metrik sensitivitas penting.</span>
          </div>
          <div class="chip-pill">
            <span class="dot"></span>
            <span>Model fokus pada deteksi dini pasien berisiko, bukan diagnosis klinis.</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # PANEL MODEL TERBAIK
    st.markdown(
        '<div class="section-title">Ringkasan model terbaik</div>'
        '<div class="section-sub">Model dibandingkan di test set dengan threshold 0.5.</div>',
        unsafe_allow_html=True,
    )

    col_best1, col_best2 = st.columns([2, 1])
    with col_best1:
        st.markdown(
            f"""
            <div class="best-model-card">
              <div class="best-model-header">
                <div>
                  <div class="best-model-badge">Model terbaik saat ini</div>
                  <div class="best-model-title">{best_model_name}</div>
                </div>
              </div>
              <div class="best-model-metrics">
                <div>
                  <span class="label">AUC</span><br/>
                  <strong>{best_model["AUC"]:.3f}</strong>
                </div>
                <div>
                  <span class="label">Sensitivity</span><br/>
                  <strong>{best_model["Sensitivity"]:.3f}</strong>
                </div>
                <div>
                  <span class="label">Specificity</span><br/>
                  <strong>{best_model["Specificity"]:.3f}</strong>
                </div>
                <div>
                  <span class="label">Accuracy</span><br/>
                  <strong>{best_model["Accuracy"]:.3f}</strong>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_best2:
        st.markdown(
            """
Metrik utama:
- AUC mengukur kemampuan model membedakan pasien stroke dan tidak.  
- Sensitivity menunjukkan seberapa banyak kasus stroke yang terdeteksi.  
- Specificity menunjukkan seberapa banyak pasien sehat yang tidak salah ditandai stroke.  
"""
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Berita dan edukasi stroke</div>'
        '<div class="section-sub">Beberapa referensi publik untuk memahami konteks klinis dan kesehatan masyarakat.</div>',
        unsafe_allow_html=True,
    )

    col_n1, col_n2, col_n3 = st.columns(3)
    with col_n1:
        render_news_card(
            title="Stroke jadi pembunuh nomor satu di Indonesia",
            source="CNBC Indonesia",
            desc="Mengulas mengapa stroke menjadi penyebab kematian utama dan gejala yang sering diabaikan.",
            url="https://www.cnbcindonesia.com/lifestyle/20251201141131-33-690015/stroke-jadi-pembunuh-nomor-satu-di-ri-gejalanya-sering-diabaikan",
        )
    with col_n2:
        render_news_card(
            title="Apa saja penyebab stroke?",
            source="Halodoc",
            desc="Menjelaskan faktor risiko medis dan gaya hidup yang meningkatkan peluang stroke.",
            url="https://www.halodoc.com/artikel/apa-saja-penyebab-stroke-ini-jawabannya?srsltid=AfmBOoqaQIz0krx9VAFYNzpsLyVtusQyrKqtBkZmOG5I_VsXWrEYPn5J",
        )
    with col_n3:
        render_news_card(
            title="Terapi untuk pemulihan stroke ringan",
            source="Halodoc",
            desc="Ringkasan beberapa terapi yang membantu proses pemulihan pasca stroke ringan.",
            url="https://www.halodoc.com/artikel/lakukan-5-terapi-ini-untuk-sembuhkan-stroke-ringan",
        )

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-title">Sekilas tentang stroke</div>', unsafe_allow_html=True)
        st.markdown(
            """
Stroke terjadi saat aliran darah ke bagian otak berkurang atau terhenti.
Sel otak kekurangan oksigen dan nutrisi sehingga mulai rusak dalam beberapa menit.

Beberapa gejala yang perlu Kamu waspadai:
- wajah mendadak tidak simetris  
- kelemahan atau baal di satu sisi tubuh  
- bicara pelo atau sulit berbicara  
- pandangan kabur mendadak  
- pusing berat atau sulit berjalan  
"""
        )

    with col_b:
        st.markdown('<div class="section-title">Apa yang bisa Kamu lakukan di dashboard ini?</div>', unsafe_allow_html=True)
        st.markdown(
            """
- Melihat distribusi umur, BMI, dan kadar glukosa.  
- Membandingkan performa Logistic Regression dan CatBoost.  
- Mencoba berbagai threshold untuk menyeimbangkan sensitivitas dan specificity.  
- Menginput data pasien baru dan melihat probabilitas stroke.  
- Membaca fitur apa yang paling berkontribusi terhadap prediksi (feature importance dan SHAP).  
"""
        )

    st.markdown("---")

    st.subheader("Video pengantar stroke")
    col_v1, col_v2 = st.columns([2, 1])
    with col_v1:
        st.video("https://youtu.be/RHm1_XYE3n0?si=N1Y6adNE8j4clQxU")
    with col_v2:
        st.markdown(
            """
Video ini membantu Kamu memahami:
- definisi stroke  
- contoh gejala khas  
- faktor risiko utama  
- pentingnya datang cepat ke fasilitas kesehatan  
"""
        )

# -------------------------------------------------
# 2. DATASET
# -------------------------------------------------
elif page == "Dataset":
    st.title("📁 Dataset Stroke Prediction")

    st.info(
        "Dataset berasal dari Healthcare Stroke Dataset. Data berisi profil demografis dan "
        "faktor risiko pasien. Pada tahap preprocessing dilakukan penghapusan duplikasi, "
        "imputasi missing value BMI dengan median, "
        "serta encoding variabel kategorik sehingga siap dipakai untuk modeling."
    )

    tab_info, tab_raw, tab_clean = st.tabs(
        ["Info Variabel", "Data Mentah", "Data Clean"]
    )

    with tab_info:
        st.subheader("Struktur Variabel")
        st.dataframe(var_desc, use_container_width=True)

    with tab_raw:
        st.subheader("Dataset Mentah (Belum Preprocessing)")

        col_raw1, col_raw2 = st.columns(2)
        with col_raw1:
            st.write("Jumlah observasi (raw):", raw_df.shape[0])
        with col_raw2:
            st.write("Jumlah kolom (raw):", raw_df.shape[1])

        page_size_raw = 100
        n_pages_raw = math.ceil(len(raw_df) / page_size_raw)
        raw_page = st.number_input(
            "Halaman data mentah",
            min_value=1,
            max_value=max(1, n_pages_raw),
            value=1,
            step=1
        )
        start_raw = (raw_page - 1) * page_size_raw
        end_raw = start_raw + page_size_raw
        st.caption(
            f"Menampilkan baris {start_raw+1} sampai {min(end_raw, len(raw_df))} "
            f"dari {len(raw_df)}"
        )

        st.dataframe(
            raw_df.iloc[start_raw:end_raw],
            use_container_width=True,
            height=350
        )

        raw_csv = raw_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Dataset Mentah (CSV)",
            data=raw_csv,
            file_name="healthcare-dataset-stroke-data-raw.csv",
            mime="text/csv"
        )

        st.markdown("#### Kualitas Data Mentah")

        mv_raw = raw_df.isna().sum()
        mv_raw_df = pd.DataFrame({
            "Variabel": mv_raw.index,
            "Jumlah Missing": mv_raw.values,
            "Persentase Missing (%)": (mv_raw.values / len(raw_df) * 100).round(2)
        })
        st.dataframe(mv_raw_df, use_container_width=True)

        dup_raw = raw_df.duplicated().sum()
        st.write("Jumlah baris duplikat:", int(dup_raw))

        if dup_raw > 0:
            with st.expander("Lihat baris duplikat"):
                st.dataframe(
                    raw_df[raw_df.duplicated(keep=False)],
                    use_container_width=True
                )

    with tab_clean:
        st.subheader("Dataset Clean (Sudah Preprocessing)")
        st.caption(
            "Dataset ini sudah dibersihkan, diimputasi, dan diencoding sehingga konsisten "
            "dengan fitur yang digunakan pada menu EDA dan pemodelan."
        )

        col_clean1, col_clean2 = st.columns(2)
        with col_clean1:
            st.write("Jumlah observasi (clean):", df.shape[0])
        with col_clean2:
            st.write("Jumlah kolom (clean):", df.shape[1])

        total_missing_clean = int(df.isna().sum().sum())
        dup_clean = int(df.duplicated().sum())

        st.write("Missing value setelah preprocessing:", total_missing_clean)
        st.write("Baris duplikat setelah preprocessing:", dup_clean)

        page_size_clean = 100
        n_pages_clean = math.ceil(len(df) / page_size_clean)
        clean_page = st.number_input(
            "Halaman data clean",
            min_value=1,
            max_value=max(1, n_pages_clean),
            value=1,
            step=1
        )
        start_clean = (clean_page - 1) * page_size_clean
        end_clean = start_clean + page_size_clean
        st.caption(
            f"Menampilkan baris {start_clean+1} sampai {min(end_clean, len(df))} "
            f"dari {len(df)}"
        )

        st.dataframe(
            df.iloc[start_clean:end_clean],
            use_container_width=True,
            height=350
        )

        clean_csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Dataset Clean (CSV)",
            data=clean_csv,
            file_name="stroke_data_clean.csv",
            mime="text/csv"
        )

# -------------------------------------------------
# 3. EDA
# -------------------------------------------------
elif page == "EDA":
    st.title("🔍 Exploratory Data Analysis (EDA) – Data Clean")

    tab_sum, tab_num, tab_cat = st.tabs(
        ["Ringkasan", "Fitur Numerik", "Fitur Kategorik"]
    )

    with tab_sum:
        st.subheader("Ringkasan Data Umum (Variabel Numerik)")

        col_info1, col_info2 = st.columns(2)
        with col_info1:
            st.write("Jumlah observasi:", df.shape[0])
        with col_info2:
            st.write("Jumlah fitur numerik:", len(numeric_features) + 1)

        summary_rows = []
        for col in numeric_features + ["stroke"]:
            series = df[col]
            summary_rows.append({
                "Variabel": col,
                "Count non-missing": int(series.notna().sum()),
                "n_unique": int(series.nunique()),
                "Mean": series.mean(),
                "Std": series.std(),
                "Min": series.min(),
                "p25": series.quantile(0.25),
                "p50": series.median(),
                "p75": series.quantile(0.75),
                "Max": series.max(),
            })

        summary_df = pd.DataFrame(summary_rows).set_index("Variabel")
        st.dataframe(summary_df, use_container_width=True)

        prop_stroke = df["stroke"].mean() * 100

        st.markdown(
            f"""
Ringkasan singkat:

- Dataset berisi **{df.shape[0]}** pasien, sekitar **{prop_stroke:.2f}%** di antaranya mengalami stroke.  
- Umur pasien rata rata sekitar **{df['age'].mean():.1f}** tahun, dengan rentang usia yang luas.  
- Rata rata kadar glukosa sekitar **{df['avg_glucose_level'].mean():.1f}** mg/dL, mayoritas berada di rentang normal hingga sedikit meningkat.  
- Rata rata BMI sekitar **{df['bmi'].mean():.1f}**, mengindikasikan banyak pasien berada di kategori overweight atau obesitas.  
"""
        )

    with tab_num:
        st.subheader("Distribusi dan Hubungan Fitur Numerik")

        num_choice = st.selectbox("Pilih fitur numerik", numeric_features, index=0)
        filter_stroke = st.selectbox(
            "Filter berdasarkan status stroke",
            ["Semua", "Hanya Tidak Stroke (0)", "Hanya Stroke (1)"],
            index=0
        )

        if filter_stroke == "Hanya Tidak Stroke (0)":
            df_plot = df[df["stroke"] == 0]
        elif filter_stroke == "Hanya Stroke (1)":
            df_plot = df[df["stroke"] == 1]
        else:
            df_plot = df

        fig_num = px.histogram(
            df_plot,
            x=num_choice,
            nbins=30,
            marginal="box",
            color="stroke",
            color_discrete_map={0: "steelblue", 1: "crimson"},
            title=f"Distribusi {num_choice} berdasarkan status stroke"
        )
        fig_num.update_layout(bargap=0.05, xaxis_title=num_choice, yaxis_title="Count")
        st.plotly_chart(fig_num, use_container_width=True)

        st.markdown("#### Scatter dua variabel numerik")

        col_sc1, col_sc2 = st.columns(2)
        with col_sc1:
            x_sc = st.selectbox("Sumbu X", numeric_features, index=0)
        with col_sc2:
            y_sc = st.selectbox("Sumbu Y", numeric_features, index=1)

        fig_sc = px.scatter(
            df,
            x=x_sc,
            y=y_sc,
            color="stroke",
            color_discrete_map={0: "steelblue", 1: "crimson"},
            hover_data=categorical_features,
            title=f"{y_sc} vs {x_sc} (warna berdasarkan stroke)"
        )
        st.plotly_chart(fig_sc, use_container_width=True)

        st.markdown("#### Boxplot numerik vs stroke")
        num_vs = st.selectbox("Pilih fitur numerik untuk boxplot", numeric_features)
        fig_box = px.box(
            df,
            x=df["stroke"].map({0: "Tidak Stroke", 1: "Stroke"}),
            y=num_vs,
            color="stroke",
            color_discrete_map={0: "steelblue", 1: "crimson"},
            title=f"{num_vs} berdasarkan status stroke"
        )
        fig_box.update_layout(xaxis_title="Stroke", yaxis_title=num_vs)
        st.plotly_chart(fig_box, use_container_width=True)

    with tab_cat:
        st.subheader("Distribusi Fitur Kategorik dan Proporsi Stroke")

        cat_freq_choice = st.selectbox(
            "Pilih fitur kategorik",
            categorical_features,
            key="cat_freq_choice"
        )

        freq = (
            df[cat_freq_choice]
            .value_counts(dropna=False)
            .rename("Count")
            .reset_index()
            .rename(columns={"index": cat_freq_choice})
        )
        freq["Persentase (%)"] = (freq["Count"] / freq["Count"].sum() * 100).round(2)
        st.dataframe(freq, use_container_width=True)

        vc = df[cat_freq_choice].value_counts().reset_index(name="count")
        vc.columns = [cat_freq_choice, "count"]

        fig_cat1 = px.bar(
            vc,
            x=cat_freq_choice,
            y="count",
            labels={cat_freq_choice: cat_freq_choice, "count": "Count"},
            title=f"Distribusi {cat_freq_choice}",
        )
        st.plotly_chart(fig_cat1, use_container_width=True)

        col_left, col_right = st.columns(2)

        with col_left:
            fig_cat_pie = px.pie(
                df,
                names=cat_freq_choice,
                title=f"Proporsi {cat_freq_choice}",
            )
            st.plotly_chart(fig_cat_pie, use_container_width=True)

        with col_right:
            prop_cat = df.groupby(cat_freq_choice)["stroke"].mean().reset_index()
            prop_cat["stroke"] = prop_cat["stroke"] * 100

            fig_cat2 = px.bar(
                prop_cat,
                x=cat_freq_choice,
                y="stroke",
                labels={"stroke": "Persentase Stroke (%)"},
                title=f"Persentase Stroke per {cat_freq_choice}",
                text="stroke"
            )
            fig_cat2.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            st.plotly_chart(fig_cat2, use_container_width=True)

# -------------------------------------------------
# 4. MODEL PERFORMANCE
# -------------------------------------------------
elif page == "Model Performance":
    st.title("📈 Perbandingan Performa Model")

    tab_single, tab_compare = st.tabs(["Per Model", "Perbandingan 2 Model"])

    with tab_single:
        model_name = st.selectbox("Pilih Model", ["Logistic Regression", "CatBoost"])

        y_proba = y_proba_logreg if model_name == "Logistic Regression" else y_proba_cat
        acc, sens, spec, f1, auc, cm = compute_metrics(y_test, y_proba, threshold=0.5)

        st.subheader("Metrik di Test Set (Threshold 0.5)")

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Accuracy", f"{acc:.3f}")
            st.caption("Proporsi prediksi yang benar.")
            st.markdown("</div>", unsafe_allow_html=True)
        with col_m2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Sensitivity (Recall 1)", f"{sens:.3f}")
            st.caption("Seberapa banyak kasus stroke yang terdeteksi.")
            st.markdown("</div>", unsafe_allow_html=True)
        with col_m3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Specificity (Recall 0)", f"{spec:.3f}")
            st.caption("Seberapa banyak pasien sehat yang tidak salah ditandai stroke.")
            st.markdown("</div>", unsafe_allow_html=True)

        col_m4, col_m5, _ = st.columns([1, 1, 1])
        with col_m4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("F1-score", f"{f1:.3f}")
            st.caption("Rata-rata harmonik precision dan recall.")
            st.markdown("</div>", unsafe_allow_html=True)
        with col_m5:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("AUC", f"{auc:.3f}")
            st.caption("Kemampuan model membedakan stroke dan tidak.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.subheader("Confusion Matrix")
        plot_confusion(cm)

    with tab_compare:
        st.subheader("ROC Curve LogReg vs CatBoost")
        fpr_log, tpr_log, _ = roc_curve(y_test, y_proba_logreg)
        fpr_cat, tpr_cat, _ = roc_curve(y_test, y_proba_cat)

        fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
        ax_roc.plot(fpr_log, tpr_log, label=f"LogReg (AUC={roc_auc_score(y_test, y_proba_logreg):.3f})")
        ax_roc.plot(fpr_cat, tpr_cat, label=f"CatBoost (AUC={roc_auc_score(y_test, y_proba_cat):.3f})")
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="grey")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend()
        st.pyplot(fig_roc, use_container_width=False)

        st.markdown("---")
        st.subheader("Ringkasan K-Fold CV dan Repeated Holdout")

        logreg_summary = {
            "Model": "Logistic Regression",
            "CV_Accuracy": 0.744227,
            "CV_Sensitivity": 0.766694,
            "CV_Specificity": 0.743058,
            "CV_F1": 0.225947,
            "CV_AUC": 0.833356,
            "RH_Accuracy": 0.740705,
            "RH_Sensitivity": 0.776000,
            "RH_Specificity": 0.738889,
            "RH_F1": 0.226328,
            "RH_AUC": 0.828436,
        }

        cat_summary = {
            "Model": "CatBoost",
            "CV_Accuracy": 0.693542,
            "CV_Sensitivity": 0.851265,
            "CV_Specificity": 0.685456,
            "CV_F1": 0.213052,
            "CV_AUC": 0.848790,
            "RH_Accuracy": 0.707632,
            "RH_Sensitivity": 0.820000,
            "RH_Specificity": 0.701852,
            "RH_F1": 0.218423,
            "RH_AUC": 0.834770,
        }

        cv_rh_df = pd.DataFrame([logreg_summary, cat_summary])
        st.dataframe(
            cv_rh_df.style.format("{:.3f}", subset=cv_rh_df.columns.difference(["Model"])),
            use_container_width=True
        )

        st.markdown("### Interpretasi singkat")

        cv_auc_log = logreg_summary["CV_AUC"]
        cv_auc_cat = cat_summary["CV_AUC"]
        rh_sens_log = logreg_summary["RH_Sensitivity"]
        rh_sens_cat = cat_summary["RH_Sensitivity"]
        rh_spec_log = logreg_summary["RH_Specificity"]
        rh_spec_cat = cat_summary["RH_Specificity"]

        if cv_auc_log >= cv_auc_cat:
            st.markdown(
                f"""
- Secara umum, **Logistic Regression** memiliki AUC CV sedikit lebih tinggi ({cv_auc_log:.3f}) dibanding CatBoost ({cv_auc_cat:.3f}).  
- Logistic Regression memberi keseimbangan yang cukup baik antara sensitivity dan specificity di repeated holdout.  
- Model ini cocok jika Kamu ingin model yang stabil dan lebih mudah dijelaskan ke klinisi.
"""
            )
        else:
            st.markdown(
                f"""
- **CatBoost** menunjukkan AUC CV lebih tinggi ({cv_auc_cat:.3f}) dibanding Logistic Regression ({cv_auc_log:.3f}).  
- Sensitivity CatBoost pada repeated holdout lebih tinggi ({rh_sens_cat:.3f}) sehingga lebih banyak kasus stroke yang terdeteksi.  
- Specificity Logistic Regression masih sedikit lebih baik ({rh_spec_log:.3f}), jadi pilihan model bisa disesuaikan dengan prioritas Kamu: deteksi kasus stroke sebanyak mungkin atau menjaga false positive tetap rendah.
"""
            )

# -------------------------------------------------
# 5. THRESHOLD TUNING
# -------------------------------------------------
elif page == "Threshold Tuning":
    st.title("🎚️ Threshold Tuning untuk Data Imbalanced")

    model_name = st.selectbox("Pilih Model", ["Logistic Regression", "CatBoost"], key="th_model")
    y_proba = y_proba_logreg if model_name == "Logistic Regression" else y_proba_cat

    thr = st.slider(
        "Pilih threshold",
        0.05,
        0.9,
        0.5,
        0.01,
        help="Nilai batas probabilitas untuk memutuskan pasien diklasifikasikan stroke (1) atau tidak (0)."
    )
    acc, sens, spec, f1, auc, cm = compute_metrics(y_test, y_proba, threshold=thr)

    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Accuracy", f"{acc:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_t2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Sensitivity", f"{sens:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_t3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Specificity", f"{spec:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)

    col_t4, col_t5, _ = st.columns([1, 1, 1])
    with col_t4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("F1-score", f"{f1:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_t5:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("AUC", f"{auc:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Confusion Matrix")
    plot_confusion(cm)

    st.markdown(
        """
Threshold kecil akan menaikkan sensitivitas tetapi menurunkan specificity.
Untuk kasus stroke, sensitivitas tinggi sering Kamu utamakan karena salah deteksi pasien berisiko bisa berbahaya.
"""
    )

# -------------------------------------------------
# 6. FEATURE IMPORTANCE (CATBOOST)
# -------------------------------------------------
elif page == "Feature Importance (CatBoost)":
    st.title("⭐ Feature Importance – CatBoost")

    tab_imp, tab_shap = st.tabs(["Global Importance", "SHAP Summary"])

    with tab_imp:
        importances = cat_model.get_feature_importance()
        feat_imp = pd.DataFrame({
            "feature": feature_cols,
            "importance": importances
        }).sort_values("importance", ascending=True)

        fig_imp, ax_imp = plt.subplots(figsize=(5, 3))
        ax_imp.barh(feat_imp["feature"], feat_imp["importance"], color=PRIMARY_COLOR)
        ax_imp.set_xlabel("Importance")
        ax_imp.set_title("CatBoost Feature Importance")
        st.pyplot(fig_imp, use_container_width=False)

        st.markdown(
            """
Fitur dengan nilai importance terbesar paling berpengaruh terhadap prediksi stroke.
Umur, BMI, dan kadar glukosa muncul sebagai faktor risiko yang kuat.
"""
        )

    with tab_shap:
        if not SHAP_AVAILABLE:
            st.warning("Library shap belum terpasang. Jalankan `pip install shap` di environment yang sama.")
        else:
            st.markdown("SHAP summary plot menunjukkan kontribusi rata rata tiap fitur terhadap output model CatBoost.")

            X_sample = X_train.sample(
                n=min(1000, len(X_train)),
                random_state=42
            )

            shap_vals = get_shap_values_global(X_sample)

            fig_shap, ax_shap = plt.subplots(figsize=(6, 4))
            shap.summary_plot(
                shap_vals,
                X_sample,
                max_display=10,
                show=False
            )
            st.pyplot(fig_shap, use_container_width=False)

# -------------------------------------------------
# 7. PREDIKSI PASIEN BARU
# -------------------------------------------------
elif page == "Predict New Patient":
    st.title("🧪 Prediksi Risiko Stroke untuk Pasien Baru")

    input_tab, result_tab = st.tabs(["Input Pasien", "Hasil Prediksi"])

    with input_tab:
        st.subheader("Input Data Pasien")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=50,
                help="Umur pasien dalam tahun."
            )
            avg_glucose_level = st.number_input(
                "Avg Glucose Level",
                min_value=40.0,
                max_value=400.0,
                value=100.0,
                help="Rata-rata kadar glukosa darah. Nilai >140 sering dianggap tinggi."
            )
            bmi = st.number_input(
                "BMI",
                min_value=10.0,
                max_value=60.0,
                value=25.0,
                help="Body Mass Index. Normal 18.5–24.9, overweight 25–29.9, obesitas ≥30."
            )

            gender = st.selectbox("Gender", ["Male", "Female"])
            ever_married = st.selectbox("Ever Married", ["Yes", "No"])
            Residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])

        with col2:
            hypertension = st.selectbox("Hypertension (0=Tidak,1=Ya)", [0, 1])
            heart_disease = st.selectbox("Heart Disease (0=Tidak,1=Ya)", [0, 1])
            work_type = st.selectbox("Work Type", df["work_type"].unique().tolist())
            smoking_status = st.selectbox("Smoking Status", df["smoking_status"].unique().tolist())

            model_name = st.selectbox("Pilih Model", ["Logistic Regression", "CatBoost"], key="pred_model")
            thr_pred = st.slider(
                "Threshold Keputusan",
                0.05,
                0.9,
                0.5,
                0.01,
                help="Jika probabilitas ≥ threshold, pasien diprediksi stroke (1)."
            )

        pred_clicked = st.button("Prediksi")

    with result_tab:
        if not pred_clicked:
            st.info("Masukkan data pasien di tab 'Input Pasien', lalu tekan tombol Prediksi.")
        else:
            input_dict = {
                "age": [age],
                "avg_glucose_level": [avg_glucose_level],
                "bmi": [bmi],
                "gender": [gender],
                "hypertension": [int(hypertension)],
                "heart_disease": [int(heart_disease)],
                "ever_married": [ever_married],
                "work_type": [work_type],
                "Residence_type": [Residence_type],
                "smoking_status": [smoking_status]
            }
            input_df = pd.DataFrame(input_dict)

            if model_name == "Logistic Regression":
                proba = logreg_model.predict_proba(input_df)[:, 1][0]
            else:
                proba = cat_model.predict_proba(input_df)[:, 1][0]

            pred_label = int(proba >= thr_pred)

            st.subheader("Hasil Prediksi")

            col_r1, col_r2 = st.columns(2)
            with col_r1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Probabilitas Stroke", f"{proba:.3f}")
                st.metric("Threshold", f"{thr_pred:.2f}")
                st.markdown("</div>", unsafe_allow_html=True)
            with col_r2:
                if pred_label == 1:
                    st.error("Model memprediksi: RISIKO STROKE (1)")
                else:
                    st.success("Model memprediksi: TIDAK STROKE (0)")

            risk_df = pd.DataFrame({
                "Label": ["Tidak Stroke", "Stroke"],
                "Probabilitas": [1 - proba, proba]
            })
            fig_risk = px.bar(
                risk_df,
                x="Label",
                y="Probabilitas",
                range_y=[0, 1],
                text="Probabilitas",
                title="Visualisasi Probabilitas Risiko"
            )
            fig_risk.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_risk.update_layout(yaxis_title="Probabilitas")
            st.plotly_chart(fig_risk, use_container_width=True)

            st.caption("Probabilitas tinggi menunjukkan risiko yang perlu Kamu waspadai, tetapi ini bukan diagnosis medis.")

            st.markdown("#### Faktor yang paling berkontribusi pada prediksi ini")

            risk_bullets = []

            shap_local_df = None
            if model_name == "CatBoost" and SHAP_AVAILABLE:
                shap_single = get_shap_values_single(input_df)
                shap_local_df = pd.DataFrame({
                    "Fitur": feature_cols,
                    "SHAP value": shap_single
                })
                shap_local_df["abs_val"] = shap_local_df["SHAP value"].abs()
                shap_local_df = shap_local_df.sort_values("abs_val", ascending=False)

                feature_desc = {
                    "age": "Umur yang dimasukkan model.",
                    "avg_glucose_level": "Kadar glukosa darah.",
                    "bmi": "Body Mass Index (berkaitan dengan obesitas).",
                    "hypertension": "Riwayat hipertensi.",
                    "heart_disease": "Riwayat penyakit jantung.",
                    "ever_married": "Status pernah menikah.",
                    "work_type": "Tipe pekerjaan.",
                    "Residence_type": "Tipe tempat tinggal.",
                    "smoking_status": "Status merokok.",
                    "gender": "Jenis kelamin."
                }

                top_rows = shap_local_df.head(3).itertuples()
                for row in top_rows:
                    f = row.Fitur
                    desc = feature_desc.get(f, f"Nilai {f} yang dimasukkan model.")
                    direction = "meningkatkan" if row._2 > 0 else "menurunkan"
                    risk_bullets.append(
                        f"- {desc} saat ini {direction} probabilitas stroke pada pasien ini."
                    )
            else:
                if age >= 60:
                    risk_bullets.append("- Umur ≥ 60 tahun meningkatkan risiko stroke.")
                elif age >= 45:
                    risk_bullets.append("- Umur 45–59 tahun termasuk kelompok risiko menengah.")

                if avg_glucose_level >= 140:
                    risk_bullets.append("- Rata-rata kadar glukosa darah ≥ 140 menunjukkan risiko metabolik.")
                elif avg_glucose_level >= 110:
                    risk_bullets.append("- Rata-rata kadar glukosa 110–139 mendekati batas tinggi.")

                if bmi >= 30:
                    risk_bullets.append("- BMI ≥ 30 termasuk obesitas yang terkait peningkatan risiko stroke.")
                elif bmi >= 25:
                    risk_bullets.append("- BMI 25–29.9 termasuk overweight yang dapat menambah risiko.")

                if int(hypertension) == 1:
                    risk_bullets.append("- Riwayat hipertensi tercatat pada pasien.")
                if int(heart_disease) == 1:
                    risk_bullets.append("- Riwayat penyakit jantung tercatat pada pasien.")

                if smoking_status.lower() in ["smokes", "formerly smoked"]:
                    risk_bullets.append("- Riwayat merokok berkontribusi terhadap risiko stroke.")

            if not risk_bullets:
                risk_bullets.append("- Faktor risiko utama pada input ini relatif rendah, tetapi pemantauan tetap penting.")

            st.markdown("\n".join(risk_bullets))

            if model_name == "CatBoost" and SHAP_AVAILABLE:
                st.markdown("---")
                st.subheader("Kontribusi Fitur untuk Pasien Ini (SHAP)")

                if shap_local_df is None:
                    shap_single = get_shap_values_single(input_df)
                    shap_local_df = pd.DataFrame({
                        "Fitur": feature_cols,
                        "SHAP value": shap_single
                    })
                    shap_local_df["abs_val"] = shap_local_df["SHAP value"].abs()
                    shap_local_df = shap_local_df.sort_values("abs_val", ascending=False)

                fig_local = px.bar(
                    shap_local_df.head(10),
                    x="SHAP value",
                    y="Fitur",
                    orientation="h",
                    title="Top 10 Kontribusi Fitur terhadap Prediksi Pasien Ini",
                    height=400
                )
                fig_local.add_vline(x=0, line_dash="dash", line_color="black")
                fig_local.update_layout(
                    xaxis_title="SHAP value (positif: meningkatkan risiko, negatif: menurunkan risiko)",
                    yaxis_title="Fitur"
                )
                st.plotly_chart(fig_local, use_container_width=True)