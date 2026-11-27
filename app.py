import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Prediksi Dropout Mahasiswa", page_icon="🎓", layout="wide")

WARNA = {"Dropout": "#EF4444", "Enrolled": "#F59E0B", "Graduate": "#10B981"}
PRIMER = "#4F46E5"

# ---------------------------------------------------------------- STYLE
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family: 'Inter', sans-serif !important;}

.stApp {background: #F6F8FC;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
footer, #MainMenu {visibility: hidden;}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #EEF2FF 0%, #E0E7FF 100%);
    border-right: 1px solid #DDE3F5;
}
[data-testid="stSidebarNav"] a {border-radius: 10px; margin: 2px 0; padding: 6px 10px;}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: #fff; box-shadow: 0 2px 8px rgba(79,70,229,.15); font-weight: 600;
}

/* Hero */
.hero {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #EC4899 100%);
    border-radius: 24px; padding: 38px 40px; color: #fff; margin-bottom: 26px;
    box-shadow: 0 12px 32px rgba(79,70,229,.28); position: relative; overflow: hidden;
}
.hero::after {content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px;
    background: rgba(255,255,255,.12); border-radius: 50%;}
.hero h1 {margin:0; font-size: 2.1rem; font-weight: 800; color:#fff; line-height:1.2;}
.hero p {margin:10px 0 0 0; font-size: 1.02rem; opacity:.92; max-width: 720px;}
.badge {display:inline-block; background: rgba(255,255,255,.2); padding: 4px 12px;
    border-radius: 999px; font-size:.78rem; font-weight:600; margin-bottom:12px;}

/* Page header (non-home) */
.phead {margin-bottom: 18px;}
.phead h1 {font-size: 1.9rem; font-weight: 800; margin:0; color:#1E1B4B;}
.phead p {color:#64748B; margin:4px 0 0 0;}

/* Cards */
.kartu {background:#fff; padding:22px; border-radius:18px; border:1px solid #E8ECF4;
    box-shadow:0 2px 10px rgba(15,23,42,.05); height:100%; transition:.2s;}
.kartu:hover {transform: translateY(-3px); box-shadow:0 10px 24px rgba(79,70,229,.12);}
.kartu .ikon {font-size:1.7rem; margin-bottom:8px;}
.kartu h4 {margin:0 0 6px 0; font-size:1.02rem; color:#1E1B4B;}
.kartu p {margin:0; color:#64748B; font-size:.9rem;}
.seksi {font-size:1.2rem; font-weight:700; color:#1E1B4B; margin: 26px 0 12px 0;}
.anggota {display:flex; align-items:center; gap:12px; background:#fff; padding:14px 18px;
    border-radius:14px; border:1px solid #E8ECF4; margin-bottom:10px;}
.avatar {width:42px; height:42px; border-radius:50%; background:linear-gradient(135deg,#4F46E5,#EC4899);
    color:#fff; display:flex; align-items:center; justify-content:center; font-weight:700;}
.anggota b {color:#1E1B4B;} .anggota span {color:#64748B; font-size:.85rem;}

/* Metric */
[data-testid="stMetric"] {background:#fff; padding:16px 20px; border-radius:16px;
    border:1px solid #E8ECF4; box-shadow:0 2px 10px rgba(15,23,42,.05);}
[data-testid="stMetricLabel"] {color:#64748B; font-weight:500;}
[data-testid="stMetricValue"] {color:#4F46E5; font-weight:800;}

/* Tabs, button, dataframe */
.stTabs [data-baseweb="tab-list"] {gap:6px;}
.stTabs [data-baseweb="tab"] {background:#fff; border-radius:10px 10px 0 0; padding:8px 18px;}
.stTabs [aria-selected="true"] {color:#4F46E5; font-weight:700;}
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"]>button {
    border-radius: 12px; font-weight: 600; padding: 8px 22px;}
[data-testid="stDataFrame"] {border-radius: 14px; overflow: hidden; border:1px solid #E8ECF4;}
[data-testid="stForm"] {background:#fff; border-radius:18px; border:1px solid #E8ECF4; padding:20px;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- HELPER UI
def hero(judul, sub, badge="Tugas Machine Learning"):
    st.markdown(f'<div class="hero"><div class="badge">{badge}</div><h1>{judul}</h1><p>{sub}</p></div>',
                unsafe_allow_html=True)

def header(judul, sub=""):
    st.markdown(f'<div class="phead"><h1>{judul}</h1><p>{sub}</p></div>', unsafe_allow_html=True)

def seksi(teks):
    st.markdown(f'<div class="seksi">{teks}</div>', unsafe_allow_html=True)

def kartu(ikon, judul, isi):
    return f'<div class="kartu"><div class="ikon">{ikon}</div><h4>{judul}</h4><p>{isi}</p></div>'

def tema(fig, h=380):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Inter"), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.12, x=0))
    return fig

def tampil(fig, h=380):
    st.plotly_chart(tema(fig, h), use_container_width=True)

# ---------------------------------------------------------------- DATA & MODEL
@st.cache_data
def load_data():
    return pd.read_csv("dataset.csv", encoding="utf-8-sig")

@st.cache_data
def siapkan_data():
    df = load_data()
    le = LabelEncoder()
    y = le.fit_transform(df["Target"])
    X = df.drop(columns="Target")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    return X, y, X_tr, X_te, y_tr, y_te, scaler, le

@st.cache_resource
def latih_model():
    X, y, X_tr, X_te, y_tr, y_te, scaler, le = siapkan_data()
    Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)

    base = RandomForestClassifier(n_estimators=100, random_state=42,
                                  class_weight="balanced").fit(Xs_tr, y_tr)
    acc_base = accuracy_score(y_te, base.predict(Xs_te))

    pca = PCA(n_components=0.95, random_state=42).fit(Xs_tr)
    rf_pca = RandomForestClassifier(n_estimators=100, random_state=42,
                                    class_weight="balanced").fit(pca.transform(Xs_tr), y_tr)
    acc_pca = accuracy_score(y_te, rf_pca.predict(pca.transform(Xs_te)))

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {"n_estimators": [100, 200], "max_depth": [None, 15],
         "min_samples_split": [2, 5], "min_samples_leaf": [1, 2]},
        cv=3, scoring="f1_macro", n_jobs=1).fit(X_tr, y_tr)
    best = grid.best_estimator_
    pred = best.predict(X_te)

    return dict(
        acc_base=acc_base, acc_pca=acc_pca, n_pca=pca.n_components_,
        acc_best=accuracy_score(y_te, pred), best=best, best_params=grid.best_params_,
        cv_score=grid.best_score_, pred=pred,
        laporan=pd.DataFrame(classification_report(
            y_te, pred, target_names=le.classes_, output_dict=True)).T.round(3),
        cm=confusion_matrix(y_te, pred),
        imp=pd.Series(best.feature_importances_, index=X.columns).sort_values(ascending=False),
    )

# ---------------------------------------------------------------- HALAMAN
def beranda():
    hero("Prediksi Dropout & Keberhasilan Akademik Mahasiswa",
         "Dashboard interaktif berbasis machine learning untuk mendeteksi mahasiswa berisiko "
         "dropout lebih awal, dari eksplorasi data sampai prediksi massal.")

    seksi("📌 Tentang Proyek")
    st.write("Proyek ini memprediksi apakah seorang mahasiswa akan **Dropout**, masih **Enrolled**, "
             "atau **Graduate** berdasarkan data demografi, sosial-ekonomi, dan performa akademik "
             "semester 1 dan 2. Hasilnya diharapkan bisa membantu kampus melakukan intervensi lebih cepat.")

    seksi("🧭 Alur Website")
    c = st.columns(4)
    alur = [("🔍", "1. Pengantar", "Tentang dataset dan eksplorasi data (EDA)."),
            ("⚙️", "2. Pengolahan", "Preprocessing dan reduksi dimensi dengan PCA."),
            ("🤖", "3. Modelling", "Pelatihan, optimasi, dan evaluasi model."),
            ("🚀", "4. Penerapan", "Prediksi satu mahasiswa, prediksi massal, dan kesimpulan.")]
    for col, (i, j, d) in zip(c, alur):
        col.markdown(kartu(i, j, d), unsafe_allow_html=True)

    seksi("🏆 Hasil Utama")
    m = latih_model()
    c = st.columns(4)
    c[0].metric("Jumlah Data", f"{len(load_data()):,}")
    c[1].metric("Akurasi Baseline", f"{m['acc_base']*100:.2f}%")
    c[2].metric("Akurasi Setelah Optimasi", f"{m['acc_best']*100:.2f}%",
                f"{(m['acc_best']-m['acc_base'])*100:+.2f}%")
    c[3].metric("Komponen PCA (95%)", m["n_pca"])

    seksi("👥 Anggota Kelompok")
    c = st.columns(3)
    for col, (n, nim) in zip(c, [("Giovani Pratama", "241011400521"),
                                 ("Rafi Abdul Hafiz", "241011401726"),
                                 ("Radja Amarullah", "241011401772")]):
        col.markdown(f'<div class="anggota"><div class="avatar">{n[0]}</div>'
                     f'<div><b>{n}</b><br><span>{nim}</span></div></div>', unsafe_allow_html=True)


def tentang_dataset():
    df = load_data()
    header("Tentang Dataset", "Mengenal data yang dipakai dalam proyek ini")

    c = st.columns(3)
    c[0].markdown(kartu("📖", "Latar Belakang",
        "Angka dropout di perguruan tinggi berdampak pada institusi, mahasiswa, dan keluarganya. "
        "Dataset berisi data mahasiswa dari berbagai program studi."), unsafe_allow_html=True)
    c[1].markdown(kartu("⚠️", "Masalah",
        "Kampus sulit mengetahui sejak dini mahasiswa mana yang berisiko putus kuliah, "
        "sehingga intervensi sering terlambat."), unsafe_allow_html=True)
    c[2].markdown(kartu("🎯", "Tujuan",
        "Membangun model yang mengklasifikasikan status mahasiswa (Dropout, Enrolled, Graduate) "
        "dengan akurat dan menyajikannya dalam website."), unsafe_allow_html=True)

    st.write("")
    t1, t2, t3 = st.tabs(["🧬 Struktur Fitur", "🗂️ Data Mentah", "📊 Distribusi Diagnosis"])

    with t1:
        info = pd.DataFrame({"Tipe Data": df.dtypes.astype(str),
                             "Nilai Unik": df.nunique(), "Missing": df.isna().sum()})
        info.index.name = "Fitur"
        st.dataframe(info, use_container_width=True, height=380)
        st.download_button("⬇️ Download struktur fitur (CSV)",
                           info.reset_index().to_csv(index=False).encode("utf-8-sig"),
                           "struktur_fitur.csv", "text/csv", key="dl_struktur")

    with t2:
        st.dataframe(df.head(50), use_container_width=True, height=380)
        st.caption(f"Menampilkan 50 baris pertama dari {df.shape[0]:,} baris × {df.shape[1]} kolom")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download dataset lengkap (CSV)",
                           df.to_csv(index=False).encode("utf-8-sig"),
                           "dataset_dropout_mahasiswa.csv", "text/csv", key="dl_full")
        d2.download_button("⬇️ Download 50 baris pertama (CSV)",
                           df.head(50).to_csv(index=False).encode("utf-8-sig"),
                           "dataset_sampel_50.csv", "text/csv", key="dl_sample")

    with t3:
        dist = df["Target"].value_counts().reset_index()
        dist.columns = ["Target", "Jumlah"]
        dist["Persen (%)"] = (dist["Jumlah"] / dist["Jumlah"].sum() * 100).round(2)

        fig_pie = tema(px.pie(dist, names="Target", values="Jumlah", hole=.55,
                              color="Target", color_discrete_map=WARNA), 380)
        fig_bar = tema(px.bar(dist, x="Target", y="Jumlah", color="Target", text="Jumlah",
                              color_discrete_map=WARNA), 380)
        c1, c2 = st.columns(2)
        c1.plotly_chart(fig_pie, use_container_width=True)
        c2.plotly_chart(fig_bar, use_container_width=True)

        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download tabel distribusi (CSV)",
                           dist.to_csv(index=False).encode("utf-8-sig"),
                           "distribusi_diagnosis.csv", "text/csv", key="dl_dist")
        d2.download_button("⬇️ Download grafik (HTML interaktif)",
                           fig_bar.to_html(include_plotlyjs="cdn").encode(),
                           "grafik_distribusi.html", "text/html", key="dl_grafik")


def eda():
    df = load_data()
    header("Eksplorasi Data (EDA)", "Pola dan hubungan antar fitur")

    t1, t2, t3, t4 = st.tabs(["📋 Statistik", "📈 Distribusi", "🧩 Fitur vs Status", "🔗 Korelasi"])
    with t1:
        st.dataframe(df.describe().T, use_container_width=True, height=420)
    with t2:
        num = df.select_dtypes("number").columns.tolist()
        fitur = st.selectbox("Pilih fitur numerik", num, index=num.index("Age at enrollment"))
        tampil(px.histogram(df, x=fitur, color="Target", barmode="overlay", opacity=.65,
                            color_discrete_map=WARNA, marginal="box"), 460)
    with t3:
        kat = st.selectbox("Pilih fitur kategorikal",
                           ["Gender", "Scholarship holder", "Debtor", "Tuition fees up to date",
                            "Daytime/evening attendance", "Displaced"])
        ct = (pd.crosstab(df[kat], df["Target"], normalize="index") * 100).round(1).reset_index()
        ct = ct.melt(id_vars=kat, var_name="Target", value_name="Persen")
        ct[kat] = ct[kat].astype(str)
        tampil(px.bar(ct, x=kat, y="Persen", color="Target", barmode="group", text="Persen",
                      color_discrete_map=WARNA), 420)
    with t4:
        d2 = df.copy()
        d2["Target"] = LabelEncoder().fit_transform(d2["Target"])
        kor = d2.corr()["Target"].drop("Target").sort_values()
        top = pd.concat([kor.head(8), kor.tail(8)]).reset_index()
        top.columns = ["Fitur", "Korelasi"]
        top["Arah"] = np.where(top["Korelasi"] >= 0, "Positif", "Negatif")
        tampil(px.bar(top, x="Korelasi", y="Fitur", orientation="h", color="Arah",
                      color_discrete_map={"Positif": "#10B981", "Negatif": "#EF4444"}), 520)


def preprocessing():
    X, y, X_tr, X_te, y_tr, y_te, scaler, le = siapkan_data()
    header("Preprocessing", "Menyiapkan data sebelum dilatih")

    seksi("1️⃣ Pengecekan Data")
    c = st.columns(3)
    c[0].metric("Missing Value", int(load_data().isna().sum().sum()))
    c[1].metric("Data Duplikat", int(load_data().duplicated().sum()))
    c[2].metric("Jumlah Fitur", X.shape[1])

    c1, c2 = st.columns(2)
    with c1:
        seksi("2️⃣ Encoding Target")
        st.dataframe(pd.DataFrame({"Label": le.classes_, "Kode": range(len(le.classes_))}),
                     hide_index=True, use_container_width=True)
    with c2:
        seksi("3️⃣ Split Data (80:20, stratified)")
        a, b = st.columns(2)
        a.metric("Data Latih", len(X_tr))
        b.metric("Data Uji", len(X_te))

    seksi("4️⃣ Standarisasi (StandardScaler)")
    st.write("Fitur distandarisasi (rata-rata 0, standar deviasi 1) memakai data latih saja "
             "supaya tidak terjadi data leakage.")
    st.dataframe(pd.DataFrame(scaler.transform(X_tr)[:5], columns=X.columns).round(3),
                 use_container_width=True)

    seksi("5️⃣ Penanganan Ketidakseimbangan Kelas")
    st.write("Kelas tidak seimbang, jadi model memakai `class_weight='balanced'`.")
    dist = pd.Series(le.inverse_transform(y_tr)).value_counts().reset_index()
    dist.columns = ["Target", "Jumlah"]
    tampil(px.bar(dist, x="Target", y="Jumlah", color="Target", text="Jumlah",
                  color_discrete_map=WARNA), 320)


def pca_page():
    X, y, X_tr, X_te, y_tr, y_te, scaler, le = siapkan_data()
    header("Reduksi Dimensi (PCA)", "Meringkas fitur tanpa kehilangan banyak informasi")
    Xs = scaler.transform(X_tr)
    pca = PCA().fit(Xs)
    kum = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.argmax(kum >= 0.95) + 1)

    c = st.columns(3)
    c[0].metric("Fitur Asli", X.shape[1])
    c[1].metric("Komponen (95% varians)", n95)
    c[2].metric("Pengurangan", f"{(1 - n95 / X.shape[1]) * 100:.0f}%")

    t1, t2 = st.tabs(["📉 Explained Variance", "🔵 Visualisasi 2D"])
    with t1:
        fig = go.Figure(go.Scatter(x=list(range(1, len(kum) + 1)), y=kum, mode="lines+markers",
                                   line=dict(color=PRIMER, width=3), name="Varians kumulatif"))
        fig.add_hline(y=.95, line_dash="dash", line_color="#EF4444", annotation_text="95%")
        fig.add_vline(x=n95, line_dash="dash", line_color="#10B981",
                      annotation_text=f"{n95} komponen")
        fig.update_layout(xaxis_title="Jumlah Komponen", yaxis_title="Varians Kumulatif")
        tampil(fig, 420)
    with t2:
        p2 = PCA(n_components=2).fit_transform(Xs)
        dfp = pd.DataFrame({"PC1": p2[:, 0], "PC2": p2[:, 1], "Target": le.inverse_transform(y_tr)})
        tampil(px.scatter(dfp, x="PC1", y="PC2", color="Target", opacity=.6,
                          color_discrete_map=WARNA), 480)


def modelling():
    header("Modelling & Evaluasi", "Perbandingan model, optimasi, dan performa akhir")
    with st.spinner("Melatih model (pertama kali agak lama)..."):
        m = latih_model()
    _, _, _, _, _, _, _, le = siapkan_data()

    seksi("⚖️ Perbandingan Model")
    hasil = pd.DataFrame({
        "Model": ["RF Baseline", f"RF + PCA ({m['n_pca']})", "RF + GridSearchCV"],
        "Akurasi": [m["acc_base"] * 100, m["acc_pca"] * 100, m["acc_best"] * 100]}).round(2)
    fig = px.bar(hasil, x="Model", y="Akurasi", text="Akurasi", color="Model",
                 color_discrete_sequence=["#94A3B8", "#A78BFA", PRIMER])
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(showlegend=False, yaxis_range=[0, 100])
    tampil(fig, 340)

    seksi("🛠️ Teknik Optimasi")
    c1, c2 = st.columns([2, 1])
    c1.write("Hyperparameter dioptimasi dengan **GridSearchCV** (3-fold CV, metrik F1-macro) "
             "pada `n_estimators`, `max_depth`, `min_samples_split`, dan `min_samples_leaf`.")
    c1.json(m["best_params"])
    c2.metric("Skor CV terbaik (F1-macro)", f"{m['cv_score']:.4f}")

    seksi("📊 Evaluasi Model Terbaik")
    t1, t2, t3 = st.tabs(["Classification Report", "Confusion Matrix", "Fitur Terpenting"])
    with t1:
        st.dataframe(m["laporan"], use_container_width=True)
    with t2:
        fig = px.imshow(m["cm"], text_auto=True, x=le.classes_, y=le.classes_,
                        color_continuous_scale="Purples",
                        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"))
        tampil(fig, 440)
    with t3:
        imp = m["imp"].head(10).sort_values().reset_index()
        imp.columns = ["Fitur", "Importance"]
        tampil(px.bar(imp, x="Importance", y="Fitur", orientation="h",
                      color="Importance", color_continuous_scale="Purples"), 460)


def prediksi_satu():
    df = load_data()
    X = df.drop(columns="Target")
    m = latih_model()
    _, _, _, _, _, _, _, le = siapkan_data()
    header("Prediksi Satu Mahasiswa", "Isi data utama, fitur lain diisi nilai tengah dataset")

    default = X.median().to_dict()
    yn = lambda v: "Tidak" if v == 0 else "Ya"
    with st.form("form_satu"):
        c1, c2, c3 = st.columns(3)
        course = c1.selectbox("Program Studi (kode Course)", sorted(X["Course"].unique()))
        umur = c1.number_input("Usia saat mendaftar", 16, 70, 20)
        gender = c1.selectbox("Gender", [0, 1], format_func=lambda v: "Perempuan" if v == 0 else "Laki-laki")
        en2 = c1.number_input("MK diambil Sem 2", 0, 30, 6)
        beasiswa = c2.selectbox("Penerima Beasiswa", [0, 1], format_func=yn)
        debtor = c2.selectbox("Punya Tunggakan", [0, 1], format_func=yn)
        spp = c2.selectbox("SPP Lunas", [0, 1], index=1, format_func=yn)
        ap2 = c2.number_input("MK lulus Sem 2", 0, 30, 5)
        en1 = c3.number_input("MK diambil Sem 1", 0, 30, 6)
        ap1 = c3.number_input("MK lulus Sem 1", 0, 30, 5)
        gr1 = c3.number_input("Rata-rata nilai Sem 1", 0.0, 20.0, 12.0)
        gr2 = c3.number_input("Rata-rata nilai Sem 2", 0.0, 20.0, 12.0)
        kirim = st.form_submit_button("🔮 Prediksi", type="primary")

    if kirim:
        d = default.copy()
        d.update({"Course": course, "Age at enrollment": umur, "Gender": gender,
                  "Scholarship holder": beasiswa, "Debtor": debtor,
                  "Tuition fees up to date": spp,
                  "Curricular units 1st sem (enrolled)": en1,
                  "Curricular units 1st sem (approved)": ap1,
                  "Curricular units 1st sem (grade)": gr1,
                  "Curricular units 2nd sem (enrolled)": en2,
                  "Curricular units 2nd sem (approved)": ap2,
                  "Curricular units 2nd sem (grade)": gr2})
        row = pd.DataFrame([d])[X.columns]
        proba = m["best"].predict_proba(row)[0]
        hasil = le.classes_[proba.argmax()]
        emoji = {"Dropout": "🔴", "Enrolled": "🟡", "Graduate": "🟢"}[hasil]
        c1, c2 = st.columns([1, 2])
        c1.metric("Hasil Prediksi", f"{emoji} {hasil}", f"keyakinan {proba.max()*100:.1f}%", delta_color="off")
        dfp = pd.DataFrame({"Status": le.classes_, "Probabilitas": proba * 100})
        fig = px.bar(dfp, x="Probabilitas", y="Status", orientation="h", color="Status",
                     color_discrete_map=WARNA, text="Probabilitas")
        fig.update_traces(texttemplate="%{text:.1f}%")
        fig.update_layout(showlegend=False, xaxis_range=[0, 100])
        with c2:
            tampil(fig, 240)


def prediksi_massal():
    X = load_data().drop(columns="Target")
    m = latih_model()
    _, _, _, _, _, _, _, le = siapkan_data()
    header("Prediksi Massal (CSV)", "Upload banyak data mahasiswa sekaligus")

    st.info("Kolom CSV harus sama seperti dataset (kolom `Target` boleh ada atau tidak).")
    st.download_button("⬇️ Download template CSV", X.head(5).to_csv(index=False).encode(),
                       "template.csv", "text/csv")
    file = st.file_uploader("Upload CSV", type="csv")
    if file:
        data = pd.read_csv(file, encoding="utf-8-sig")
        data = data.drop(columns=[c for c in ["Target"] if c in data.columns])
        kurang = set(X.columns) - set(data.columns)
        if kurang:
            st.error(f"Kolom berikut belum ada: {', '.join(sorted(kurang))}")
            return
        data = data[X.columns]
        out = data.copy()
        out["Prediksi"] = le.inverse_transform(m["best"].predict(data))
        st.success(f"{len(out)} data berhasil diprediksi.")
        c = st.columns(3)
        for col, k in zip(c, ["Dropout", "Enrolled", "Graduate"]):
            col.metric(k, int((out["Prediksi"] == k).sum()))
        dist = out["Prediksi"].value_counts().reset_index()
        dist.columns = ["Prediksi", "Jumlah"]
        tampil(px.pie(dist, names="Prediksi", values="Jumlah", hole=.55,
                      color="Prediksi", color_discrete_map=WARNA), 340)
        st.dataframe(out, use_container_width=True, height=360)
        st.download_button("⬇️ Download hasil", out.to_csv(index=False).encode(),
                           "hasil_prediksi.csv", "text/csv")


def kesimpulan():
    m = latih_model()
    header("Kesimpulan & Saran", "Ringkasan temuan dan langkah selanjutnya")
    c = st.columns(2)
    c[0].markdown(kartu("✅", "Kesimpulan",
        f"Random Forest hasil optimasi GridSearchCV mencapai akurasi <b>{m['acc_best']*100:.2f}%</b> "
        f"pada data uji, dibanding baseline <b>{m['acc_base']*100:.2f}%</b>. PCA mengurangi fitur "
        f"menjadi {m['n_pca']} komponen dengan akurasi <b>{m['acc_pca']*100:.2f}%</b>. Fitur paling "
        f"berpengaruh: {', '.join(m['imp'].head(3).index)}."), unsafe_allow_html=True)
    c[1].markdown(kartu("💡", "Saran",
        "Coba model lain seperti XGBoost atau Gradient Boosting, tambahkan resampling (SMOTE) "
        "untuk kelas minoritas, lakukan feature engineering, dan gunakan data periode yang lebih "
        "baru agar model makin akurat."), unsafe_allow_html=True)


# ---------------------------------------------------------------- NAVIGASI
pg = st.navigation({
    "Pengantar": [
        st.Page(beranda, title="Beranda", icon=":material/home:", default=True),
        st.Page(tentang_dataset, title="Tentang Dataset", icon=":material/database:"),
        st.Page(eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page(preprocessing, title="Preprocessing", icon=":material/tune:"),
        st.Page(pca_page, title="Reduksi Dimensi (PCA)", icon=":material/workspaces:"),
        st.Page(modelling, title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page(prediksi_satu, title="Prediksi Satu Mahasiswa", icon=":material/person_search:"),
        st.Page(prediksi_massal, title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page(kesimpulan, title="Kesimpulan & Saran", icon=":material/check_circle:"),
    ],
})
st.sidebar.divider()
st.sidebar.caption("Tugas Machine Learning - Kelompok 6\n\nTeknik Informatika, Universitas Pamulang")
pg.run()
