import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# Lehe seaded
# -----------------------
st.set_page_config(
    page_title="Rasvumise andmestiku dashboard",
    layout="wide"
)

st.title("📊 Rasvumise andmestiku analüüs")
st.write("Interaktiivne dashboard sünteetilise rasvumise andmestiku uurimiseks.")

# -----------------------
# Andmed
# -----------------------
@st.cache_data
def load_data():
    return pd.read_csv("ObesityDataSet.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error("Faili 'ObesityDataSet.csv' ei leitud. Pane CSV fail samasse kausta, kus asub app.py.")
    st.stop()

# BMI arvutus juhul, kui failis BMI veergu ei ole
if "BMI" not in df.columns:
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)

# -----------------------
# Sidebar filtrid
# -----------------------
st.sidebar.header("Filtrid")

selected_gender = st.sidebar.multiselect(
    "Vali sugu",
    options=sorted(df["Gender"].unique()),
    default=sorted(df["Gender"].unique())
)

selected_obesity = st.sidebar.multiselect(
    "Vali kaalukategooria",
    options=df["NObeyesdad"].unique(),
    default=df["NObeyesdad"].unique()
)

filtered_df = df[
    (df["Gender"].isin(selected_gender)) &
    (df["NObeyesdad"].isin(selected_obesity))
]

if filtered_df.empty:
    st.warning("Valitud filtritega andmeid ei ole.")
    st.stop()

# -----------------------
# Ülevaate kaardid
# -----------------------
st.subheader("📌 Ülevaade")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Ridade arv", len(filtered_df))

with col2:
    st.metric("Tunnuste arv", filtered_df.shape[1])

with col3:
    st.metric("Parim mudel", "Random Forest")

with col4:
    st.metric("Mudeli täpsus", "82.5%")

# -----------------------
# Andmestik
# -----------------------
st.subheader("📄 Andmestiku eelvaade")
st.dataframe(filtered_df.head())

# -----------------------
# Kaalukategooriate jaotus
# -----------------------
st.subheader("⚖️ Kaalukategooriate jaotus")

fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(
    data=filtered_df,
    x="NObeyesdad",
    ax=ax
)
ax.set_xlabel("Kaalukategooria")
ax.set_ylabel("Arv")
plt.xticks(rotation=30, ha="right")
st.pyplot(fig)

# -----------------------
# Arvulise tunnuse valik
# -----------------------
st.subheader("📈 Arvulise tunnuse ja kaalukategooria seos")

numeric_options = ["Age", "Height", "Weight", "BMI", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
numeric_options = [col for col in numeric_options if col in filtered_df.columns]

selected_numeric = st.selectbox(
    "Vali arvuline tunnus",
    options=numeric_options
)

fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(
    data=filtered_df,
    x="NObeyesdad",
    y=selected_numeric,
    ax=ax
)
ax.set_xlabel("Kaalukategooria")
ax.set_ylabel(selected_numeric)
plt.xticks(rotation=30, ha="right")
st.pyplot(fig)

# -----------------------
# Kategoorilise tunnuse valik
# -----------------------
st.subheader("📊 Kategoorilise tunnuse ja kaalukategooria seos")

cat_options = [
    "Gender",
    "family_history_with_overweight",
    "FAVC",
    "CAEC",
    "SMOKE",
    "SCC",
    "CALC",
    "MTRANS"
]
cat_options = [col for col in cat_options if col in filtered_df.columns]

selected_cat = st.selectbox(
    "Vali kategooriline tunnus",
    options=cat_options
)

fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(
    data=filtered_df,
    x=selected_cat,
    hue="NObeyesdad",
    ax=ax
)
ax.set_xlabel(selected_cat)
ax.set_ylabel("Arv")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Kaalukategooria", bbox_to_anchor=(1.05, 1), loc="upper left")
st.pyplot(fig)

# -----------------------
# BMI jaotus
# -----------------------
st.subheader("📉 BMI jaotus")

fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(
    filtered_df["BMI"],
    kde=True,
    ax=ax
)
ax.set_xlabel("BMI")
ax.set_ylabel("Arv")
st.pyplot(fig)

# -----------------------
# Mudelite võrdlus
# -----------------------
st.subheader("🤖 Masinõppe mudelite võrdlus")

model_results = pd.DataFrame({
    "Mudel": [
        "Mitmene regressioon (R²)",
        "Otsustuspuu",
        "KNN",
        "Random Forest"
    ],
    "Tulemus": [
        0.558,
        0.644,
        0.787,
        0.825
    ]
})

st.dataframe(model_results)

fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(
    data=model_results,
    x="Mudel",
    y="Tulemus",
    ax=ax
)
ax.set_ylim(0, 1)
ax.set_ylabel("Tulemus")
plt.xticks(rotation=25, ha="right")
st.pyplot(fig)

# -----------------------
# Feature importance
# -----------------------
st.subheader("🌲 Random Forest olulisemad tunnused")

importance_df = pd.DataFrame({
    "Tunnus": [
        "Age",
        "FCVC",
        "FAF",
        "NCP",
        "CH2O",
        "TUE"
    ],
    "Olulisus": [
        0.146,
        0.129,
        0.087,
        0.086,
        0.083,
        0.080
    ]
})

fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(
    data=importance_df,
    x="Olulisus",
    y="Tunnus",
    ax=ax
)
st.pyplot(fig)

st.success(
    "Kõige paremini töötas Random Forest mudel, mis saavutas ligikaudu 82.5% täpsuse. "
    "Tulemused näitavad, et ka ilma kehakaalu ja pikkust kasutamata on rasvumise klassi võimalik "
    "elustiili- ja tervisekäitumise tunnuste põhjal mõõduka kuni hea täpsusega ennustada."
)
