import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. إعداد واجهة التطبيق
st.set_page_config(page_title="Prédiction Immobilière IA", layout="centered")
st.title("🏠 Estimation des Prix Immobiliers par Réseau de Neurones")
st.write("Projet 7 (G7) - Filière CDL | Modèle : Perceptron Multicouche (MLP)")

# 2. تحميل البيانات وتقسيمها
@st.cache_resource
def entrainer_modele():
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # توحيد المقاييس (Normalisation)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # بناء وتدريب الشبكة العصبية (NN Standard)
    modele = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu', max_iter=300, random_state=42)
    modele.fit(X_train_scaled, y_train)

    # تقييم دقة الموديل
    predictions = modele.predict(X_test_scaled)
    erreur = mean_absolute_error(y_test, predictions) * 100000
    score = r2_score(y_test, predictions)

    return modele, scaler, X, erreur, score

modele, scaler, X_df, erreur, score = entrainer_modele()

# عرض دقة الموديل في الواجهة
st.info(f"📊 Performance du modèle — Score R² : *{score:.2f}* | Erreur moyenne : *{erreur:,.0f} $*")

# عرض عينة من البيانات (لأخذ Screenshot للتقرير)
with st.expander("📋 Voir un aperçu des données (California Housing Dataset)"):
    st.dataframe(X_df.head())

# 3. واجهة إدخال معطيات المنزل
st.subheader("Entrez les caractéristiques du bien :")
col1, col2 = st.columns(2)

with col1:
    med_inc = st.slider("Revenu médian du quartier (en 10k$)", 0.5, 15.0, 3.8)
    house_age = st.slider("Âge médian de la maison (ans)", 1, 52, 28)
    ave_rooms = st.slider("Nombre moyen de pièces", 1.0, 10.0, 5.4)
    ave_bedrms = st.slider("Nombre moyen de chambres", 0.5, 5.0, 1.1)

with col2:
    population = st.number_input("Population du quartier", 100, 10000, 1400)
    ave_occup = st.slider("Occupants moyens par logement", 1.0, 6.0, 3.0)
    latitude = st.slider("Latitude (Position Nord-Sud)", 32.5, 42.0, 35.6)
    longitude = st.slider("Longitude (Position Est-Ouest)", -124.3, -114.3, -119.5)

# 4. زر التوقع
if st.button("Estimer le prix du bien 💰"):
    entree = pd.DataFrame([[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, latitude, longitude]], columns=X_df.columns)
    entree_scaled = scaler.transform(entree)
    prix_estime = modele.predict(entree_scaled)[0] * 100000
    st.success(f"💎 Prix estimé par le Réseau de Neurones : *{prix_estime:,.2f} $*")