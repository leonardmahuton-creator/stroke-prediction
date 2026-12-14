import streamlit as st
import pandas as pd
import joblib

# Charger le modèle sauvegardé
modele = joblib.load("modele_stroke.pkl")

# Titre de l'application
st.title("🧠 Prédiction du risque d'AVC")
st.write("Entrez les informations du patient pour estimer son risque.")

# --- Informations du patient ---
age = st.slider("Âge", 0, 100, 50)
hypertension = st.selectbox("Hypertension ?", ["Non", "Oui"])
heart_disease = st.selectbox("Maladie cardiaque ?", ["Non", "Oui"])
avg_glucose_level = st.number_input("Taux de glucose moyen", 50.0, 300.0, 100.0)
bmi = st.number_input("IMC (BMI)", 10.0, 60.0, 25.0) 

# --- Préparer les données dans le bon format ---
# On récupère la liste exacte des colonnes attendues par le modèle
colonnes = modele.feature_names_in_

# On crée une ligne remplie de 0
donnees = pd.DataFrame([[0] * len(colonnes)], columns=colonnes)

# On remplit les champs renseignés par l'utilisateur
donnees["age"] = age
donnees["hypertension"] = 1 if hypertension == "Oui" else 0
donnees["heart_disease"] = 1 if heart_disease == "Oui" else 0
donnees["avg_glucose_level"] = avg_glucose_level
donnees["bmi"] = bmi

# --- Bouton de prédiction ---
if st.button("Prédire le risque"):
    prediction = modele.predict(donnees)[0]
    proba = modele.predict_proba(donnees)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Risque élevé d'AVC (probabilité : {proba:.0%})")
    else:
        st.success(f"✅ Risque faible d'AVC (probabilité : {proba:.0%})")