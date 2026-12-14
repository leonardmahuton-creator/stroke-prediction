# Prédiction du risque d'AVC (Stroke Prediction)

Projet de Machine Learning de bout en bout : à partir de données médicales de patients, prédire le risque d'accident vasculaire cérébral (AVC). Le projet couvre tout le cycle de la donnée brute jusqu'à une application web fonctionnelle.

## 🎯 Objectif

Construire un modèle de **classification binaire** capable d'estimer le risque d'AVC d'un patient à partir de ses caractéristiques (âge, hypertension, maladie cardiaque, taux de glucose, IMC, etc.).

## 📊 Les données

- **Source** : Stroke Prediction Dataset (Kaggle)
- **Taille** : 5 110 patients, 11 variables + la cible `stroke`
- **Particularité** : classes très déséquilibrées (environ 5 % de cas d'AVC)

## Démarche (les 6 étapes)

1. **Compréhension des données** : exploration, identification de la cible et du déséquilibre.
2. **Nettoyage & EDA** : traitement des valeurs manquantes (`bmi` imputé par la médiane), analyse des facteurs de risque.
3. **Preprocessing & Feature Engineering** : encodage des variables catégorielles, séparation train/test avec stratification.
4. **Modélisation** : régression logistique et random forest.
5. **Évaluation & Optimisation** : au-delà de l'accuracy (trompeuse ici), focus sur le **recall** de la classe rare.
6. **Déploiement** : sauvegarde du modèle et application web avec Streamlit.

## Résultats clés

- Les principaux facteurs de risque identifiés : **âge, maladie cardiaque, hypertension**.
- L'**accuracy seule est trompeuse** (95 %) à cause du déséquilibre : un modèle naïf la obtient sans rien détecter.
- Avec `class_weight='balanced'`, le **recall des AVC passe de 2 % à 80 %** : le modèle détecte enfin les vrais cas à risque.
- **Modèle retenu** : régression logistique équilibrée, la plus adaptée à un objectif de dépistage médical.

## Technologies utilisées

- **Python** (Pandas, NumPy, Scikit-learn)
- **Matplotlib / Seaborn** pour la visualisation
- **Streamlit** pour l'application web
- **Jupyter Lab** pour l'analyse

## Lancer le projet

```
pip install -r requirements.txt
streamlit run app.py
```

## Auteur

**DOSSOU Mahuton Léonard Janvier** Chef Projet Digital en Reconversion en Data Science.