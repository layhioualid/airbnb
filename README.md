# Nuitée

Application Streamlit pour estimer le prix affiché par nuit d’un logement Airbnb à Bordeaux, Lyon, Paris ou au Pays Basque. Le projet compare six modèles de régression à partir de 16 collectes locales publiées par [Inside Airbnb](https://insideairbnb.com/fr/get-the-data/).

## Installation sous Windows

Depuis la racine du dépôt, avec Python 3.13 et curl.exe disponibles dans PowerShell, exécuter les commandes suivantes.

```powershell
python -m venv .venv
$env:Path = "$PWD\.venv\Scripts;$env:Path"
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python sources/recuperer.py
.venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/01_pretraitement.ipynb notebooks/03_feature_engineering.ipynb
.venv/Scripts/python -m streamlit run app.py --server.port 8503
```

Ouvrir [Nuitée en local](http://127.0.0.1:8503). Les fichiers bruts et les tables Parquet restent en local. Leur reconstruction dépend de la disponibilité des archives référencées dans [l’inventaire](Airbnb/inventaire.csv). Le modèle XGBoost optimisé est inclus.

## Reproduire l’étude

Après téléchargement des données, exécuter les cinq notebooks dans l’ordre pour reproduire toute l’analyse et réentraîner les modèles.

1. Importation, nettoyage et contrôle des prix.
2. Analyse des distributions et des corrélations.
3. Construction des variables et séparation par identifiant de logement.
4. Comparaison des régressions simple et multiple, de Decision Tree, Random Forest, Gradient Boosting et XGBoost.
5. Validation croisée par logement et sauvegarde du pipeline.

## Interpréter les résultats

Les collectes de décembre 2025 ne contiennent aucun prix exploitable. Les trois collectes de 2026 fournissent 192 172 observations avec prix. XGBoost obtient une erreur absolue moyenne de 96,45 € par nuit en validation croisée. Les erreurs varient selon le territoire. Le mois correspond à la collecte des données et ne constitue pas une date de séjour.
