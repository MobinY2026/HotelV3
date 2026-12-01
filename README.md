# Tableau de bord hôtelier — M1 CGAO

## Fichiers
- `app.py` : application Streamlit
- `reservations_hotels.csv` : données du projet
- `requirements.txt` : bibliothèques nécessaires

## Publication avec Streamlit Community Cloud
1. Créez un dépôt GitHub et ajoutez ces trois fichiers à la racine.
2. Connectez-vous à https://share.streamlit.io avec GitHub.
3. Choisissez **New app**, puis le dépôt, la branche et `app.py`.
4. Cliquez sur **Deploy**.
5. Le lien public généré se termine par `.streamlit.app`.

Aucune installation locale n'est nécessaire pour la publication.

## Définitions
- CA potentiel = `prix_nuit × nuits`
- CA réalisé = CA potentiel uniquement pour `Séjour effectué`
- CA potentiel annulé = CA potentiel pour `annulee = 1`
- Nuits vendues = somme des nuits des séjours effectués
- Prix moyen par nuit = CA réalisé / nuits vendues
- Taux d'annulation = moyenne de `annulee`

Le modèle utilise uniquement des informations connues au moment de la réservation.
Le seuil de décision est fixé à 0,30 afin de privilégier le rappel.
