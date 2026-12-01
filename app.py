# Tableau de bord de pilotage hôtelier — Projet M1 CGAO
# Lancement local ou publication sur Streamlit Community Cloud.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score
)

st.set_page_config(
    page_title="Pilotage hôtelier | M1 CGAO",
    page_icon="🏨",
    layout="wide"
)

SEUIL = 0.30  # Seuil retenu pour viser un rappel supérieur à 75 % sur le test 2017.
FICHIER = "reservations_hotels.csv"

@st.cache_data
def charger_donnees():
    donnees = pd.read_csv(FICHIER)
    # Même règle de nettoyage que dans le notebook : exclusion du prix négatif.
    propres = donnees.loc[donnees["prix_nuit"] >= 0].copy()
    propres["date_arrivee"] = pd.to_datetime(propres["date_arrivee"])
    propres["ca_potentiel"] = propres["prix_nuit"] * propres["nuits"]
    propres["ca_realise"] = propres["ca_potentiel"].where(
        propres["statut_final"] == "Séjour effectué", 0
    )
    propres["ca_annule"] = propres["ca_potentiel"].where(
        propres["annulee"] == 1, 0
    )
    propres["mois_arrivee"] = propres["date_arrivee"].dt.to_period("M").astype(str)
    return propres

@st.cache_resource
def entrainer_modele(donnees):
    # Variables connues au moment de la réservation uniquement.
    numeriques = [
        "annee", "mois", "delai_reservation", "nuits", "adultes",
        "enfants", "client_habitue", "annulations_precedentes",
        "prix_nuit", "demandes_speciales"
    ]
    qualitatives = ["hotel", "segment", "type_client", "depot"]
    variables = numeriques + qualitatives

    # Découpage chronologique imposé dans le projet.
    train = donnees["date_arrivee"] < pd.Timestamp("2017-01-01")
    X_train = donnees.loc[train, variables]
    X_test = donnees.loc[~train, variables]
    y_train = donnees.loc[train, "annulee"].astype(int)
    y_test = donnees.loc[~train, "annulee"].astype(int)

    preparation_num = Pipeline([
        ("imputation", SimpleImputer(strategy="median")),
        ("standardisation", StandardScaler())
    ])
    preparation_cat = Pipeline([
        ("imputation", SimpleImputer(strategy="most_frequent")),
        ("encodage", OneHotEncoder(handle_unknown="ignore"))
    ])
    preparation = ColumnTransformer([
        ("numerique", preparation_num, numeriques),
        ("qualitative", preparation_cat, qualitatives)
    ])

    modele = Pipeline([
        ("preparation", preparation),
        ("classification", LogisticRegression(max_iter=3000))
    ])
    modele.fit(X_train, y_train)

    probabilites = modele.predict_proba(X_test)[:, 1]
    predictions = (probabilites >= SEUIL).astype(int)

    mesures = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "auc": roc_auc_score(y_test, probabilites),
        "matrice": confusion_matrix(y_test, predictions, labels=[0, 1]),
        "taille_train": len(X_train),
        "taille_test": len(X_test),
        "taux_test": y_test.mean()
    }
    return modele, variables, mesures

donnees = charger_donnees()

st.title("🏨 Tableau de bord de pilotage hôtelier")
st.caption("Projet M1 CGAO · Contrôle de gestion, indicateurs et prévision des annulations")
st.info(
    "Les indicateurs sont calculés selon les définitions du notebook. "
    "Le CA est estimé à partir du prix moyen par nuit × nombre de nuits ; "
    "il ne provient pas des factures comptables."
)

# Barre latérale : filtres de l'analyse descriptive.
st.sidebar.header("Filtres")
hotels_disponibles = sorted(donnees["hotel"].dropna().unique().tolist())
hotels = st.sidebar.multiselect(
    "Hôtel", hotels_disponibles, default=hotels_disponibles
)
dates_min = donnees["date_arrivee"].min().date()
dates_max = donnees["date_arrivee"].max().date()
periode = st.sidebar.date_input(
    "Période d'arrivée", value=(dates_min, dates_max),
    min_value=dates_min, max_value=dates_max
)
if isinstance(periode, tuple) and len(periode) == 2:
    debut, fin = pd.Timestamp(periode[0]), pd.Timestamp(periode[1])
else:
    debut, fin = pd.Timestamp(dates_min), pd.Timestamp(dates_max)

filtre = donnees[
    donnees["hotel"].isin(hotels)
    & donnees["date_arrivee"].between(debut, fin)
].copy()

if filtre.empty:
    st.warning("Aucune réservation ne correspond aux filtres sélectionnés.")
    st.stop()

# Calcul des cinq indicateurs de gestion.
sejours = filtre[filtre["statut_final"] == "Séjour effectué"]
nb_reservations = len(filtre)
taux_annulation = filtre["annulee"].mean()
ca_realise = sejours["ca_potentiel"].sum()
nuits_vendues = sejours["nuits"].sum()
prix_moyen = ca_realise / nuits_vendues if nuits_vendues else 0
ca_annule = filtre.loc[filtre["annulee"] == 1, "ca_potentiel"].sum()

st.subheader("Indicateurs clés")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Réservations", f"{nb_reservations:,.0f}".replace(",", " "))
k2.metric("Taux d'annulation", f"{taux_annulation:.1%}")
k3.metric("CA réalisé estimé", f"{ca_realise:,.0f} €".replace(",", " "))
k4.metric("Nuits vendues", f"{nuits_vendues:,.0f}".replace(",", " "))
k5.metric("Prix moyen / nuit", f"{prix_moyen:,.2f} €".replace(",", " "))

st.metric(
    "CA potentiel des réservations annulées / non présentées",
    f"{ca_annule:,.0f} €".replace(",", " "),
    help="Valeur théorique des réservations concernées ; ce n'est pas une perte nette certaine."
)

st.divider()
gauche, droite = st.columns(2)

with gauche:
    st.subheader("Évolution mensuelle du CA réalisé")
    mensuel = filtre.groupby("mois_arrivee", as_index=False)["ca_realise"].sum()
    fig = px.line(
        mensuel, x="mois_arrivee", y="ca_realise", markers=True,
        labels={"mois_arrivee": "Mois d'arrivée", "ca_realise": "CA réalisé (€)"}
    )
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

with droite:
    st.subheader("Taux d'annulation par hôtel")
    par_hotel = filtre.groupby("hotel", as_index=False)["annulee"].mean()
    par_hotel["taux_pct"] = par_hotel["annulee"] * 100
    fig = px.bar(
        par_hotel, x="hotel", y="taux_pct", text="taux_pct",
        labels={"hotel": "Hôtel", "taux_pct": "Taux d'annulation (%)"}
    )
    fig.update_traces(texttemplate="%{text:.1f} %", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

gauche, droite = st.columns(2)
with gauche:
    st.subheader("Taux d'annulation selon le dépôt")
    depot = filtre.groupby("depot", as_index=False)["annulee"].mean()
    depot["taux_pct"] = depot["annulee"] * 100
    fig = px.bar(
        depot.sort_values("taux_pct", ascending=False),
        x="depot", y="taux_pct",
        labels={"depot": "Type de dépôt", "taux_pct": "Taux d'annulation (%)"}
    )
    st.plotly_chart(fig, use_container_width=True)

with droite:
    st.subheader("Taux d'annulation selon le délai de réservation")
    bornes = [-1, 7, 30, 90, 180, 365, np.inf]
    libelles = ["0–7 jours", "8–30 jours", "31–90 jours",
                "91–180 jours", "181–365 jours", ">365 jours"]
    filtre["classe_delai"] = pd.cut(
        filtre["delai_reservation"], bins=bornes, labels=libelles
    )
    delai = filtre.groupby("classe_delai", observed=False)["annulee"].mean().mul(100)
    delai = delai.rename("Taux d'annulation (%)").reset_index()
    fig = px.bar(
        delai, x="classe_delai", y="Taux d'annulation (%)",
        labels={"classe_delai": "Délai avant arrivée"}
    )
    st.plotly_chart(fig, use_container_width=True)

with st.expander("Voir le tableau détaillé par hôtel"):
    def indicateurs(groupe):
        sejours_groupe = groupe[groupe["statut_final"] == "Séjour effectué"]
        nuits = sejours_groupe["nuits"].sum()
        ca = sejours_groupe["ca_potentiel"].sum()
        return pd.Series({
            "Nombre de réservations": len(groupe),
            "Taux d'annulation (%)": groupe["annulee"].mean() * 100,
            "CA réalisé (€)": ca,
            "Nuits vendues": nuits,
            "Prix moyen par nuit (€)": ca / nuits if nuits else np.nan,
            "CA potentiel annulé (€)": groupe.loc[
                groupe["annulee"] == 1, "ca_potentiel"
            ].sum()
        })
    tableau = filtre.groupby("hotel").apply(indicateurs, include_groups=False)
    st.dataframe(tableau.round(2), use_container_width=True)

st.divider()
st.header("Prévision des annulations")
st.write(
    f"Le modèle est une régression logistique entraînée sur les arrivées avant 2017 "
    f"et évaluée sur les arrivées de 2017. Le seuil opérationnel affiché est **{SEUIL:.2f}** "
    "pour privilégier le rappel, conformément à l'objectif pédagogique (> 75 %)."
)

with st.spinner("Entraînement et évaluation du modèle…"):
    modele, variables_modele, mesures = entrainer_modele(donnees)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Exactitude au seuil 0,30", f"{mesures['accuracy']:.1%}")
m2.metric("Précision au seuil 0,30", f"{mesures['precision']:.1%}")
m3.metric("Rappel au seuil 0,30", f"{mesures['recall']:.1%}")
m4.metric("ROC-AUC", f"{mesures['auc']:.3f}")

st.caption(
    f"Entraînement : {mesures['taille_train']:,} réservations · "
    f"Test 2017 : {mesures['taille_test']:,} réservations · "
    f"Taux d'annulation du test : {mesures['taux_test']:.1%}"
)
if mesures["recall"] >= 0.75:
    st.success("L'objectif de rappel supérieur ou égal à 75 % est atteint sur le test.")
else:
    st.warning(
        "Le rappel calculé dans cette application est inférieur à 75 %. "
        "Vérifiez que les données et le protocole correspondent à la version du notebook."
    )

st.subheader("Matrice de confusion — seuil 0,30")
mat = pd.DataFrame(
    mesures["matrice"],
    index=["Réel : séjour effectué", "Réel : annulation / non-présentation"],
    columns=["Prévu : séjour effectué", "Prévu : annulation / non-présentation"]
)
st.dataframe(mat, use_container_width=True)

st.warning(
    "Une prédiction positive est un signal de risque, pas une certitude. "
    "Les fausses alertes peuvent entraîner une surréservation : ne jamais refuser "
    "automatiquement une chambre sur la seule base du modèle."
)

st.subheader("Tester une nouvelle réservation")
st.write("Saisissez les informations connues au moment de la réservation.")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        hotel = st.selectbox("Hôtel", sorted(donnees["hotel"].unique()))
        annee = st.selectbox("Année d'arrivée", [2015, 2016, 2017], index=2)
        mois = st.slider("Mois d'arrivée", 1, 12, 7)
        delai_reservation = st.number_input("Délai de réservation (jours)", 0, 1000, 30)
    with c2:
        nuits = st.number_input("Nombre de nuits", 0, 100, 2)
        adultes = st.number_input("Nombre d'adultes", 0, 20, 2)
        enfants = st.number_input("Nombre d'enfants", 0, 10, 0)
        prix_nuit = st.number_input("Prix moyen par nuit (€)", 0.0, 2000.0, 100.0)
    with c3:
        segment = st.selectbox("Segment", sorted(donnees["segment"].dropna().unique()))
        type_client = st.selectbox("Type de client", sorted(donnees["type_client"].dropna().unique()))
        depot = st.selectbox("Dépôt", sorted(donnees["depot"].dropna().unique()))
        client_habitue = st.selectbox("Client habituel ?", [0, 1], format_func=lambda x: "Oui" if x == 1 else "Non")
    annulations_precedentes = st.number_input("Annulations précédentes", 0, 50, 0)
    demandes_speciales = st.number_input("Demandes spéciales", 0, 10, 0)
    lancer = st.form_submit_button("Évaluer le risque d'annulation")

if lancer:
    nouvelle = pd.DataFrame([{
        "hotel": hotel, "annee": annee, "mois": mois,
        "delai_reservation": delai_reservation, "nuits": nuits,
        "adultes": adultes, "enfants": enfants, "segment": segment,
        "type_client": type_client, "client_habitue": client_habitue,
        "annulations_precedentes": annulations_precedentes,
        "depot": depot, "prix_nuit": prix_nuit,
        "demandes_speciales": demandes_speciales
    }])[variables_modele]
    probabilite = modele.predict_proba(nouvelle)[0, 1]
    st.metric("Probabilité estimée d'annulation", f"{probabilite:.1%}")
    if probabilite >= SEUIL:
        st.error("Réservation signalée : risque d'annulation à examiner.")
        st.write("Action conseillée : demander une confirmation ou effectuer un suivi humain.")
    else:
        st.success("Réservation non signalée par le seuil actuel.")
    st.caption(f"Règle de décision : signalement si probabilité ≥ {SEUIL:.2f}.")

st.divider()
st.caption(
    "Source : Hotel booking demand datasets (Antonio, de Almeida et Nunes, 2019). "
    "Indicateurs et modèle réalisés dans le cadre du projet pédagogique M1 CGAO."
)
