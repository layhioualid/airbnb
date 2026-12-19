from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_clean"
MODELS = ROOT / "models" / "optimisation"
CITIES = dict(bordeaux="Bordeaux", lyon="Lyon", paris="Paris")
CITIES["pays-basque"] = "Pays Basque"
MONTHS = {"03": "Mars", "06": "Juin", "09": "Septembre"}
ROOMS = {"Entire home/apt": "Logement entier", "Private room": "Chambre privée",
         "Hotel room": "Chambre d’hôtel", "Shared room": "Chambre partagée"}
TYPES = {"Entire rental unit": "Appartement", "Entire home": "Maison",
         "Entire condo": "Appartement en résidence", "Entire villa": "Villa",
         "Entire townhouse": "Maison de ville", "Entire loft": "Loft",
         "Room in hotel": "Chambre en hôtel", "Private room in rental unit": "Chambre en appartement",
         "Private room in home": "Chambre en maison", "Private room in bed and breakfast": "Chambre d’hôtes"}

st.set_page_config(page_title="Nuitée · Airbnb", page_icon="🏠", layout="wide")


@st.cache_resource
def pipeline():
    return joblib.load(MODELS / "pipeline.joblib")


@st.cache_data
def observations():
    df = pd.read_parquet(DATA / "annonces_avec_prix.parquet", columns=[
        "id", "ville", "date_collecte", "room_type", "price", "neighbourhood_cleansed"])
    df["mois"] = df.date_collecte.dt.strftime("%m")
    return df


def euros(n):
    return f"{n:,.2f} €".replace(",", " ").replace(".", ",")


def estimate():
    x = pd.read_parquet(DATA / "ml" / "X_train.parquet")
    left, right = st.columns([1.45, 1], gap="large")
    with left:
        st.subheader("Votre logement")
        a, b = st.columns(2)
        city = a.selectbox("Territoire", list(CITIES), format_func=CITIES.get)
        local = x[x.ville == city]
        zone = b.selectbox("Quartier ou commune", local.quartier.value_counts().index.tolist(),
                           format_func=lambda s: s.split(" / ", 1)[-1])
        area = local[local.quartier == zone]
        room = a.selectbox("Type de location", local.room_type.value_counts().index.tolist(),
                           format_func=ROOMS.get)
        types = local.loc[local.room_type == room, "property_type"].value_counts()
        kind = b.selectbox("Hébergement", types.index.tolist(), format_func=lambda s: TYPES.get(s, s))
        guests = a.number_input("Voyageurs", 1, 16, 2)
        bedrooms = b.number_input("Chambres", 0, 20, 1)
        beds = a.number_input("Lits", 0, 30, 1)
        baths = b.number_input("Salles de bains", 0., 20., 1., .5)
        nights = a.number_input("Séjour minimum en nuits", 1, 365, 1)
        month = b.selectbox("Collecte de 2026", list(MONTHS), index=2, format_func=MONTHS.get)
        amenities = st.slider("Nombre d’équipements distincts", 0, 150, 25)
    row = dict(latitude=area.latitude.median(), longitude=area.longitude.median(),
               accommodates=guests, bathrooms=baths, bedrooms=bedrooms, beds=beds,
               minimum_nights=nights, nb_equipements=amenities, ville=city, quartier=zone,
               property_type=kind, room_type=room, mois=month)
    value = pipeline().predict(pd.DataFrame([row], columns=x.columns))[0]
    with right:
        with st.container(border=True):
            st.caption("XGBOOST  /  ESTIMATION PAR NUIT")
            st.title(euros(value))
            st.write(f"**{zone.split(' / ',1)[-1]}** · {MONTHS[month]} 2026")
            st.caption("Mise à jour automatique à chaque modification.")
            st.divider()
            obs = observations()
            ref = obs.loc[(obs.ville == city) & (obs.mois == month) &
                          (obs.room_type == room) &
                          (obs.neighbourhood_cleansed == zone.split(" / ",1)[-1]), "price"]
            if len(ref) >= 5:
                st.metric("Médiane locale par nuit", euros(ref.median()))
                st.caption(f"{len(ref)} observations du même type de location et du même mois, toutes capacités confondues.")
            else:
                st.caption("Moins de cinq observations comparables dans ce secteur.")
            errors = results("territoires")
            mae = errors.loc[(errors["Modèle"] == "XGBoost") & (errors.Version == "Log"), city].iloc[0]
            st.info(f"Erreur absolue moyenne en validation pour {CITIES[city]} · {euros(mae)}")
        st.caption("Le calcul utilise les coordonnées médianes du secteur. Le mois correspond à la collecte des données. Cette estimation indicative ne prédit pas le tarif d’un séjour futur.")
        if not ((area.room_type == room) & (area.property_type == kind)).any():
            st.warning("Cette combinaison est absente des données d’entraînement du secteur.")


def explore():
    df = observations()
    a, b = st.columns(2)
    cities = a.multiselect("Territoires", list(CITIES), default=list(CITIES), format_func=CITIES.get)
    room = b.selectbox("Location", ["Tous"] + list(ROOMS), format_func=lambda s: ROOMS.get(s,s))
    df = df[df.ville.isin(cities)]
    if room != "Tous":
        df = df[df.room_type == room]
    if df.empty:
        st.info("Choisissez au moins un territoire avec des observations.")
        return
    a,b,c = st.columns(3)
    a.metric("Observations", f"{len(df):,}".replace(",", " "))
    b.metric("Logements distincts", f"{df.id.nunique():,}".replace(",", " "))
    c.metric("Prix médian par nuit", euros(df.price.median()))
    tab = df.groupby(["ville","mois"]).price.agg(["median","size"]).reset_index()
    tab["Territoire"] = tab.ville.map(CITIES)
    tab["Mois"] = tab.mois.map(MONTHS)
    st.subheader("Prix médian par collecte")
    st.altair_chart(alt.Chart(tab).mark_bar(cornerRadiusTopLeft=4,cornerRadiusTopRight=4).encode(
        x=alt.X("Territoire:N",axis=alt.Axis(labelAngle=0),title=None),
        xOffset=alt.XOffset("Mois:N",sort=list(MONTHS.values())),
        y=alt.Y("median:Q",title="Euros par nuit"),
        color=alt.Color("Mois:N",sort=list(MONTHS.values()),scale=alt.Scale(range=["#164458","#07907D","#DD894C"])),
        tooltip=["Territoire","Mois",alt.Tooltip("median",title="Médiane (€)",format=".2f"),
                 alt.Tooltip("size",title="Observations")]).properties(height=320),width="stretch")
    st.caption("Les logements observés varient selon les collectes. Décembre 2025 est exclu car aucun prix n’est renseigné.")


def results(name):
    return pd.read_csv(MODELS / f"{name}.csv",sep=";",decimal=",")


def compare():
    city = st.selectbox("Périmètre", ["Ensemble"] + list(CITIES), format_func=lambda s:CITIES.get(s,s))
    scores = results("scores")
    if city != "Ensemble":
        scores = results("territoires").rename(columns={city:"MAE"})
    t = scores.pivot(index="Modèle",columns="Version",values="MAE").sort_values("Log")
    t["Gain (%)"] = 100*(1-t.Log/t.Initial)
    st.subheader(f"{t.index[0]} · {euros(t.Log.iloc[0])} d’erreur moyenne")
    st.dataframe(t.rename(columns={"Initial":"Initiale (€)","Log":"Variante log (€)"}).style.format("{:.2f}"),width="stretch")
    st.caption("Validation croisée en trois groupes de logements distincts. Plus la MAE est faible, mieux c’est. Les variantes utilisent le logarithme du prix et, pour les arbres, des paramètres ajustés.")
    if city == "Ensemble":
        st.image(str(MODELS/"comparaison.png"))
        with st.expander("MAE, RMSE et R² des 12 configurations"):
            st.dataframe(scores.round(3),hide_index=True)
    st.download_button("Télécharger la comparaison",t.to_csv(sep=";",decimal=",").encode("utf-8-sig"),"comparaison.csv","text/csv")


st.title("Nuitée")
st.caption("Prix Airbnb · Bordeaux, Lyon, Paris et Pays Basque · 2026")
pages = {"Estimer un prix":estimate, "Explorer les données":explore, "Comparer les modèles":compare}
page = st.segmented_control("Navigation",list(pages),default=next(iter(pages)),label_visibility="collapsed")
st.divider()
pages.get(page,estimate)()
st.caption("Données • [Inside Airbnb](https://insideairbnb.com/fr/get-the-data/) · Projet pédagogique")
