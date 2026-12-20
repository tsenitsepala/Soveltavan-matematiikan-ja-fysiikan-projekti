import streamlit as st
import pandas as pd
import folium
import numpy as np
from streamlit_folium import st_folium
import numpy as np
import pandas as pd
import folium
import streamlit as st
from streamlit_folium import st_folium

# Luetaan mittausdata CSV-tiedostoista
@st.cache_data
def lue_data():
    kiihtyvyys = pd.read_csv("Linear Accelerometer.csv")
    sijainti = pd.read_csv("Location.csv")
    return kiihtyvyys, sijainti

# Lasketaan signaalin tehospektri Fourier-muunnoksella
def tehospektri(signaali, aikavali):
    maara = len(signaali)
    fourier = np.fft.fft(signaali)
    taajuudet = np.fft.fftfreq(maara, aikavali)
    teho = np.abs(fourier)**2 / maara

    return taajuudet[1:maara//2], teho[1:maara//2]


# Suodatetaan yli 3 Hz taajuudet pois
def suodata(signaali, aikavali):
    fourier = np.fft.fft(signaali)
    taajuudet = np.fft.fftfreq(len(signaali), aikavali)

    fourier[np.abs(taajuudet) > 3] = 0

    return np.fft.ifft(fourier).real


# Lasketaan kahden GPS-pisteen välinen etäisyys
def etaisyys(lat1, lon1, lat2, lon2):
    maan_sade = 6371000

    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    a = (np.sin((lat2 - lat1) / 2)**2
         + np.cos(lat1) * np.cos(lat2)
         * np.sin((lon2 - lon1) / 2)**2)

    return 2 * maan_sade * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# Luetaan tiedostot
kiihtyvyys, sijainti = lue_data()

# Poistetaan epätarkat GPS-mittaukset
sijainti = sijainti.dropna(subset=["Latitude (°)", "Longitude (°)"])
sijainti = sijainti[sijainti["Horizontal Accuracy (m)"] <= 10]

# Rajataan mittaus siihen aikaan, jolloin on liikuttu
liike = sijainti[sijainti["Velocity (m/s)"] >= 0.5]

if liike.empty:
    st.error("GPS-datasta ei löytynyt liikettä.")
    st.stop()

alkuaika = liike["Time (s)"].min()
loppuaika = liike["Time (s)"].max()

sijainti = sijainti[
    sijainti["Time (s)"].between(alkuaika, loppuaika)
].sort_values("Time (s)")

kiihtyvyys = kiihtyvyys[
    kiihtyvyys["Time (s)"].between(alkuaika, loppuaika)
].sort_values("Time (s)")

if len(kiihtyvyys) < 3 or len(sijainti) < 2:
    st.error("Mittausdataa ei ole tarpeeksi laskentaan.")
    st.stop()

# Lasketaan mittauksen aikaväli ja kesto
aika = kiihtyvyys["Time (s)"].to_numpy()
aikavali = np.mean(np.diff(aika))
kesto = aika[-1] - aika[0]

if aikavali <= 0:
    st.error("Kiihtyvyysdatan aikaväli ei ole kelvollinen.")
    st.stop()


# Valitaan kiihtyvyysdatan y-komponentti
signaali = kiihtyvyys["Y (m/s^2)"].to_numpy()

# Poistetaan signaalin keskiarvo
signaali = signaali - signaali.mean()


# Suodatetaan signaali ja lasketaan askelmäärä
suodatettu = suodata(signaali, aikavali)

nollanylitykset = np.sum(suodatettu[:-1] * suodatettu[1:] < 0)
askeleet_suodatus = nollanylitykset / 2


# Lasketaan askelmäärä Fourier-analyysin avulla
taajuudet, teho = tehospektri(signaali, aikavali)

alue = (taajuudet >= 0.5) & (taajuudet <= 3)

if not np.any(alue):
    st.error("Askeltaajuuden laskentaan ei ole tarpeeksi dataa.")
    st.stop()

suurin_taajuus = taajuudet[alue][np.argmax(teho[alue])]
askeleet_fourier = suurin_taajuus * kesto


# Lasketaan kuljettu matka GPS-pisteiden avulla
leveysaste = sijainti["Latitude (°)"].to_numpy()
pituusaste = sijainti["Longitude (°)"].to_numpy()

matka = np.sum(etaisyys(
    leveysaste[:-1], pituusaste[:-1],
    leveysaste[1:], pituusaste[1:]
))


# Lasketaan keskinopeus ja askelpituus
kokonaisaika = (
    sijainti["Time (s)"].iloc[-1]
    - sijainti["Time (s)"].iloc[0]
)

if kokonaisaika <= 0:
    st.error("GPS-mittauksen kesto ei ole kelvollinen.")
    st.stop()

keskinopeus = matka / kokonaisaika

if askeleet_suodatus > 0:
    askelpituus = matka / askeleet_suodatus * 100
else:
    askelpituus = 0


# Näytetään laskennan tulokset
st.title("Matka metrolta kotiin illanvietosta")


st.write(
    "Askelmäärä laskettuna suodatuksen avulla:",
    round(askeleet_suodatus), "askelta"
)

st.write(
    "Askelmäärä laskettuna Fourier-analyysin avulla:",
    round(askeleet_fourier), "askelta"
)

st.write("Keskinopeus:", round(keskinopeus, 2), "m/s")
st.write("Kokonaismatka:", round(matka / 1000, 2), "km")
st.write("Askelpituus on", round(askelpituus), "cm")


# Piirretään suodatetun y-komponentin kuvaaja
st.title("Suodatetun kiihtyvyysdatan y-komponentti")

suodatus_data = pd.DataFrame({
    "Aika (s)": aika,
    "Suodatettu a_y (m/s^2)": suodatettu
})

st.line_chart(
    suodatus_data,
    x="Aika (s)",
    y="Suodatettu a_y (m/s^2)",
    x_label="Aika [s]",
    y_label="Suodatettu a_y [m/s^2]"
)


# Piirretään tehospektri
st.title("Tehospektri")

spektri_data = pd.DataFrame({
    "Taajuus (Hz)": taajuudet,
    "Teho": teho
})

spektri_data = spektri_data[
    spektri_data["Taajuus (Hz)"] <= 10
]

st.line_chart(
    spektri_data,
    x="Taajuus (Hz)",
    y="Teho",
    x_label="Taajuus [Hz]",
    y_label="Teho"
)


# Piirretään kuljettu reitti kartalle
st.title("Karttakuva")

pisteet = list(zip(leveysaste, pituusaste))

kartta = folium.Map(
    location=[leveysaste.mean(), pituusaste.mean()],
    zoom_start=16
)

# Sininen viiva näyttää kuljetun reitin
folium.PolyLine(
    pisteet,
    color="blue",
    weight=4
).add_to(kartta)

# Merkitään reitin alku vihreällä
folium.Marker(
    pisteet[0],
    tooltip="Alku",
    icon=folium.Icon(color="green")
).add_to(kartta)

# Merkitään reitin loppu punaisella
folium.Marker(
    pisteet[-1],
    tooltip="Loppu",
    icon=folium.Icon(color="red")
).add_to(kartta)

kartta.fit_bounds(pisteet)

st_folium(kartta, width=900, height=500, returned_objects=[])