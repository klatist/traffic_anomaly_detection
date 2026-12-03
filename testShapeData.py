import pandas as pd

# --- Hämta Nashville ---
url = "https://media.githubusercontent.com/media/acoursey3/freeway-anomaly-data/refs/heads/main/nashville_freeway_anomaly.csv"
nv = pd.read_csv(url)
# --- Kontroll ---
print(nv.shape)
print(nv.head())