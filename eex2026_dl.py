import io
import zipfile
import pandas as pd
import requests
import warnings 

warnings.filterwarnings('ignore', category=UserWarning)
# URL címek beállítása
zip_url = "https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/EUA_Emission_Spot_Primary_Market_Auction_Report/Archive_Reports/emission-spot-primary-market-auction-report-2012-2025-data.zip"
xls_url = "https://public.eex-group.com/eex/eua-auction-report/emission-spot-primary-market-auction-report-2026-data.xlsx"

#  A 2026-os fájl letöltése és beolvasása az első 5 sor elhagyása
# print("2026-os adatok letöltése...")
response_2026 = requests.get(xls_url)
df_2026 = pd.read_excel(io.BytesIO(response_2026.content), skiprows=5)

# Listát hozunk létre az összefűzéshez, a 2026-os DataFrame az első elem
dfs_to_combine = [df_2026]

#  A ZIP archívum letöltése a memóriába
#print("Archív ZIP letöltése...")
response_zip = requests.get(zip_url)

# A ZIP tartalmának feldolgozása
with zipfile.ZipFile(io.BytesIO(response_zip.content)) as z:
    for file_name in z.namelist():
        # Csak a .xlsx kiterjesztésű fájlokat dolgozzuk fel 
        if file_name.endswith(".xlsx"):
            # print(f"Fájl beolvasása a ZIP-ből: {file_name}")
            with z.open(file_name) as f:
                # Az adott fájl beolvasása az első 5 sor elhagyásával (skiprows=5)
                df_temp = pd.read_excel(f, skiprows=5)
                dfs_to_combine.append(df_temp)

#  Az összes DataFrame összefűzése
eex_df = pd.concat(dfs_to_combine, ignore_index=True)
#print(eex_df.head)
# 4. A legelső oszlop törlése
# Az iloc[:, 1:] megtartja az összes sort (:), de csak az 1. indexű oszloptól a végéig (a 0. indexűt törli)
eex_df = eex_df.iloc[:, 1:]
eex_df = eex_df.iloc[:, :25]
eex_df = eex_df.sort_values(by='Date', ascending=True).reset_index(drop=True)
#print(eex_df.head())
print(eex_df.dtypes)
#print(eex_df.describe().round(2))
eex_df.to_csv("eex_adatok.csv", index=False, encoding="utf-8-sig")
print("\nA mentés sikeresen megtörtént 'eex_adatok.csv' néven!")


#****************************
import matplotlib.pyplot as plt

# 1Grafikon elkészítése 
print("\nGrafikon generálása...")

# dátum szerint növekvő sorrendben  a pontok 
plot_df = eex_df.dropna(subset=['Date', 'Auction Price €/tCO2', 'Number of Successful Bidders'])

fig, ax1 = plt.subplots(figsize=(12, 6))

# Első Y-tengely: Auction Price (Kék vonal)
color = 'tab:blue'
ax1.set_xlabel('Dátum', fontsize=12, fontweight='bold')
ax1.set_ylabel('Aukciós ár (€/tCO2)', color=color, fontsize=12, fontweight='bold')
ax1.plot(plot_df['Date'], plot_df['Auction Price €/tCO2'], color=color, linewidth=1.5, label='Auction Price')
ax1.tick_params(axis='y', labelcolor=color)
ax1.grid(True, linestyle='--', alpha=0.5)

# Második Y-tengely létrehozása, ami osztozik az X (Dátum) tengelyen
ax2 = ax1.twinx()  

# Második Y-tengely:  Number of Successful  Bidders  (Narancssárga vonal, halványabb/áttetszőbb a jobb olvashatóságért)
color = 'tab:orange'
ax2.set_ylabel('Sikeres licitálók száma (fő)', color=color, fontsize=12, fontweight='bold')
ax2.plot(plot_df['Date'], plot_df['Number of Successful Bidders'], color=color, linewidth=1, alpha=0.7, linestyle=':', label='Successful Bidders')
ax2.tick_params(axis='y', labelcolor=color)

# Cím beállítása
plt.title('Az Auction Price és a Number of Successful Bidders  alakulása', fontsize=14, fontweight='bold', pad=15)

# Grafikon elrendezésének finomítása és mentése képként
fig.tight_layout()
plt.savefig('eex_trends_chart.png', dpi=300)
print("A grafikon sikeresen elmentve 'eex_trends_chart.png' néven!")

plt.show()
# **************************************
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Gépi tanulás és előfeldolgozás
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    mean_absolute_error,
    r2_score,
)

# Mélytanulás (Deep Learning - Többrétegű Perceptron / Neurális Háló)
from sklearn.neural_network import MLPRegressor

# 1. Adatok betöltése és tisztítása
df = pd.read_csv("eex_adatok.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Csak a sikeres aukciókat tartjuk meg, ahol van valós ár
df = df.dropna(subset=["Auction Price €/tCO2"]).copy()

# 2. Visszatekintő (3, 5, 15, 30 napos) jellemzők létrehozása (Feature Engineering)
target_col = "Auction Price €/tCO2"
windows = [3, 5, 15, 30]

for w in windows:
    # Az előző w nap átlagára és szórása (eltolva 1 nappal, hogy ne legyen adatszivárgás)
    df[f"Price_MA_{w}d"] = df[target_col].shift(1).rolling(window=w).mean()
    df[f"Price_STD_{w}d"] = df[target_col].shift(1).rolling(window=w).std()
    # Az előző w nap átlagos keresleti rátája (Cover Ratio) és licitálószáma
    df[f"Cover_MA_{w}d"] = df["Cover Ratio"].shift(1).rolling(window=w).mean()
    df[f"Bidders_MA_{w}d"] = (
        df["Number of Successful Bidders"].shift(1).rolling(window=w).mean()
    )

# Közvetlen 1, 3, 5, 15, 30 napos késleltetett (lag) árak
lags = [1, 3, 5, 15, 30]
for lag in lags:
    df[f"Price_Lag_{lag}d"] = df[target_col].shift(lag)

# 3. Célváltozók definiálása
# A) Mélytanuláshoz (Regresszió): Maga a pontos ár
# B) Osztályozáshoz (Classifier): 1, ha az ár nőtt az előző aukcióhoz képest, 0, ha csökkent
df["Price_Direction"] = (df[target_col] > df[target_col].shift(1)).astype(int)

# Eldobjuk az első 30 sort, ahol a 30 napos visszatekintés miatt még NaN értékek vannak
df_model = df.dropna().reset_index(drop=True)

# 4. Bemeneti jellemzők (X) kiválasztása
# Kizárjuk a szöveges oszlopokat és azokat az aznapi adatokat, amelyekből közvetlenül kiszámolható az ár
exclude_cols = [
    "Date",
    "Time",
    "Auction Name",
    "Contract",
    "Status",
    "Zone",
    "Auction Price €/tCO2",
    "Mean €/tCO2",
    "Median €/tCO2",
    "Minimum Bid €/tCO2",
    "Maximum Bid €/tCO2",
    "Total Revenue €",
    "Price_Direction",
]
feature_cols = [
    col
    for col in df_model.columns
    if col not in exclude_cols and pd.api.types.is_numeric_dtype(df_model[col])
]

X = df_model[feature_cols]
y_reg = df_model["Auction Price €/tCO2"]  # Pontos ár (Mélytanuláshoz)
y_clf = df_model["Price_Direction"]  # Árirány 0/1 (Osztályozókhoz)

# Időrendi felosztás: az adatok első 80%-án tanítunk, az utolsó 20%-án tesztelünk
split_idx = int(len(df_model) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
y_clf_train, y_clf_test = y_clf.iloc[:split_idx], y_clf.iloc[split_idx:]

# Adatok skálázása 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================================
# 5. MÉLYTANULÁS (Deep Learning - Neurális Háló) az ár becslésére
# =====================================================================
mlp = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    max_iter=1000,
    random_state=42,
)
mlp.fit(X_train_scaled, y_reg_train)
y_reg_pred = mlp.predict(X_test_scaled)

print("\n--- MÉLYTANULÁS (Neurális Háló) EREDMÉNYEK ---")
print(
    f"Átlagos abszolút hiba (MAE): {mean_absolute_error(y_reg_test, y_reg_pred):.2f} €/tCO2"
)
print(f"R2 pontosság: {r2_score(y_reg_test, y_reg_pred):.4f}")


# 6. OSZTÁLYOZÓ MODELLEK (RandomForestClassifier & LogisticRegression)
# Random Forest Classifier
rf_clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
rf_clf.fit(X_train, y_clf_train)
rf_pred = rf_clf.predict(X_test)

# Logistic Regression
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_clf_train)
log_pred = log_reg.predict(X_test_scaled)

print("\n--- RANDOM FOREST CLASSIFIER PONTOSSÁG ---")
print(f"Pontosság (Accuracy): {accuracy_score(y_clf_test, rf_pred):.2%}")
print(classification_report(y_clf_test, rf_pred, zero_division=0))

print("\n--- LOGISTIC REGRESSION PONTOSSÁG ---")
print(f"Pontosság (Accuracy): {accuracy_score(y_clf_test, log_pred):.2%}")
print(classification_report(y_clf_test, log_pred, zero_division=0))


# 7. VIZUALIZÁCIÓK: Jellemzőfontosság, Confusion Matrix, Árbecslés

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Grafikon: Jellemzőfontossági oszlopdiagram (Top 12 jellemző a Random Forest alapján)
importances = (
    pd.Series(rf_clf.feature_importances_, index=feature_cols)
    .sort_values(ascending=True)
    .tail(12)
)
importances.plot(kind="barh", ax=axes[0, 0], color="teal")
axes[0, 0].set_title(
    "Top 12 legfontosabb jellemző (Feature Importance)",
    fontsize=12,
    fontweight="bold",
)
axes[0, 0].set_xlabel("Relatív fontosság")

# 2. Grafikon: Random Forest Confusion Matrix
cm_rf = confusion_matrix(y_clf_test, rf_pred)
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Blues", ax=axes[0, 1], cbar=False)
axes[0, 1].set_title(
    "Confusion Matrix - Random Forest", fontsize=12, fontweight="bold"
)
axes[0, 1].set_xlabel("Becsült irány (0: Csökken, 1: Nő)")
axes[0, 1].set_ylabel("Valós irány (0: Csökken, 1: Nő)")

# 3. Grafikon: Logistic Regression Confusion Matrix
cm_log = confusion_matrix(y_clf_test, log_pred)
sns.heatmap(cm_log, annot=True, fmt="d", cmap="Oranges", ax=axes[1, 0], cbar=False)
axes[1, 0].set_title(
    "Confusion Matrix - Logistic Regression", fontsize=12, fontweight="bold"
)
axes[1, 0].set_xlabel("Becsült irány (0: Csökken, 1: Nő)")
axes[1, 0].set_ylabel("Valós irány (0: Csökken, 1: Nő)")

# 4. Grafikon: Mélytanulás (MLP) valós vs. becsült árfolyam a teszt időszakon
test_dates = df_model["Date"].iloc[split_idx:]
axes[1, 1].plot(
    test_dates,
    y_reg_test.values,
    label="Valós ár (€)",
    color="black",
    linewidth=1.5,
)
axes[1, 1].plot(
    test_dates,
    y_reg_pred,
    label="Mélytanulás becslés (€)",
    color="crimson",
    linestyle="--",
    linewidth=1.5,
)
axes[1, 1].set_title(
    "Mélytanulás (Neurális Háló) árbecslése a tesztidőszakon",
    fontsize=12,
    fontweight="bold",
)
axes[1, 1].set_ylabel("Ár (€/tCO2)")
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("eex_ml_dl_riport.png", dpi=300)
plt.show()
