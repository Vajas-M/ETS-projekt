import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    mean_absolute_error,
    r2_score,
)

warnings.filterwarnings("ignore")


START_DATE = "2020-01-01"

eex_df = pd.read_csv("eex_adatok.csv")
eex_df["Date"] = pd.to_datetime(eex_df["Date"], errors="coerce")
eex_df = eex_df.dropna(subset=["Date", "Auction Price €/tCO2"]).copy()
eex_df = eex_df[eex_df["Date"] >= START_DATE].sort_values("Date")

# Ha egy napon több aukció is volt, napi szinten aggregáljuk a kulcsváltozókat
eex_daily = (
    eex_df.groupby("Date", as_index=False)
    .agg({
        "Auction Price €/tCO2": "mean",
        "Cover Ratio": "mean",
        "Number of Successful Bidders": "sum",
    })
    .sort_values("Date")
    .reset_index(drop=True)
)


#  YAHOO FINANCE ADATOK LETÖLTÉSE (2020.01.01-től)

tickers = ["MTF=F", "EXV5.DE", "TTF=F", "BZ=F", "EXI1.DE", "EXV7.DE", "KRBN"]

raw_yf = yf.download(
    tickers=tickers,
    start=START_DATE,
    auto_adjust=True,
    progress=False,
)

# Close oszlopok kinyerése )
if isinstance(raw_yf.columns, pd.MultiIndex):
    if "Close" in raw_yf.columns.get_level_values(0):
        yf_close = raw_yf["Close"].copy()
    else:
        yf_close = raw_yf.xs("Close", axis=1, level=-1).copy()
else:
    yf_close = raw_yf[["Close"]].copy()
    yf_close.columns = [tickers[0]]

yf_close.index = pd.to_datetime(yf_close.index).tz_localize(None)
yf_close = yf_close.sort_index()

# Napi hozamok és piaci jellemzők számítása a Yahoo Finance árfolyamokból
yf_features = pd.DataFrame(index=yf_close.index)
valid_tickers = [t for t in tickers if t in yf_close.columns]

for t in valid_tickers:
    s = yf_close[t]
    ret = s.pct_change()
    yf_features[f"{t}_Close"] = s
    yf_features[f"{t}_Ret1d"] = ret
    yf_features[f"{t}_MA5_Ret"] = ret.shift(1).rolling(5).mean()
    yf_features[f"{t}_MA20_Ret"] = ret.shift(1).rolling(20).mean()
    yf_features[f"{t}_Vol20d"] = ret.shift(1).rolling(20).std()
    yf_features[f"{t}_Lag1_Close"] = s.shift(1)

yf_features = yf_features.reset_index().rename(columns={"index": "Date", "Price": "Date"})


# 3. ÖSSZEVONÁS ÉS FEATURE ENGINEERING (SZIVÁRGÁSMENTES)
# Az EEX aukciós napokhoz illesztjük a legutóbbi elérhető piaci záróárakat (merge_asof)
merged_df = pd.merge_asof(
    eex_daily.sort_values("Date"),
    yf_features.sort_values("Date"),
    on="Date",
    direction="backward",
)

target_col = "Auction Price €/tCO2"

for w in [3, 5, 15, 30]:
    merged_df[f"EEX_Price_MA_{w}d"] = merged_df[target_col].shift(1).rolling(w).mean()
    merged_df[f"EEX_Price_STD_{w}d"] = merged_df[target_col].shift(1).rolling(w).std()
    merged_df[f"EEX_Cover_MA_{w}d"] = merged_df["Cover Ratio"].shift(1).rolling(w).mean()
    merged_df[f"EEX_Bidders_MA_{w}d"] = (
        merged_df["Number of Successful Bidders"].shift(1).rolling(w).mean()
    )

for lag in [1, 3, 5, 15]:
    merged_df[f"EEX_Price_Lag_{lag}d"] = merged_df[target_col].shift(lag)

# Célváltozók:
# 1) Regresszió: aukciós ár (€/tCO2)
# 2) Osztályozás: 1, ha az ár nőtt az előző aukcióhoz képest, különben 0
merged_df["Price_Direction"] = (
    merged_df[target_col] > merged_df[target_col].shift(1)
).astype(int)

# Csak a teljes jellemzőkészlettel rendelkező sorokat tartjuk meg
model_df = merged_df.dropna().reset_index(drop=True)

# Az aznapi célváltozótól függő aznapi oszlopokat kizárjuk, hogy ne legyen adatszivárgás
leakage_and_meta = {
    "Date",
    target_col,
    "Cover Ratio",
    "Number of Successful Bidders",
    "Price_Direction",
}
feature_cols = [
    c for c in model_df.columns
    if c not in leakage_and_meta and pd.api.types.is_numeric_dtype(model_df[c])
]

X = model_df[feature_cols]
y_reg = model_df[target_col]
y_clf = model_df["Price_Direction"]

# Időrendi 80/20 felosztás
split_idx = int(len(model_df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
y_clf_train, y_clf_test = y_clf.iloc[:split_idx], y_clf.iloc[split_idx:]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#  MÉLYTANULÁS (MLPRegressor & MLPClassifier) + RANDOM FOREST

mlp_reg = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    alpha=1e-2,
    early_stopping=True,
    validation_fraction=0.15,
    max_iter=1000,
    random_state=42,
)
mlp_reg.fit(X_train_scaled, y_reg_train)
y_reg_pred = mlp_reg.predict(X_test_scaled)

mlp_clf = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    alpha=1e-2,
    early_stopping=True,
    validation_fraction=0.15,
    max_iter=1000,
    random_state=42,
)
mlp_clf.fit(X_train_scaled, y_clf_train)
mlp_clf_pred = mlp_clf.predict(X_test_scaled)

rf_clf = RandomForestClassifier(
    n_estimators=250,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
)
rf_clf.fit(X_train, y_clf_train)
rf_clf_pred = rf_clf.predict(X_test)

print(f"Minták száma a modellben: {len(model_df)} (Train: {len(X_train)}, Test: {len(X_test)})")
print(f"Felhasznált jellemzők száma: {len(feature_cols)}")

print("\n--- MÉLYTANULÁS REGRESSZIÓ (MLPRegressor) ---")
print(f"MAE: {mean_absolute_error(y_reg_test, y_reg_pred):.2f} €/tCO2")
print(f"R2:  {r2_score(y_reg_test, y_reg_pred):.4f}")

print("\n--- MÉLYTANULÁS OSZTÁLYOZÁS (MLPClassifier - Árirány) ---")
print(f"Accuracy: {accuracy_score(y_clf_test, mlp_clf_pred):.2%}")
print(classification_report(y_clf_test, mlp_clf_pred, zero_division=0))

print("\n--- RANDOM FOREST OSZTÁLYOZÁS (Árirány) ---")
print(f"Accuracy: {accuracy_score(y_clf_test, rf_clf_pred):.2%}")
print(classification_report(y_clf_test, rf_clf_pred, zero_division=0))


#  VIZUALIZÁCIÓ: KONFÚZIÓS MÁTRIXOK, JELLEMZŐFONTosság, ÁRBECSLÉS

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1) Mélytanulás (MLPClassifier) Konfúziós Mátrix
cm_mlp = confusion_matrix(y_clf_test, mlp_clf_pred)
sns.heatmap(cm_mlp, annot=True, fmt="d", cmap="Purples", ax=axes[0, 0], cbar=False)
axes[0, 0].set_title(
    "Konfúziós mátrix – Mélytanulás (MLPClassifier)",
    fontsize=12,
    fontweight="bold",
)
axes[0, 0].set_xlabel("Becsült irány (0: Csökken, 1: Nő)")
axes[0, 0].set_ylabel("Valós irány (0: Csökken, 1: Nő)")

# 2) Random Forest Konfúziós Mátrix
cm_rf = confusion_matrix(y_clf_test, rf_clf_pred)
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Blues", ax=axes[0, 1], cbar=False)
axes[0, 1].set_title(
    "Konfúziós mátrix – Random Forest",
    fontsize=12,
    fontweight="bold",
)
axes[0, 1].set_xlabel("Becsült irány (0: Csökken, 1: Nő)")
axes[0, 1].set_ylabel("Valós irány (0: Csökken, 1: Nő)")

# 3) Top 12 jellemzőfontosság (Random Forest)
importances = (
    pd.Series(rf_clf.feature_importances_, index=feature_cols)
    .sort_values(ascending=True)
    .tail(12)
)
importances.plot(kind="barh", ax=axes[1, 0], color="teal")
axes[1, 0].set_title(
    "Top 12 legfontosabb jellemző (EEX + Yahoo Finance)",
    fontsize=12,
    fontweight="bold",
)
axes[1, 0].set_xlabel("Relatív fontosság")

# Mélytanulás (MLPRegressor) valós vs. becsült ár a tesztidőszakon
test_dates = model_df["Date"].iloc[split_idx:]
axes[1, 1].plot(
    test_dates,
    y_reg_test.values,
    label="Valós aukciós ár (€/tCO2)",
    color="black",
    linewidth=1.5,
)
axes[1, 1].plot(
    test_dates,
    y_reg_pred,
    label="MLPRegressor becslés (€/tCO2)",
    color="crimson",
    linestyle="--",
    linewidth=1.5,
)
axes[1, 1].set_title(
    "Mélytanulás (MLPRegressor) árbecslése a tesztidőszakon",
    fontsize=12,
    fontweight="bold",
)
axes[1, 1].set_ylabel("Ár (€/tCO2)")
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("eex_yf_deeplearning_riport.png", dpi=300)
plt.show()
