import os
import pandas as pd
import numpy as np

# ==========================================
# 📁 Chemins
# ==========================================
data_raw_path = r"C:\Users\sehle\Data_cleaning\data\raw\yellow_tripdata_2023-01.parquet"
data_cleaned_dir = r"C:\Users\sehle\Data_cleaning\data\cleaned"
report_dir = r"C:\Users\sehle\Data_cleaning\reports"

os.makedirs(data_cleaned_dir, exist_ok=True)
os.makedirs(report_dir, exist_ok=True)

# ==========================================
# 📥 Lecture des données
# ==========================================
print("⏳ Lecture des données en cours...")
df = pd.read_parquet(data_raw_path)
total_rows = len(df)
df_original = df.copy()
print(f"✅ Nombre total de lignes: {total_rows:,}")

# ==========================================
# 📊 Statistiques des données brutes (avant nettoyage)
# ==========================================
def print_stats(dataframe, label):
    print(f"\n{'='*50}")
    print(f"📊 Statistiques générales - {label}")
    print(f"{'='*50}")
    stats = {
        "Tarif de base (fare_amount)": dataframe["fare_amount"],
        "Total final (total_amount)": dataframe["total_amount"],
        "Distance (trip_distance)":   dataframe["trip_distance"],
        "Nombre de passagers (passenger_count)": dataframe["passenger_count"],
        "Pourboire (tip_amount)":     dataframe["tip_amount"],
    }
    rows = []
    for name, col in stats.items():
        row = {
            "Mesure"    : name,
            "Moyenne"   : round(col.mean(), 2),
            "Minimum"   : round(col.min(), 2),
            "Maximum"   : round(col.max(), 2),
            "Médiane"   : round(col.median(), 2),
            "Écart-type": round(col.std(), 2),
        }
        rows.append(row)
    stats_df = pd.DataFrame(rows)
    print(stats_df.to_string(index=False))
    return stats_df

stats_before = print_stats(df_original, "Avant nettoyage")

# ==========================================
# 🔍 Journal des erreurs détectées
# ==========================================
error_log = {}
error_details = {}

# ==========================================
# ❌ 1. Valeurs manquantes
# ==========================================
critical_cols = ["passenger_count", "trip_distance", "PULocationID",
                 "DOLocationID", "fare_amount", "total_amount",
                 "tpep_pickup_datetime", "tpep_dropoff_datetime"]

missing_mask = df[critical_cols].isnull().any(axis=1)
error_log["Valeurs manquantes dans colonnes critiques"] = missing_mask.sum()
error_details["Valeurs manquantes"] = df[missing_mask][critical_cols].isnull().sum().to_dict()
df = df[~missing_mask]

# ==========================================
# ❌ 2. Tarif négatif ou zéro
# ==========================================
fare_mask = df["fare_amount"] <= 0
error_log["Tarif négatif ou zéro"] = fare_mask.sum()
if fare_mask.sum() > 0:
    error_details["Tarif négatif"] = {
        "Valeur minimale" : df.loc[fare_mask, "fare_amount"].min(),
        "Valeur maximale" : df.loc[fare_mask, "fare_amount"].max(),
        "Moyenne"         : round(df.loc[fare_mask, "fare_amount"].mean(), 2),
    }
df = df[~fare_mask]

# ==========================================
# ❌ 3. Total final négatif ou zéro
# ==========================================
total_mask = df["total_amount"] <= 0
error_log["Total final négatif ou zéro"] = total_mask.sum()
df = df[~total_mask]

# ==========================================
# ❌ 4. Distance de trajet nulle ou négative
# ==========================================
dist_mask = df["trip_distance"] <= 0
error_log["Distance de trajet nulle ou négative"] = dist_mask.sum()
df = df[~dist_mask]

# ==========================================
# ❌ 5. Nombre de passagers incohérent
# ==========================================
pass_mask = (df["passenger_count"] <= 0) | (df["passenger_count"] > 6)
error_log["Nombre de passagers incohérent"] = pass_mask.sum()
if pass_mask.sum() > 0:
    error_details["Nombre de passagers incohérent"] = (
        df.loc[pass_mask, "passenger_count"].value_counts().to_dict()
    )
df = df[~pass_mask]

# ==========================================
# ❌ 6. Heure de dépose avant l'heure de prise
# ==========================================
df["tpep_pickup_datetime"]  = pd.to_datetime(df["tpep_pickup_datetime"])
df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"])

time_mask = df["tpep_dropoff_datetime"] <= df["tpep_pickup_datetime"]
error_log["Heure de dépose avant ou égale à l'heure de prise"] = time_mask.sum()
df = df[~time_mask]

# ==========================================
# ❌ 7. Courses hors janvier 2023
# ==========================================
date_mask = (
    (df["tpep_pickup_datetime"].dt.year  != 2023) |
    (df["tpep_pickup_datetime"].dt.month != 1)
)
error_log["Courses hors de janvier 2023"] = date_mask.sum()
if date_mask.sum() > 0:
    error_details["Courses hors du mois"] = (
        df.loc[date_mask, "tpep_pickup_datetime"].dt.to_period("M")
        .value_counts().to_dict()
    )
df = df[~date_mask]

# ==========================================
# ❌ 8. Total final non concordant avec ses composants
# ==========================================
df["calculated_total"] = (
    df["fare_amount"] +
    df["extra"].fillna(0) +
    df["mta_tax"].fillna(0) +
    df["tip_amount"].fillna(0) +
    df["tolls_amount"].fillna(0) +
    df["improvement_surcharge"].fillna(0) +
    df["congestion_surcharge"].fillna(0) +
    df["airport_fee"].fillna(0)
)
calc_mask = abs(df["total_amount"] - df["calculated_total"]) > 0.05
error_log["Total final non concordant avec ses composants"] = calc_mask.sum()
if calc_mask.sum() > 0:
    diff = abs(df.loc[calc_mask, "total_amount"] - df.loc[calc_mask, "calculated_total"])
    error_details["Différence totale"] = {
        "Différence minimale" : round(diff.min(), 2),
        "Différence maximale" : round(diff.max(), 2),
        "Différence moyenne"  : round(diff.mean(), 2),
    }
df = df[~calc_mask]
df.drop(columns=["calculated_total"], inplace=True)

# ==========================================
# ❌ 9. Pourboire avec paiement en espèces
# ==========================================
tip_cash_mask = (df["payment_type"] == 2) & (df["tip_amount"] > 0)
error_log["Pourboire enregistré avec paiement en espèces"] = tip_cash_mask.sum()
df.loc[df["payment_type"] == 2, "tip_amount"] = 0

# ==========================================
# 📊 Statistiques après nettoyage
# ==========================================
stats_after = print_stats(df, "Après nettoyage")

# ==========================================
# 📋 Impression du rapport complet
# ==========================================
cleaned_rows  = len(df)
deleted_rows  = total_rows - cleaned_rows
clean_pct     = (cleaned_rows / total_rows) * 100
deleted_pct   = (deleted_rows / total_rows) * 100

print(f"\n{'='*50}")
print("📋 Rapport filtre des erreurs de facturation - SMELEC")
print(f"{'='*50}")
print(f"  Nombre total de lignes originales : {total_rows:,}")
print(f"  Lignes nettoyées                  : {cleaned_rows:,}  ({clean_pct:.2f}%)")
print(f"  Lignes supprimées                 : {deleted_rows:,}  ({deleted_pct:.2f}%)")
print(f"\n{'─'*50}")
print("  Détail des erreurs détectées:")
print(f"{'─'*50}")

report_lines = []
report_lines.append("Rapport filtre des erreurs de facturation - SMELEC")
report_lines.append("="*50)
report_lines.append(f"Nombre total de lignes originales : {total_rows:,}")
report_lines.append(f"Lignes nettoyées                  : {cleaned_rows:,} ({clean_pct:.2f}%)")
report_lines.append(f"Lignes supprimées                 : {deleted_rows:,} ({deleted_pct:.2f}%)")
report_lines.append("")
report_lines.append("Détail des erreurs:")

for error_type, count in error_log.items():
    pct  = (count / total_rows) * 100
    line = f"  ❌ {error_type}: {count:,} lignes ({pct:.2f}%)"
    print(line)
    report_lines.append(line)

    # Détails supplémentaires
    key = error_type.split()[0]
    for detail_key, detail_val in error_details.items():
        if detail_key in error_type or error_type in detail_key:
            for k, v in (detail_val.items() if isinstance(detail_val, dict) else {}.items()):
                sub = f"      → {k}: {v}"
                print(sub)
                report_lines.append(sub)

# Statistiques comparatives
report_lines.append("")
report_lines.append("Statistiques générales - Avant nettoyage:")
report_lines.append(stats_before.to_string(index=False))
report_lines.append("")
report_lines.append("Statistiques générales - Après nettoyage:")
report_lines.append(stats_after.to_string(index=False))

# ==========================================
# 💾 Sauvegarde du rapport et des données
# ==========================================
report_path  = os.path.join(report_dir, "rapport_nettoyage.txt")
cleaned_path = os.path.join(data_cleaned_dir, "yellow_tripdata_2023-01_cleaned.parquet")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

df.to_parquet(cleaned_path, index=False)

print(f"\n{'='*50}")
print(f"📄 Rapport sauvegardé dans : {report_path}")
print(f"✅ Données sauvegardées dans : {cleaned_path}")
print("🎉 Processus terminé avec succès!")