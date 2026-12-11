import pandas as pd
import pickle
import json
import numpy as np

# Custom function → loads dataset + does preprocessing (cleaning)
from utils import load_and_clean_data

from sklearn.model_selection import train_test_split

#  normalizes features
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    silhouette_score,
    adjusted_rand_score
)

# silhouette_score - clustering quality
# adjusted_rand_score - cluster vs true label comparison


import matplotlib.pyplot as plt

# ================= LOAD DATA =================
df = load_and_clean_data("data/crop.csv")

print("\nClass Distribution:\n")
# helps check balance of dataset
print(df['label'].value_counts())

# Shuffles dataset randomly
df = df.sample(frac=1).reset_index(drop=True)

X = df.drop("label", axis=1)
y = df["label"]

# ================= SCALING =================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ================= PCA =================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\nPCA Variance Ratio:", pca.explained_variance_ratio_)

# ================= ELBOW METHOD (BEST K) =================
wsse = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, random_state=42)
    km.fit(X_scaled)
    wsse.append(km.inertia_)

plt.figure()
plt.plot(range(1, 11), wsse, marker='o')
plt.title("Elbow Method (Optimal K)")
plt.xlabel("K")
plt.ylabel("WSSE")
plt.grid()
plt.savefig("model/elbow_plot.png")  # 🔥 THIS FIXES YOUR ERROR
plt.close()


# ================= KMEANS =================
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

sil_score = silhouette_score(X_scaled, clusters)
ari_score = adjusted_rand_score(y, clusters)

print("\nSilhouette Score:", sil_score)
print("ARI Score:", ari_score)

df['Cluster'] = clusters

# ================= TRAIN TEST =================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ================= MODELS =================
rf = RandomForestClassifier(n_estimators=200, random_state=42)
dt = DecisionTreeClassifier(random_state=42)

rf.fit(X_train, y_train)
dt.fit(X_train, y_train)



import shap
import os

# ================= SHAP EXPLAINABILITY =================
explainer = shap.TreeExplainer(rf)

# take small sample for speed
X_sample = X_train[:100]

shap_values = explainer.shap_values(X_sample)

# Save SHAP values for later use in app
os.makedirs("model", exist_ok=True)
np.save("model/shap_values.npy", shap_values)
np.save("model/shap_sample.npy", X_sample)

print("✅ SHAP values saved")

# ================= EVALUATION =================
rf_pred = rf.predict(X_test)
dt_pred = dt.predict(X_test)

print("\nRandom Forest Accuracy:", accuracy_score(y_test, rf_pred))
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("\nClassification Report:\n", classification_report(y_test, rf_pred))

# ================= FEATURE IMPORTANCE =================
feature_importance = rf.feature_importances_
features = X.columns

fi_df = pd.DataFrame({
    "Feature": features,
    "Importance": feature_importance
}).sort_values(by="Importance", ascending=False)

fi_df.to_csv("model/feature_importance.csv", index=False)

# ================= MODEL METRICS SAVE =================
model_results = {
    "Random Forest Accuracy": float(accuracy_score(y_test, rf_pred)),
    "Decision Tree Accuracy": float(accuracy_score(y_test, dt_pred)),
    "Silhouette Score": float(sil_score),
    "Adjusted Rand Index": float(ari_score)
}

with open("model/model_results.json", "w") as f:
    json.dump(model_results, f)

# ================= ERROR ANALYSIS =================
errors = pd.DataFrame({
    "Actual": y_test,
    "Predicted": rf_pred
})

confused = errors[errors["Actual"] != errors["Predicted"]]
confusion_summary = confused.groupby(["Actual", "Predicted"]).size().reset_index(name="count")

confusion_summary.to_csv("model/error_analysis.csv", index=False)

# ================= DATA QUALITY =================
data_quality = {
    "missing_values": int(df.isnull().sum().sum()),
    "is_balanced": bool(df['label'].value_counts().nunique() == 1),
    "total_records": int(len(df))
}

with open("model/data_quality.json", "w") as f:
    json.dump(data_quality, f)

# ================= SAVE MODELS =================
pickle.dump(rf, open("model/model.pkl", "wb"))
pickle.dump(scaler, open("model/scaler.pkl", "wb"))
pickle.dump(pca, open("model/pca.pkl", "wb"))
pickle.dump(kmeans, open("model/kmeans.pkl", "wb"))

print("\n✅ Training Completed & All Artifacts Saved!")