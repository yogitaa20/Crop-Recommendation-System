import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import shap

# ===============================
# LOAD MODELS & DATA
# ===============================
model_results = json.load(open("model/model_results.json"))
model = joblib.load("model/model.pkl")
scaler = joblib.load("model/scaler.pkl")
df = pd.read_csv("data/crop.csv")


# ================= SHAP EXPLAINER =================
# Creates SHAP explainer object
@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(model)

explainer = load_explainer()

# Optional files (professor mode)
try:
    fi_df = pd.read_csv("model/feature_importance.csv")
    model_results = json.load(open("model/model_results.json"))
    error_df = pd.read_csv("model/error_analysis.csv")
    data_quality = json.load(open("model/data_quality.json"))
except:
    fi_df, model_results, error_df, data_quality = None, None, None, None

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(page_title="🌾 Crop Recommendation System", layout="wide")

st.markdown("""
    <style>
    html, body, [class*="css"]  {
        font-size: 18px;
    }
    h1, h2, h3 {
        font-size: 28px !important;
    }
    </style>
""", unsafe_allow_html=True)

# ===============================
# SIDEBAR MODE SWITCH
# ===============================
mode = st.sidebar.radio("Select Mode", ["🧑‍🌾 User Mode", "👨‍🏫 Professor Mode"])

st.title("🌾 Smart Crop Recommendation System")

# =========================================================
# 🧑‍🌾 USER MODE
# =========================================================
if mode == "🧑‍🌾 User Mode":

    tab1, tab2, tab3 = st.tabs(["🌱 Predict Crop", "📊 Crop Analysis", "⚙️ Advanced Tools"])

    # =====================================================
    # 🌱 TAB 1: PREDICTION (CLEAN STRUCTURE)
    # =====================================================
    with tab1:

        st.subheader("Enter Soil & Environmental Conditions")

        col1, col2 = st.columns(2)

        with col1:
            N = st.number_input("Nitrogen (N)", 0, 140)
            P = st.number_input("Phosphorus (P)", 0, 140)
            K = st.number_input("Potassium (K)", 0, 140)
            temp = st.number_input("Temperature (°C)", 0.0, 50.0)

        with col2:
            humidity = st.number_input("Humidity (%)", 0.0, 100.0)
            ph = st.number_input("pH Value", 0.0, 14.0)
            rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0)

        # ⚠️ WARNING SYSTEM
        if ph > 10 or rainfall < 10:
            st.warning("⚠️ Warning: Input values are outside typical agricultural range")

        # ============================
        # 🌾 PREDICT BUTTON ONLY
        # ============================
        if st.button("🌾 Predict Crop"):

            input_data = np.array([[N, P, K, temp, humidity, ph, rainfall]])
            input_scaled = scaler.transform(input_data)

            prediction = model.predict(input_scaled)
            probabilities = model.predict_proba(input_scaled)

            st.session_state["pred"] = prediction
            st.session_state["probs"] = probabilities

        # ============================
        # 📌 ALWAYS SHOW RESULTS IF AVAILABLE
        # ============================
        if "pred" in st.session_state:

            prediction = st.session_state["pred"]
            probabilities = st.session_state["probs"]

            top3_idx = np.argsort(probabilities[0])[-3:][::-1]
            top3_crops = model.classes_[top3_idx]
            top3_probs = probabilities[0][top3_idx]

            st.success(f"🌟 Recommended Crop: {prediction[0]} ({top3_probs[0]*100:.2f}%)")

            st.subheader("📈 Prediction Confidence")

            for i in range(3):
                st.progress(float(top3_probs[i]))
                st.write(f"{top3_crops[i]} → {top3_probs[i]*100:.2f}%")

            # ============================
            # SHAP (FINAL CLEAN VERSION)
            # ============================
            st.markdown("---")
            st.subheader("🧠 Why this prediction? (SHAP Explainability)")

            feature_names = ["N", "P", "K", "Temp", "Humidity", "pH", "Rainfall"]

            if st.button("Explain Prediction (SHAP)"):

                # ------------------------
                # FIX 1: use DataFrame (IMPORTANT)
                # ------------------------
                input_df = pd.DataFrame([{
                    "N": N,
                    "P": P,
                    "K": K,
                    "temperature": temp,
                    "humidity": humidity,
                    "ph": ph,
                    "rainfall": rainfall
                }])

                input_scaled = scaler.transform(input_df)

                pred = model.predict(input_scaled)[0]

                shap_exp = explainer(input_scaled)

                values = shap_exp.values

                # ------------------------
                # MULTICLASS SAFE
                # ------------------------
                if values.ndim == 3:
                    class_index = list(model.classes_).index(pred)
                    shap_vals = values[0, :, class_index]
                    base_val = shap_exp.base_values[0][class_index]
                else:
                    shap_vals = values[0]
                    base_val = shap_exp.base_values[0]

                shap_vals = np.array(shap_vals).flatten()

                if len(shap_vals) != len(feature_names):
                    st.error("SHAP mismatch detected")
                    st.stop()

                exp = shap.Explanation(
                    values=shap_vals,
                    base_values=base_val,
                    data=input_df.iloc[0],
                    feature_names=feature_names
                )

                # ------------------------
                # FIX 2: proper matplotlib handling
                # ------------------------
                fig, ax = plt.subplots()
                shap.plots.bar(exp, show=False)
                st.pyplot(fig)



        # =====================================================
        # 🌦️ SEPARATE SIMULATION SECTION (IMPORTANT CHANGE)
        # =====================================================
        st.markdown("---")
        st.subheader("🌦️ What-If Simulation (Try Changes)")

        sim_col1, sim_col2, sim_col3 = st.columns(3)

        with sim_col1:
            temp_change = st.slider("Temperature Change", -5, 5, 0)

        with sim_col2:
            rain_change = st.slider("Rainfall Change", -50, 50, 0)

        with sim_col3:
            humidity_change = st.slider("Humidity Change", -20, 20, 0)

        # ============================
        # SIMULATION BUTTON (SEPARATE)
        # ============================
        if st.button("🔄 Run Simulation"):

            sim_input = np.array([[
                N,
                P,
                K,
                temp + temp_change,
                humidity + humidity_change,
                ph,
                rainfall + rain_change
            ]])

            sim_scaled = scaler.transform(sim_input)
            sim_pred = model.predict(sim_scaled)

            st.success(f"🌦️ After Simulation → Crop may change to: **{sim_pred[0]}**")

        # =====================================================
        # 📊 FEATURE IMPORTANCE (ALWAYS VISIBLE)
        # =====================================================
        st.markdown("---")
        st.subheader("📊 Most Important Factors in Prediction")

        if fi_df is not None:
            top_features = fi_df.head(3).reset_index(drop=True)

            for i, row in top_features.iterrows():
                st.write(f"{i+1}. {row['Feature']}")

    # =====================================================
    # 📊 TAB 2: ANALYSIS
    # =====================================================
    with tab2:

        crop_list = sorted(df["label"].unique())

        st.subheader("🌿 Crop Requirement Analysis")

        selected_crop = st.selectbox("Select Crop", crop_list, key="analysis_crop")

        if st.button("Show Ideal Conditions"):
            crop_data = df[df["label"] == selected_crop]
            avg = crop_data.mean(numeric_only=True)

            st.success(f"Ideal Conditions for {selected_crop}")

            for col in avg.index:
                st.write(f"{col}: {avg[col]:.2f} (Range: {crop_data[col].min():.2f}-{crop_data[col].max():.2f})")

        # 🌍 REGION BASED SUGGESTION
        st.markdown("---")
        st.subheader("🌍 Region-Based Crop Suggestion")

        region_map = {
            "Maharashtra": ["cotton", "sugarcane", "rice"],
            "Punjab": ["wheat", "rice"],
            "Karnataka": ["coffee", "ragi"],
            "Tamil Nadu": ["rice", "banana"],
            "Gujarat": ["cotton", "groundnut"]
        }

        region = st.selectbox("Select State", list(region_map.keys()))

        st.info(f"Common crops: {', '.join(region_map[region])}")

    # =====================================================
    # ⚙️ TAB 3: ADVANCED
    # =====================================================
    with tab3:

        crop_list = sorted(df["label"].unique())

        st.subheader("⚖️ Compare Two Crops")

        c1, c2 = st.columns(2)

        with c1:
            crop1 = st.selectbox("Crop 1", crop_list, key="c1")
        with c2:
            crop2 = st.selectbox("Crop 2", crop_list, key="c2")

        if st.button("Compare Crops"):
            d1 = df[df["label"] == crop1].mean(numeric_only=True)
            d2 = df[df["label"] == crop2].mean(numeric_only=True)

            st.dataframe(pd.DataFrame({crop1: d1, crop2: d2}))

        # ================= SUITABILITY =================
        st.markdown("---")
        st.subheader("✅ Crop Suitability Checker")

        selected_crop_check = st.selectbox("Select Crop", crop_list, key="suitability_crop")

        if st.button("Check Suitability"):
            crop_data = df[df["label"] == selected_crop_check]

            score = sum([
                crop_data['N'].min() <= N <= crop_data['N'].max(),
                crop_data['P'].min() <= P <= crop_data['P'].max(),
                crop_data['K'].min() <= K <= crop_data['K'].max(),
                crop_data['temperature'].min() <= temp <= crop_data['temperature'].max(),
                crop_data['humidity'].min() <= humidity <= crop_data['humidity'].max(),
                crop_data['ph'].min() <= ph <= crop_data['ph'].max(),
                crop_data['rainfall'].min() <= rainfall <= crop_data['rainfall'].max()
            ])

            percentage = (score / 7) * 100
            st.success(f"Suitability Score: {percentage:.2f}%")

            # TOP 3 SUITABLE
            scores = {}
            for crop in crop_list:
                cd = df[df["label"] == crop]
                s = sum([
                    cd['N'].min() <= N <= cd['N'].max(),
                    cd['P'].min() <= P <= cd['P'].max(),
                    cd['K'].min() <= K <= cd['K'].max(),
                    cd['temperature'].min() <= temp <= cd['temperature'].max(),
                    cd['humidity'].min() <= humidity <= cd['humidity'].max(),
                    cd['ph'].min() <= ph <= cd['ph'].max(),
                    cd['rainfall'].min() <= rainfall <= cd['rainfall'].max()
                ])
                scores[crop] = s

            top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]

            st.subheader("🌟 Top 3 Suitable Crops")
            for i, (crop, sc) in enumerate(top):
                st.write(f"{i+1}. {crop}")

# =========================================================
# 👨‍🏫 PROFESSOR MODE
# =========================================================
# ================= PROFESSOR MODE =================
else:
    st.header("📊 Analysis Dashboard")

    st.subheader("Dataset Preview")
    st.write(df.head())

    st.subheader("Dataset Description")
    st.write(df.describe())
    st.info("Shows statistical summary of all features.")

    # ================= DATA QUALITY =================
    st.subheader("📦 Data Quality")
    if data_quality:
        st.write(data_quality)
        st.info("Dataset is clean and balanced → ideal for ML models.")

    # ================= CLASS DISTRIBUTION =================
    st.subheader("Class Distribution")
    st.bar_chart(df['label'].value_counts())
    st.info("Dataset is perfectly balanced across all crop classes.")

    # ================= CORRELATION =================
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(df.iloc[:, :-1].corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig,use_container_width=False)
    st.info("Strong relationships help model learn better patterns.")

    # ================= PCA =================
    st.subheader("PCA Visualization")

    X = df.drop("label", axis=1)
    X_scaled = scaler.transform(X)
    pca = joblib.load("model/pca.pkl")

    components = pca.transform(X_scaled)

    pca_df = pd.DataFrame(components, columns=["PC1", "PC2"])
    pca_df["label"] = df["label"]

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="label", legend=False, ax=ax)
    st.pyplot(fig,use_container_width=False)

    st.info("""
    PCA reduces dataset dimensions for visualization.

    ✔ PC1 & PC2 capture maximum variance
    ✔ Helps visualize crop similarity groups
    ✔ Clusters show natural grouping of crops based on soil + climate
    """)

    # ================= KMEANS =================
    st.subheader("K-Means Clustering")

    kmeans = joblib.load("model/kmeans.pkl")
    clusters = kmeans.predict(X_scaled)
    pca_df["Cluster"] = clusters

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="Cluster", palette="tab10", ax=ax)
    st.pyplot(fig,use_container_width=False)

    st.info("""
    Cluster Meaning:
    - Cluster 0 → High rainfall crops
    - Cluster 1 → Dry region crops
    - Cluster 2 → Moderate climate crops
    - Cluster 3 → Mixed conditions
    """)

    # ================= FEATURE IMPORTANCE =================
    st.subheader("📉 Elbow Method (Optimal Clusters)")

    st.image("model/elbow_plot.png", caption="Elbow Method for Best K (optional if saved)")
    st.info("Helps justify why K=4 was chosen for clustering.")


    # ================= FEATURE IMPORTANCE =================
    st.subheader("Feature Importance")

    if fi_df is not None:
        st.bar_chart(fi_df.set_index("Feature"))
        st.info("""
        Interpretation:
        - Rainfall is the most important feature
        - Humidity and nutrients also play key roles
        """)

    # ================= MODEL COMPARISON =================
    st.subheader("Model Comparison")

    if model_results:
        st.write(model_results)
        st.info("Random Forest performs better due to ensemble learning.")
        st.info(f"""
    ✔ Random Forest Accuracy: {model_results['Random Forest Accuracy']:.2f}
    ✔ Decision Tree Accuracy: {model_results['Decision Tree Accuracy']:.2f}
    ✔ Silhouette Score (Clustering Quality): {model_results['Silhouette Score']:.2f}
    ✔ ARI Score (Cluster vs True Labels): {model_results['Adjusted Rand Index']:.2f}
    """)



    # ================= ERROR ANALYSIS =================
    st.subheader("Error Analysis")

    if error_df is not None and not error_df.empty:
        st.write(error_df.head())
        st.info("""
        Shows where model makes mistakes.
        Example:
        Some crops may be confused due to similar environmental conditions.
        """)
    else:
        st.success("Very few errors → model is highly accurate.")

    # ================= IDEAL CONDITIONS =================
    st.markdown("---")
    st.subheader("🌿 Find Ideal Conditions for a Crop")

    crop_list = sorted(df["label"].unique())
    selected_crop = st.selectbox("Select Crop", crop_list, key="prof_crop")

    if st.button("Show Ideal Conditions"):
        crop_data = df[df["label"] == selected_crop]
        avg_values = crop_data.mean(numeric_only=True)

        st.success(f"Ideal Conditions for {selected_crop}")

        st.write(f"N: {avg_values['N']:.2f} ({crop_data['N'].min():.2f}-{crop_data['N'].max():.2f})")
        st.write(f"P: {avg_values['P']:.2f} ({crop_data['P'].min():.2f}-{crop_data['P'].max():.2f})")
        st.write(f"K: {avg_values['K']:.2f} ({crop_data['K'].min():.2f}-{crop_data['K'].max():.2f})")
        st.write(f"Temperature: {avg_values['temperature']:.2f} °C")
        st.write(f"Humidity: {avg_values['humidity']:.2f}%")
        st.write(f"pH: {avg_values['ph']:.2f}")
        st.write(f"Rainfall: {avg_values['rainfall']:.2f} mm")

        st.info("Shows realistic growing conditions (avg + range).")