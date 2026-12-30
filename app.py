
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🎗️")

st.title("🎗️ Breast Cancer Prediction")
st.write("Logistic Regression Machine Learning Model")
st.warning("Academic demonstration only. This tool is not for medical diagnosis.")

@st.cache_resource
def train_model():
    df = pd.read_csv("breast_cancer_data.csv")

    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    y = df["diagnosis"].astype(str).str.lower().map({
        "benign": 0, "malignant": 1, "b": 0, "m": 1
    })

    X = df.drop(columns=["diagnosis", "id"], errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")

    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=5000))
    ])

    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    return model, X.columns.tolist(), X.median(), accuracy

try:
    model, features, defaults, accuracy = train_model()

    st.success("Model trained successfully!")
    st.metric("Test Accuracy", f"{accuracy:.2%}")

    st.subheader("Enter tumour measurements")
    st.caption("Use the default example values or enter measurements.")

    with st.form("prediction_form"):
        values = {}
        for feature in features:
            values[feature] = st.number_input(
                feature,
                value=float(defaults[feature]),
                format="%.4f"
            )

        submitted = st.form_submit_button("Predict")

    if submitted:
        input_df = pd.DataFrame([values])
        prediction = int(model.predict(input_df)[0])
        probability = model.predict_proba(input_df)[0][1]

        if prediction == 1:
            st.error("Model prediction: Malignant")
        else:
            st.success("Model prediction: Benign")

        st.write(f"Model-estimated malignant probability: {probability:.2%}")

except Exception as e:
    st.error(f"Application error: {e}")
    st.info("Check that breast_cancer_data.csv is present in the repository.")
