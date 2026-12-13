from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


st.set_page_config(page_title="Telecom Customer Churn Predictor", page_icon="📶", layout="centered")
DATA_FILE = Path(__file__).parent / "telecom_churn_simulated_dataset.csv"
CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
]
NUMERICAL_FEATURES = [
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SupportCalls",
]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

@st.cache_resource
def load_data_and_train_model():
    """Load the included dataset and fit the churn model once per app session."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE.name}. Place it in the same folder as this app."
        )
    data = pd.read_csv(DATA_FILE)
    required = set(FEATURES + ["Churn"])
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    data = data.dropna(subset=FEATURES + ["Churn"]).copy()
    X = data[FEATURES].copy()
    y = pd.to_numeric(data["Churn"], errors="raise").astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            )
        ],
        remainder="passthrough",
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(X, y)

    categories = {
        column: sorted(data[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_FEATURES
    }
    numeric_limits = {
        column: (float(data[column].min()), float(data[column].max()))
        for column in NUMERICAL_FEATURES
    }
    return model, categories, numeric_limits

###BUILDING THE APPLICATION
st.title(":blue[📶 Telecom Customer Churn Predictor]")
with st.sidebar:
    st.sidebar.header("About this app")
    st.sidebar.write(
        """
        This app uses a Random Forest model to estimate whether a telecom customer
        may leave the service. Enter the customer's account and service details,
        then select **Predict churn** to view the prediction and estimated churn
        probability.

        The model is trained on simulated data for demonstration. Its predictions
        are estimates, not guarantees about an individual customer.
        """
    )

st.header('',divider='rainbow')

st.write(
    "Enter a customer's service details, then select **Predict churn** to see the model's estimate."
)

try:
    model, categories, numeric_limits = load_data_and_train_model()
except Exception as error:
    st.error(f"The model could not be prepared: {error}")
    st.stop()

st.subheader(":green[Customer details]")


with st.form("churn_prediction_form"):
    left, right = st.columns(2)

    with left:
        tenure_min, tenure_max = numeric_limits["Tenure"]
        tenure = st.number_input(
            "Tenure (months)",
            min_value=int(tenure_min),
            max_value=int(tenure_max),
            value=min(7, int(tenure_max)),
            step=1,
        )

        monthly_min, monthly_max = numeric_limits["MonthlyCharges"]
        monthly_charges = st.number_input(
            "Monthly charges",
            min_value=float(monthly_min),
            max_value=float(monthly_max),
            value=float(min(max(70.0, monthly_min), monthly_max)),
            step=1.0,
        )

        total_min, total_max = numeric_limits["TotalCharges"]
        total_charges = st.number_input(
            "Total charges",
            min_value=float(total_min),
            max_value=float(total_max),
            value=float(min(max(500.0, total_min), total_max)),
            step=10.0,
        )

        support_min, support_max = numeric_limits["SupportCalls"]
        support_calls = st.number_input(
            "Support calls",
            min_value=int(support_min),
            max_value=int(support_max),
            value=min(2, int(support_max)),
            step=1,
        )

    with right:
        contract = st.selectbox("Contract", categories["Contract"])
        internet_service = st.selectbox(
            "Internet service", categories["InternetService"]
        )
        payment_method = st.selectbox(
            "Payment method", categories["PaymentMethod"]
        )
        paperless_billing = st.selectbox(
            "Paperless billing", categories["PaperlessBilling"]
        )

        submitted = st.form_submit_button("Predict churn", type="primary", use_container_width=True)

    if submitted:
        customer = pd.DataFrame(
            [
                {
                    "Tenure": int(tenure),
                    "MonthlyCharges": float(monthly_charges),
                    "TotalCharges": float(total_charges),
                    "SupportCalls": int(support_calls),
                    "Contract": contract,
                    "InternetService": internet_service,
                    "PaymentMethod": payment_method,
                    "PaperlessBilling": paperless_billing,
                }
            ],
            columns=FEATURES,
        )
if submitted:
    prediction = int(model.predict(customer)[0])
    classes = list(model.named_steps["classifier"].classes_)
    churn_probability = float(
        model.predict_proba(customer)[0][classes.index(1)]
    )

    if prediction == 1:
        st.error(
            f"This customer is likely to churn. Estimated probability of churn: "
            f"**{churn_probability:.2f}** ({churn_probability:.0%})."
        )
    else:
        st.success(
            f"This customer is likely not churning. Estimated probability of churn: "
            f"**{churn_probability:.2f}** ({churn_probability:.0%})."
        )

    with st.expander("Review the values entered"):
        st.dataframe(customer, use_container_width=True, hide_index=True)

st.caption(
    "This demonstration is trained on the supplied simulated dataset. Its predictions "
    "are estimates, not certainty about an individual customer's future behavior."
)





