import streamlit as st
import pandas as pd
import numpy as np
import os
import requests
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="AutoValue | Used Car Valuation",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_car_data.csv"
MODEL_PATH = BASE_DIR / "src" / "best_car_price_model.pkl"

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8001/predict"
)

HISTORY_API_URL = os.getenv(
    "HISTORY_API_URL",
    "http://127.0.0.1:8001/history"
)

DEFAULT_ERROR_PCT = 0.18


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


try:
    df = load_data(DATA_PATH)

except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()


def get_options(column):
    return sorted(df[column].dropna().astype(str).unique().tolist())


OWNER_ORDER = [
    "Test Drive Car",
    "First Owner",
    "Second Owner",
    "Third Owner",
    "Fourth & Above Owner"
]


def get_owner_options():
    present = set(get_options("owner"))
    ordered = [o for o in OWNER_ORDER if o in present]
    return ordered + sorted(present - set(ordered))


def most_common_index(options, column):
    return options.index(str(df[column].mode()[0]))


UNIT_BY_FUEL = (
    df.groupby("fuel")["mileage_unit"]
    .agg(lambda s: s.mode()[0])
    .to_dict()
)


# ---------------------------------------------------------
# Model Evaluation
# ---------------------------------------------------------
@st.cache_data
def get_model_evaluation(data_path, model_path):

    evaluation_df = pd.read_csv(data_path)

    X = evaluation_df.drop(
        columns=["selling_price", "name", "torque", "year"],
        errors="ignore"
    )

    y = evaluation_df["selling_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = joblib.load(model_path)

    predictions = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
        "samples": len(y_test)
    }

    actual_predicted = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": predictions
    })

    preprocessor = model.named_steps["preprocessor"]
    random_forest = model.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = random_forest.feature_importances_

    feature_importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    return metrics, actual_predicted, feature_importance


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #172b3a;
        --muted: #667887;
        --line: #e3e9ed;
        --surface: #ffffff;
        --page: #f5f7f8;
        --accent: #147d75;
        --accent-dark: #10665f;
        --soft-accent: #e8f4f1;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: var(--page);
        color: var(--ink);
    }

    .block-container {
        max-width: 1120px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, p, label,
    [data-testid="stMarkdownContainer"] {
        color: var(--ink);
    }

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.3rem 0 1.15rem 0;
        margin-bottom: 1.4rem;
        border-bottom: 1px solid var(--line);
    }

    .wordmark {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.18rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: var(--ink);
    }

    .wordmark-icon {
        display: inline-flex;
        width: 34px;
        height: 34px;
        align-items: center;
        justify-content: center;
        border-radius: 9px;
        background: var(--accent);
        color: white;
        font-size: 0.95rem;
        font-weight: 800;
    }

    .topbar-note {
        color: var(--muted);
        font-size: 0.82rem;
    }

    .intro {
        padding: 1.6rem 0 1.5rem 0;
        border-bottom: 1px solid var(--line);
        margin-bottom: 1.6rem;
    }

    .intro-kicker {
        color: var(--accent);
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1.1px;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }

    .intro h1 {
        color: var(--ink);
        font-size: clamp(2rem, 3.5vw, 2.75rem);
        line-height: 1.15;
        font-weight: 800;
        letter-spacing: -1.5px;
        margin: 0 0 0.65rem 0;
    }

    .intro p {
        color: var(--muted);
        font-size: 0.98rem;
        line-height: 1.65;
        max-width: 650px;
        margin: 0;
    }

    .section-title {
        color: var(--ink);
        font-size: 1.2rem;
        font-weight: 750;
        letter-spacing: -0.3px;
        margin: 0 0 0.25rem 0;
    }

    .section-copy {
        color: var(--muted);
        font-size: 0.88rem;
        margin-bottom: 1rem;
    }

    div[data-testid="stForm"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.35rem 1.4rem 1.2rem 1.4rem;
        box-shadow: 0 3px 14px rgba(20, 43, 58, 0.035);
    }

    .field-heading {
        color: var(--accent);
        font-size: 0.82rem;
        font-weight: 750;
        letter-spacing: 0.25px;
        text-transform: uppercase;
        border-bottom: 1px solid var(--line);
        padding-bottom: 0.65rem;
        margin-bottom: 0.9rem;
    }

    label, .stSelectbox label, .stNumberInput label {
        color: #344b5b !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
    }

    div[data-baseweb="select"] > div,
    div[data-testid="stNumberInput"] input {
        background: #ffffff !important;
        color: var(--ink) !important;
        border: 1px solid #d6e0e5 !important;
        border-radius: 8px !important;
        min-height: 42px;
    }

    div[data-testid="stNumberInput"] button {
        color: var(--ink) !important;
    }

    div[data-testid="stFormSubmitButton"] button {
        background: var(--accent);
        color: #ffffff;
        border: 1px solid var(--accent);
        border-radius: 8px;
        min-height: 46px;
        width: 100%;
        font-size: 0.94rem;
        font-weight: 700;
        transition: background 0.15s ease;
    }

    div[data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: var(--accent-dark);
        color: #ffffff;
        border-color: var(--accent-dark);
    }

    .result-card {
        margin-top: 1.25rem;
        padding: 1.6rem 1.5rem;
        background: var(--soft-accent);
        border: 1px solid #c8e3dc;
        border-radius: 12px;
        text-align: center;
    }

    .result-caption {
        color: #42645e;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
    }

    .result-value {
        color: #126d64;
        font-size: clamp(2rem, 4vw, 2.8rem);
        font-weight: 800;
        letter-spacing: -1px;
        margin: 0.35rem 0;
    }

    .result-footnote {
        color: #55736d;
        font-size: 0.82rem;
    }

    .disclaimer {
        color: var(--muted);
        font-size: 0.78rem;
        line-height: 1.5;
        margin-top: 0.7rem;
    }

    .footer {
        border-top: 1px solid var(--line);
        margin-top: 2.5rem;
        padding-top: 1rem;
        color: #82919b;
        font-size: 0.76rem;
        text-align: center;
    }

    #MainMenu, footer {visibility: hidden;}
    [data-testid="stHeaderActionElements"] {display: none;}
    header[data-testid="stHeader"] {display: none;}
    [data-testid="stToolbar"] {display: none;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Header and introduction
# ---------------------------------------------------------
st.markdown(
    """
    <div class="topbar">
        <div class="wordmark">
            <span class="wordmark-icon">AV</span>
            <span>AutoValue</span>
        </div>
        <div class="topbar-note">Used car price estimator</div>
    </div>

    <div class="intro">
        <div class="intro-kicker">Vehicle valuation</div>
        <h1>Find your car's estimated value.</h1>
        <p>
            Enter the vehicle details below to get an estimated resale price.
            The estimate is generated from a machine learning model trained
            on used-car listing data.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Navigation tabs
# ---------------------------------------------------------
prediction_tab, history_tab, performance_tab = st.tabs(
    [
        "🚘 Price Prediction",
        "📋 Prediction History",
        "📊 Model Performance"
    ]
)


# =========================================================
# TAB 1: PRICE PREDICTION
# =========================================================
with prediction_tab:

    st.markdown(
        '<div class="section-title">Vehicle details</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-copy">Add the specifications as accurately as possible.</div>',
        unsafe_allow_html=True
    )

    with st.form("car_prediction_form"):

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:

            st.markdown(
                '<div class="field-heading">Vehicle information</div>',
                unsafe_allow_html=True
            )

            transmission_options = get_options("transmission")
            seller_options = get_options("seller_type")

            brand = st.selectbox(
                "Car brand",
                get_options("brand"),
                index=None,
                placeholder="Select brand"
            )

            fuel = st.selectbox(
                "Fuel type",
                get_options("fuel"),
                index=None,
                placeholder="Select fuel type"
            )

            transmission = st.selectbox(
                "Transmission",
                transmission_options,
                index=most_common_index(transmission_options, "transmission")
            )

            seller_type = st.selectbox(
                "Seller type",
                seller_options,
                index=most_common_index(seller_options, "seller_type")
            )

        with col2:

            st.markdown(
                '<div class="field-heading">Usage & mileage</div>',
                unsafe_allow_html=True
            )

            owner_options = get_owner_options()

            owner = st.selectbox(
                "Ownership",
                owner_options,
                index=most_common_index(owner_options, "owner")
            )

            car_age = st.number_input(
                "Car age (years)",
                min_value=0,
                max_value=50,
                value=int(df["car_age"].median()),
                step=1
            )

            km_driven = st.number_input(
                "Kilometres driven (km)",
                min_value=1,
                max_value=int(df["km_driven"].max()),
                value=max(1, int(df["km_driven"].median())),
                step=1000
            )

            mileage = st.number_input(
                "Mileage (kmpl; km/kg for CNG/LPG)",
                min_value=0.0,
                value=float(df["mileage"].median()),
                step=0.1,
                format="%.1f"
            )

        with col3:

            st.markdown(
                '<div class="field-heading">Engine & performance</div>',
                unsafe_allow_html=True
            )

            engine = st.number_input(
                "Engine capacity (CC)",
                min_value=float(df["engine"].min()),
                max_value=float(df["engine"].max()),
                value=float(df["engine"].median()),
                step=50.0,
                format="%.0f"
            )

            max_power = st.number_input(
                "Maximum power (BHP)",
                min_value=float(df["max_power"].min()),
                max_value=float(df["max_power"].max()),
                value=float(df["max_power"].median()),
                step=1.0,
                format="%.2f"
            )

            torque_nm = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                value=float(df["torque_nm"].median()),
                step=1.0,
                format="%.2f"
            )

            seats = st.number_input(
                "Number of seats",
                min_value=1.0,
                max_value=20.0,
                value=float(df["seats"].median()),
                step=1.0,
                format="%.0f"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        submitted = st.form_submit_button("Estimate selling price")

    if submitted and (brand is None or fuel is None):

        st.error("Please select both a car brand and a fuel type.")

    elif submitted:

        car_data = {
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats,
            "torque_nm": torque_nm,
            "car_age": car_age,
            "brand": brand,
            "mileage_unit": UNIT_BY_FUEL[fuel],
        }

        try:

            with st.spinner("Calculating estimated value..."):

                response = requests.post(
                    API_URL,
                    json=car_data,
                    timeout=30
                )

            if response.ok:

                result = response.json()

                price = float(result["predicted_selling_price"])

                error_pct = float(
                    result.get("error_pct", DEFAULT_ERROR_PCT)
                )

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-caption">Estimated selling price</div>
                        <div class="result-value">₹{price:,.0f}</div>
                        <div class="result-footnote">
                            Likely range:
                            ₹{price * (1 - error_pct):,.0f}
                            –
                            ₹{price * (1 + error_pct):,.0f}
                            &nbsp;·&nbsp; Random Forest model
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<div class="disclaimer">This is an indicative model estimate, not a guaranteed '
                    'selling price. Actual resale value can vary based on vehicle condition, '
                    'location, service history and market demand.</div>',
                    unsafe_allow_html=True,
                )

                if result.get("saved_to_history"):
                    st.success("Prediction successfully saved to history.")
                else:
                    st.warning(
                        "Prediction generated, but it could not be saved to history."
                    )

                youngest = int(df["car_age"].min())

                if car_age < youngest:
                    st.warning(
                        f"The model was trained on cars aged {youngest}+ years, "
                        f"so a {car_age}-year-old car is estimated as a "
                        f"{youngest}-year-old one. Treat this price as a rough guide."
                    )

            else:

                st.error(
                    f"Prediction failed (HTTP {response.status_code}): "
                    f"{response.text}"
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to the prediction API. "
                "Ensure FastAPI is running on port 8001."
            )

        except requests.exceptions.Timeout:

            st.error("The request timed out. Please try again.")

        except (
            requests.exceptions.RequestException,
            ValueError,
            KeyError
        ) as exc:

            st.error(f"Unable to generate the prediction: {exc}")


# =========================================================
# TAB 2: PREDICTION HISTORY
# =========================================================
with history_tab:

    st.markdown(
        '<div class="section-title">Prediction History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-copy">View your recently saved car valuations.</div>',
        unsafe_allow_html=True
    )

    if st.button("🔄 Refresh History"):
        st.rerun()

    try:

        with st.spinner("Loading prediction history..."):

            history_response = requests.get(
                HISTORY_API_URL,
                timeout=30
            )

        if history_response.ok:

            history_data = history_response.json().get("history", [])

            if history_data:

                history_df = pd.DataFrame(history_data)

                history_df["created_at"] = pd.to_datetime(
                    history_df["created_at"],
                    errors="coerce",
                    utc=True
                ).dt.tz_convert("Asia/Kolkata").dt.strftime(
                    "%d %b %Y, %I:%M %p"
                )

                history_df["predicted_price"] = (
                    history_df["predicted_price"]
                    .apply(lambda price: f"₹{float(price):,.0f}")
                )

                display_columns = {
                    "created_at": "Date & Time",
                    "brand": "Car Brand",
                    "car_age": "Car Age",
                    "fuel": "Fuel",
                    "transmission": "Transmission",
                    "km_driven": "KM Driven",
                    "predicted_price": "Estimated Price"
                }

                history_df = history_df[
                    list(display_columns.keys())
                ].rename(columns=display_columns)

                st.dataframe(
                    history_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    f"Showing the {len(history_df)} most recent predictions."
                )

            else:

                st.info(
                    "No predictions saved yet. "
                    "Generate your first car valuation!"
                )

        else:

            st.error(
                f"Unable to load prediction history "
                f"(HTTP {history_response.status_code})."
            )

    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to FastAPI. "
            "Make sure the backend is running on port 8001."
        )

    except requests.exceptions.RequestException as exc:

        st.error(f"Unable to load prediction history: {exc}")


# =========================================================
# TAB 3: MODEL PERFORMANCE
# =========================================================
with performance_tab:

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-copy">Evaluation of the trained Random Forest model on unseen test data.</div>',
        unsafe_allow_html=True
    )

    try:

        with st.spinner("Evaluating the machine learning model..."):

            metrics, actual_predicted, feature_importance = (
                get_model_evaluation(
                    str(DATA_PATH),
                    str(MODEL_PATH)
                )
            )

        # Performance metric cards
        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            st.metric(
                "Mean Absolute Error (MAE)",
                f"₹{metrics['MAE']:,.0f}"
            )

        with metric2:
            st.metric(
                "Root Mean Squared Error (RMSE)",
                f"₹{metrics['RMSE']:,.0f}"
            )

        with metric3:
            st.metric(
                "R² Score",
                f"{metrics['R2']:.4f}"
            )

        st.caption(
            f"Evaluation performed on {metrics['samples']:,} test samples."
        )

        st.markdown("---")

        # Actual vs Predicted graph
        st.markdown("### Actual vs Predicted Prices")

        st.write(
            "This graph compares the actual selling prices with "
            "the prices predicted by the Random Forest model. "
            "Points closer to the diagonal line indicate more accurate predictions."
        )

        fig1, ax1 = plt.subplots(figsize=(10, 5))

        ax1.scatter(
            actual_predicted["Actual Price"],
            actual_predicted["Predicted Price"],
            alpha=0.45
        )

        min_price = min(
            actual_predicted["Actual Price"].min(),
            actual_predicted["Predicted Price"].min()
        )

        max_price = max(
            actual_predicted["Actual Price"].max(),
            actual_predicted["Predicted Price"].max()
        )

        ax1.plot(
            [min_price, max_price],
            [min_price, max_price],
            linestyle="--",
            linewidth=2,
            label="Perfect prediction"
        )

        ax1.set_xlabel("Actual Selling Price (₹)")
        ax1.set_ylabel("Predicted Selling Price (₹)")
        ax1.set_title("Actual vs Predicted Car Prices")
        ax1.legend()
        ax1.grid(alpha=0.2)

        st.pyplot(fig1)
        plt.close(fig1)

        st.markdown("---")

        # Feature importance graph
        st.markdown("### Feature Importance")

        st.write(
            "Feature importance shows which input variables contributed "
            "most to the Random Forest model's predictions."
        )

        plot_features = feature_importance.sort_values(
            by="Importance",
            ascending=True
        )

        fig2, ax2 = plt.subplots(figsize=(10, 7))

        ax2.barh(
            plot_features["Feature"],
            plot_features["Importance"]
        )

        ax2.set_xlabel("Importance Score")
        ax2.set_ylabel("Features")
        ax2.set_title("Top 15 Important Features")
        ax2.grid(axis="x", alpha=0.2)

        st.pyplot(fig2)
        plt.close(fig2)

        st.markdown("---")

        st.markdown("### Understanding the metrics")

        st.markdown(
            """
            - **MAE:** Average absolute difference between actual and predicted prices.
            - **RMSE:** Measures prediction error while penalizing larger errors more heavily.
            - **R² Score:** Measures how much variation in car prices is explained by the model.
            """
        )

        st.info(
            "An R² score of approximately 0.916 means the model explains "
            "about 91.6% of the variation in selling prices on this test set. "
            "It does not mean that 91.6% of predictions are exactly correct."
        )

    except FileNotFoundError:

        st.error(
            "Model file or dataset not found. "
            "Check that the saved model exists inside the src folder."
        )

    except Exception as exc:

        st.error(f"Unable to load model performance: {exc}")


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        AutoValue &nbsp;·&nbsp; Used Car Price Prediction
        &nbsp;·&nbsp; Streamlit and FastAPI
    </div>
    """,
    unsafe_allow_html=True,
)