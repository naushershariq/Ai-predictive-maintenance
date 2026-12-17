
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

# ==========================================
# 2. LOAD SAVED MODEL
# ==========================================

@st.cache_resource
def load_model():
    try:
        return joblib.load("best_pipeline.pkl")

    except FileNotFoundError:
        st.error("Model file not found. Please run main.py first.")
        st.stop()

    except Exception as e:
        st.error(f"Unable to load the model: {e}")
        st.stop()


model = load_model()

# ==========================================
# 3. DASHBOARD TITLE
# ==========================================

st.title("⚙️ AI-Powered Predictive Maintenance System")

st.write(
    "Predict potential machine failures using "
    "machine operating conditions and a trained "
    "Random Forest model."
)

st.divider()

# ==========================================
# 4. MACHINE INPUT FORM
# ==========================================

st.subheader("Enter Machine Details")

with st.form("machine_input_form"):

    col1, col2 = st.columns(2)

    with col1:

        machine_type = st.selectbox(
            "Machine Type",
            ["H", "L", "M"]
        )

        air_temp = st.number_input(
            "Air Temperature [K]",
            min_value=0.0,
            value=None,
            placeholder="Enter air temperature"
        )

        process_temp = st.number_input(
            "Process Temperature [K]",
            min_value=0.0,
            value=None,
            placeholder="Enter process temperature"
        )

    with col2:

        rotational_speed = st.number_input(
            "Rotational Speed [rpm]",
            min_value=0,
            value=None,
            placeholder="Enter rotational speed"
        )

        torque = st.number_input(
            "Torque [Nm]",
            min_value=0.0,
            value=None,
            placeholder="Enter torque"
        )

        tool_wear = st.number_input(
            "Tool Wear [min]",
            min_value=0,
            value=None,
            placeholder="Enter tool wear"
        )

    submitted = st.form_submit_button(
        "Predict Machine Condition",
        use_container_width=True
    )

# ==========================================
# 5. VALIDATE INPUTS AND PREDICT
# ==========================================

if submitted:

    # Reset previous prediction status
    st.session_state["prediction_completed"] = False

    if None in [
        air_temp,
        process_temp,
        rotational_speed,
        torque,
        tool_wear
    ]:

        st.error("Please enter all machine measurements.")

    elif (
        air_temp <= 0
        or process_temp <= 0
        or rotational_speed <= 0
        or torque < 0
        or tool_wear < 0
    ):

        st.error("Please enter valid machine measurements.")

    else:

        try:

            # ==========================================
            # 6. CREATE INPUT DATAFRAME
            # ==========================================

            input_data = pd.DataFrame([{
                "Type": machine_type,
                "Air temperature [K]": air_temp,
                "Process temperature [K]": process_temp,
                "Rotational speed [rpm]": rotational_speed,
                "Torque [Nm]": torque,
                "Tool wear [min]": tool_wear
            }])

            # ==========================================
            # 7. PREDICT MACHINE FAILURE
            # ==========================================

            prediction = model.predict(input_data)

            failure_class_index = list(model.classes_).index(1)

            failure_probability = model.predict_proba(
                input_data
            )[0][failure_class_index]

            # Mark prediction as successful
            st.session_state["prediction_completed"] = True

            # ==========================================
            # 8. DISPLAY PREDICTION RESULTS
            # ==========================================

            st.divider()

            st.subheader("Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                if prediction[0] == 1:

                    st.error("⚠️ Potential Machine Failure Predicted")

                else:

                    st.success("✅ No Machine Failure Predicted")

            with result_col2:

                st.metric(
                    "Estimated Failure Probability",
                    f"{failure_probability * 100:.2f}%"
                )

            st.progress(float(failure_probability))

            st.caption(
                "This probability is a model estimate, "
                "not a guarantee of actual machine condition."
            )

            # ==========================================
            # 9. MACHINE INPUT SUMMARY
            # ==========================================

            st.divider()

            st.subheader("Machine Input Summary")

            summary = pd.DataFrame({

                "Parameter": [
                    "Machine Type",
                    "Air Temperature [K]",
                    "Process Temperature [K]",
                    "Rotational Speed [rpm]",
                    "Torque [Nm]",
                    "Tool Wear [min]"
                ],

                "Value": [
                    machine_type,
                    air_temp,
                    process_temp,
                    rotational_speed,
                    torque,
                    tool_wear
                ]

            })

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            with st.expander("View Raw Model Input"):

                st.dataframe(
                    input_data,
                    use_container_width=True
                )

        except Exception as e:

            st.session_state["prediction_completed"] = False

            st.error(
                f"Unable to generate prediction. Please check the model and inputs. Error: {e}"
            )

# ==========================================
# 10. MODEL PERFORMANCE
# ==========================================

st.divider()

st.subheader("Model Performance")

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("Accuracy", "97.70%")
metric2.metric("Failure Precision", "66.67%")
metric3.metric("Failure Recall", "64.71%")
metric4.metric("Failure F1-Score", "65.67%")

st.caption(
    "Metrics are calculated from the tuned Random Forest "
    "evaluation on the project's test dataset."
)

# ==========================================
# 11. MACHINE SENSOR OVERVIEW
# ==========================================

if st.session_state.get("prediction_completed", False):

    st.divider()

    st.subheader("Machine Sensor Overview")

    st.write(
        "Visual overview of the machine operating "
        "conditions entered for prediction."
    )

    # Display sensor values
    sensor_col1, sensor_col2, sensor_col3 = st.columns(3)

    sensor_col1.metric(
        "Air Temperature",
        f"{air_temp:.1f} K"
    )

    sensor_col2.metric(
        "Process Temperature",
        f"{process_temp:.1f} K"
    )

    sensor_col3.metric(
        "Rotational Speed",
        f"{rotational_speed} rpm"
    )

    sensor_col4, sensor_col5, sensor_col6 = st.columns(3)

    sensor_col4.metric(
        "Torque",
        f"{torque:.1f} Nm"
    )

    sensor_col5.metric(
        "Tool Wear",
        f"{tool_wear} min"
    )

    sensor_col6.metric(
        "Machine Type",
        machine_type
    )

    # Sensor readings chart
    st.write("### Sensor Readings")

    sensor_data = pd.DataFrame({

        "Sensor": [
            "Air Temperature",
            "Process Temperature",
            "Rotational Speed",
            "Torque",
            "Tool Wear"
        ],

        "Reading": [
            air_temp,
            process_temp,
            rotational_speed,
            torque,
            tool_wear
        ]

    })

    st.bar_chart(
        sensor_data,
        x="Sensor",
        y="Reading"
    )

    st.caption(
        "Sensor values are displayed in their original units. "
        "The chart is for visualization and does not compare "
        "measurements on a common physical scale."
    )

# ==========================================
# 12. FEATURE IMPORTANCE ANALYSIS
# ==========================================

st.divider()

st.subheader("Feature Importance Analysis")

st.write(
    "This chart shows the relative importance of "
    "each machine parameter in the trained "
    "Random Forest model."
)

try:

    rf_classifier = model.named_steps["classifier"]

    feature_names = (
        model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": rf_classifier.feature_importances_

    })

    importance_df["Feature"] = (
        importance_df["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    importance_df["Feature"] = importance_df["Feature"].replace({

        "Type_H": "Machine Type",
        "Type_L": "Machine Type",
        "Type_M": "Machine Type"

    })

    importance_df = (
        importance_df
        .groupby("Feature", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Machine Parameters")

    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Feature importance indicates how the Random Forest "
        "uses features for its predictions. It does not establish "
        "causation or guarantee that a feature causes machine failure."
    )

except Exception as e:

    st.error(f"Unable to display feature importance: {e}")

# ==========================================
# 13. CONFUSION MATRIX VISUALIZATION
# ==========================================

st.divider()

st.subheader("Confusion Matrix")

st.write(
    "This matrix shows how accurately the model "
    "classifies normal machines and potential failures."
)

try:

    cm = joblib.load("confusion_matrix.pkl")

    if cm.shape != (2, 2):
        raise ValueError("Unexpected confusion matrix dimensions.")

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(
        cm,
        interpolation="nearest"
    )

    fig.colorbar(image, ax=ax)

    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=16
            )

    ax.set_title("Machine Failure Classification")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Normal", "Failure"])
    ax.set_yticklabels(["Normal", "Failure"])

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Correct predictions appear on the diagonal. "
        "Off-diagonal values represent incorrect predictions."
    )

except FileNotFoundError:

    st.error(
        "Confusion matrix file not found. Please run main.py first."
    )

except Exception as e:

    st.error(f"Unable to display confusion matrix: {e}")
