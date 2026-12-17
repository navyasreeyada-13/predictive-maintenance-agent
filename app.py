
import streamlit as st
import joblib
import pandas as pd
import os
from dotenv import load_dotenv
from hindsight_client import Hindsight
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="Industrial Predictive Maintenance",
    page_icon="🏭",
    layout="wide"
)

# Load trained model
model = joblib.load("models/failure_model.joblib")

st.title("🏭 Intelligent Industrial Maintenance Agent")
st.caption("Predictive Analytics | Persistent Memory | AI Recommendations")

st.divider()

# Machine input section
st.subheader("Machine Sensor Information")

col1, col2 = st.columns(2)

with col1:
    machine_id = st.text_input("Machine ID", "M-101")
    machine_type = st.selectbox("Machine Type", ["L", "M", "H"])
    air_temp = st.number_input("Air Temperature (K)", 290.0, 310.0, 300.0)
    process_temp = st.number_input("Process Temperature (K)", 300.0, 320.0, 310.0)

with col2:
    speed = st.number_input("Rotational Speed (rpm)", 1000, 3000, 1500)
    torque = st.number_input("Torque (Nm)", 0.0, 100.0, 40.0)
    tool_wear = st.number_input("Tool Wear (min)", 0, 300, 100)

if st.button("Analyze Machine", type="primary"):

    # Prepare input
    data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    # Prediction
    prediction = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0][1])

    if probability < 0.30:
        risk = "LOW"
    elif probability < 0.60:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    st.divider()
    st.subheader("Prediction Results")

    c1, c2, c3 = st.columns(3)
    c1.metric("Failure Probability", f"{probability:.2%}")
    c2.metric("Risk Level", risk)
    c3.metric("Predicted Failure", "Yes" if prediction else "No")

    if risk == "HIGH":
        st.error("High predicted risk. Arrange prompt technician review.")
    elif risk == "MEDIUM":
        st.warning("Moderate predicted risk. Consider an inspection.")
    else:
        st.success("Low predicted risk. Continue routine monitoring.")

    # Connect to Hindsight
    try:
        memory_client = Hindsight(
            base_url=os.getenv("HINDSIGHT_BASE_URL"),
            api_key=os.getenv("HINDSIGHT_API_KEY")
        )

        bank_id = os.getenv("HINDSIGHT_BANK_ID")

        history = memory_client.recall(
            bank_id=bank_id,
            query=f"Previous failures, inspections and repairs for machine {machine_id}"
        )

        if history.results:
            history_text = "\n".join(
                memory.text for memory in history.results
            )
        else:
            history_text = "No previous maintenance history found."

        st.subheader("Previous Maintenance History")
        st.write(history_text)

        # Save current prediction
        memory_client.retain(
            bank_id=bank_id,
            content=(
                f"Machine {machine_id}: predicted failure "
                f"{prediction}, probability {probability:.2%}, "
                f"risk {risk}. This is a model prediction, "
                "not a confirmed failure."
            ),
            context="Industrial maintenance dashboard prediction"
        )

        st.success("Prediction saved to persistent memory.")

    except Exception as error:
        history_text = "Memory service unavailable."
        st.warning(f"Hindsight error: {error}")

    finally:
        if "memory_client" in locals():
            memory_client.close()

    # Generate Groq explanation
    try:
        groq_client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        prompt = f"""
        You are an industrial predictive maintenance assistant.

        Machine: {machine_id}
        Predicted failure: {prediction}
        Failure probability: {probability:.2%}
        Risk: {risk}

        Sensor readings: {data.to_dict(orient="records")}
        Previous maintenance history: {history_text}

        Explain the result and suggest practical inspection actions.
        Do not claim a failure is certain. Distinguish historical
        facts from recommendations. A technician must verify actions.
        """

        response = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_completion_tokens=1000
        )

        st.subheader("AI Maintenance Explanation")
        st.write(response.choices[0].message.content)

    except Exception as error:
        st.warning(f"Groq explanation unavailable: {error}")

st.divider()
st.caption("Prototype for decision support. Not a substitute for certified industrial safety procedures.")
