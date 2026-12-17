from ai_explainer import explain_maintenance
import os
import joblib
import pandas as pd
from dotenv import load_dotenv
from hindsight_client import Hindsight

load_dotenv()

# Load trained prediction model
model = joblib.load("models/failure_model.joblib")

# Connect to Hindsight
client = Hindsight(
    base_url=os.getenv("HINDSIGHT_BASE_URL"),
    api_key=os.getenv("HINDSIGHT_API_KEY")
)

bank_id = os.getenv("HINDSIGHT_BANK_ID")

try:
    print("\n=== INDUSTRIAL MAINTENANCE AGENT ===")

    machine_id = input("Enter machine ID: ")

    machine_type = input("Machine type (L, M, H): ").upper()
    air_temp = float(input("Air temperature [K]: "))
    process_temp = float(input("Process temperature [K]: "))
    speed = float(input("Rotational speed [rpm]: "))
    torque = float(input("Torque [Nm]: "))
    tool_wear = float(input("Tool wear [min]: "))

    # Prepare machine readings
    data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    # Predict failure
    prediction = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0][1])

    if probability < 0.30:
        risk = "LOW"
    elif probability < 0.60:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    print("\n=== PREDICTION ===")
    print("Machine:", machine_id)
    print("Failure prediction:", prediction)
    print(f"Failure probability: {probability:.2%}")
    print("Risk level:", risk)

    # Retrieve previous maintenance history
    history = client.recall(
        bank_id=bank_id,
        query=f"Previous failures, inspections and repairs for machine {machine_id}"
    )
    # Convert retrieved memories into text
    if history.results:
        history_text = "\n".join(
            memory.text for memory in history.results
        )
    else:
        history_text = "No previous maintenance history found."

# Prepare current machine readings
    readings = f"""
    Air temperature: {air_temp} K
    Process temperature: {process_temp} K
    Rotational speed: {speed} rpm
    Torque: {torque} Nm
    Tool wear: {tool_wear} minutes
    """

# Generate AI explanation using Groq
    print("\n=== AI MAINTENANCE EXPLANATION ===")

    explanation = explain_maintenance(
        machine_id=machine_id,
        probability=probability,
        risk=risk,
        history=history_text,
        readings=readings
    )

    print(explanation)

    print("\n=== PREVIOUS MAINTENANCE HISTORY ===")

    if history.results:
        for memory in history.results:
            print("-", memory.text)
    else:
        print("No previous maintenance history found.")

    # Save this prediction for future reference
    memory_text = (
        f"Machine {machine_id}: "
        f"Air temperature {air_temp} K, "
        f"process temperature {process_temp} K, "
        f"rotational speed {speed} rpm, "
        f"torque {torque} Nm, "
        f"tool wear {tool_wear} minutes. "
        f"Predicted failure: {prediction}. "
        f"Failure probability: {probability:.2%}. "
        f"Risk level: {risk}. "
        "This is a model prediction, not a confirmed failure."
    )

    client.retain(
        bank_id=bank_id,
        content=memory_text,
        context="Industrial predictive maintenance model prediction",
        metadata={"machine_id": machine_id, "risk": risk}
    )

    print("\nNew prediction saved to Hindsight memory!")

except Exception as error:
    print("\nAgent error:", error)

finally:
    client.close()
