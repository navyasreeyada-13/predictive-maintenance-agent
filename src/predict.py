
import joblib
import pandas as pd

# Load the trained ML model
model = joblib.load("models/failure_model.joblib")

def predict_machine_failure(
    machine_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear
):
    # Prepare machine sensor data
    machine_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    # Predict failure
    prediction = model.predict(machine_data)[0]

    # Get failure probability
    probability = model.predict_proba(machine_data)[0][1]

    # Classify risk
    if probability < 0.30:
        risk = "LOW"
        recommendation = "Continue normal monitoring."

    elif probability < 0.60:
        risk = "MEDIUM"
        recommendation = "Schedule a machine inspection."

    else:
        risk = "HIGH"
        recommendation = "Arrange an urgent maintenance inspection."

    print("\n===== MACHINE HEALTH REPORT =====")
    print("Failure prediction:", prediction)
    print("Failure probability:", round(probability * 100, 2), "%")
    print("Risk level:", risk)
    print("Recommendation:", recommendation)


# Example sensor readings
if __name__ == "__main__":
    predict_machine_failure(
        machine_type="M",
        air_temperature=300,
        process_temperature=310,
        rotational_speed=1500,
        torque=45,
        tool_wear=200
    )
