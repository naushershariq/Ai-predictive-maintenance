
import joblib
import pandas as pd

# Load the complete ML pipeline
model = joblib.load("best_pipeline.pkl")

print("\n===== MACHINE FAILURE PREDICTION =====")

# Get machine information
machine_type = input("Enter Machine Type (L, M, H): ").upper()

air_temp = float(input("Enter Air Temperature [K]: "))
process_temp = float(input("Enter Process Temperature [K]: "))
rotational_speed = float(input("Enter Rotational Speed [rpm]: "))
torque = float(input("Enter Torque [Nm]: "))
tool_wear = float(input("Enter Tool Wear [min]: "))

# Prepare input data
input_data = pd.DataFrame([{
    "Type": machine_type,
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

# Predict machine condition
prediction = model.predict(input_data)

# Get probability of machine failure
failure_index = list(model.classes_).index(1)

failure_probability = model.predict_proba(
    input_data
)[0][failure_index]

print("\n========== PREDICTION RESULT ==========")

if prediction[0] == 1:
    print("WARNING: Machine Failure Predicted!")
else:
    print("Machine is Predicted to Operate Normally.")

print(
    f"Estimated Failure Probability: "
    f"{failure_probability * 100:.2f}%"
)
