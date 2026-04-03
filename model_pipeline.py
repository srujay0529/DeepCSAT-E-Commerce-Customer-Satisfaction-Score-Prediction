# model_pipeline.py

import joblib
import numpy as np

print("Starting CSAT prediction pipeline...\n")

# -------------------------------------------------
# Load trained model and scaler
# -------------------------------------------------
print("Loading trained model...")
model = joblib.load("models/random_forest_model.pkl")

print("Loading scaler...")
scaler = joblib.load("models/scaler.pkl")

print("Model and scaler loaded successfully.\n")


def predict_csat(data):
    """
    Predict Customer Satisfaction (CSAT) score.

    Parameters
    ----------
    data : array-like
        Input features for prediction.

    Returns
    -------
    prediction : array
        Predicted CSAT score
    """

    print("Received input data:", data)

    # Convert input to numpy array
    data = np.array(data)
    print("Converted to numpy array:", data)

    # Scale input using saved scaler
    print("Scaling input data...")
    data_scaled = scaler.transform(data)
    print("Scaled data:", data_scaled)

    # Predict using trained model
    print("Running prediction...")
    prediction = model.predict(data_scaled)

    print("Prediction completed.")

    return prediction


# -------------------------------------------------
# Test block
# -------------------------------------------------
if __name__ == "__main__":

    print("\nTesting CSAT Prediction Pipeline...\n")

    # Model expects 90 features
    sample_data = np.zeros((1, 90))   # create dummy input with 90 features

    print("Sample input shape:", sample_data.shape)

    result = predict_csat(sample_data)

    print("\nFinal Predicted CSAT Score:", result[0])
    print("\nPipeline executed successfully.")