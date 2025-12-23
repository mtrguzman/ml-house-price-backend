import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or restrict to your GitHub Pages domain later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Determine the directory where this script lives
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build the full path to weights.npy
weights_path = os.path.join(script_dir, "weights.npy")

# Load the trained model parameters (w and b)
# This allows the API to make predictions without retraining
w, b = np.load(weights_path)

@app.get("/predict")
def predict(size: float):
    # Apply the linear model to compute the predicted price
    price = w * size + b

    # Return the result as JSON
    return {"size": size, "predicted_price": price}