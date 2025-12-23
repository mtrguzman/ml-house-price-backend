import os
import numpy as np
import pandas as pd
from model import LinearRegressionScratch

# Load the dataset from CSV into memory
# X = house sizes, y = house prices
# Determine the absolute path of the directory where THIS script lives.
# This ensures the script can always find data.csv even if you run it
# from a different working directory.
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build the full path to data.csv by joining the script directory
# with the filename. This makes the path independent of where
# the user runs "python3 train.py".

csv_path = os.path.join(script_dir, "data.csv")

# Load the dataset using the constructed absolute path

df = pd.read_csv(csv_path)
X = df["size"].values
y = df["price"].values

# Create the model and train it using gradient descent
model = LinearRegressionScratch()
w, b = model.train(X, y)

print("Training complete")
print("Weight:", w)
print("Bias:", b)

# Save the learned parameters so the API can load them later
np.save("weights.npy", np.array([w, b]))