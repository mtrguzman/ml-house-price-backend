import numpy as np

class LinearRegressionScratch:
    def __init__(self):
        # Initialize model parameters (weight and bias)
        # These will be learned during training
        self.w = 0.0
        self.b = 0.0

    def predict(self, x):
        # The model: price = w * size + b
        return self.w * x + self.b

    def train(self, X, y, lr=0.0000001, epochs=10000):
        # Basic gradient descent training loop
        # X = input values (sizes)
        # y = target values (prices)
        n = len(X)

        for epoch in range(epochs):
            # Compute model predictions
            y_pred = self.predict(X)

            # Compute gradients of the loss (MSE) w.r.t. w and b
            dw = (-2/n) * np.sum((y - y_pred) * X)
            db = (-2/n) * np.sum(y - y_pred)

            # Update parameters in the opposite direction of the gradient
            self.w -= lr * dw
            self.b -= lr * db

        # Return learned parameters
        return self.w, self.b