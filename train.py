import os
import urllib.request
import gzip
import numpy as np
import json

# Configuration
DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATA_DIR = "data"
NPZ_PATH = os.path.join(DATA_DIR, "mnist.npz")
WEIGHTS_JS_PATH = os.path.join("web", "weights.js")

# Network Hyperparameters
INPUT_SIZE = 784    # 28x28 images
HIDDEN_SIZE = 64    # Number of hidden neurons
OUTPUT_SIZE = 10    # Digits 0-9
LEARNING_RATE = 0.1
EPOCHS = 10
BATCH_SIZE = 64

def download_mnist():
    """Downloads the MNIST npz dataset if not already present."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")
    
    if not os.path.exists(NPZ_PATH):
        print(f"Downloading MNIST dataset from {DATA_URL}...")
        try:
            urllib.request.urlretrieve(DATA_URL, NPZ_PATH)
            print("Download completed successfully!")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print("MNIST dataset already downloaded.")

def load_data():
    """Loads and preprocesses MNIST dataset."""
    download_mnist()
    with np.load(NPZ_PATH) as data:
        x_train = data['x_train'] # Shape: (60000, 28, 28)
        y_train = data['y_train'] # Shape: (60000,)
        x_test = data['x_test']   # Shape: (10000, 28, 28)
        y_test = data['y_test']   # Shape: (10000,)
    
    # Preprocessing: Flatten 28x28 images to 784-dimensional vectors
    x_train = x_train.reshape(x_train.shape[0], -1) # Shape: (60000, 784)
    x_test = x_test.reshape(x_test.shape[0], -1)   # Shape: (10000, 784)
    
    # Normalize pixel values from [0, 255] to [0.0, 1.0]
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
    
    # Convert labels to one-hot encoding
    y_train_one_hot = np.eye(OUTPUT_SIZE)[y_train]
    y_test_one_hot = np.eye(OUTPUT_SIZE)[y_test]
    
    print(f"Training data shape: {x_train.shape}, labels: {y_train_one_hot.shape}")
    print(f"Testing data shape: {x_test.shape}, labels: {y_test_one_hot.shape}")
    
    return x_train, y_train_one_hot, x_test, y_test_one_hot, y_train, y_test

# --- Neural Network from Scratch ---

def relu(x):
    """Rectified Linear Unit activation function."""
    return np.maximum(0, x)

def relu_derivative(x):
    """Derivative of ReLU function for backpropagation."""
    return (x > 0).astype(np.float32)

def softmax(x):
    """Softmax activation function for probability distribution.
    Computes soft probabilities over columns or rows stably.
    """
    # Subtracting the max for numerical stability (prevents overflow)
    exp_shifted = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)

class NeuralNetwork:
    """A 2-Layer Neural Network (Multilayer Perceptron) implemented in NumPy."""
    def __init__(self, input_size, hidden_size, output_size):
        # He (Kaiming) Initialization for W1 (appropriate for ReLU)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        
        # Xavier Initialization for W2 (appropriate for Softmax)
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(1.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def forward(self, X):
        """Computes the forward pass.
        Z1 = X * W1 + b1
        A1 = ReLU(Z1)
        Z2 = A1 * W2 + b2
        A2 = Softmax(Z2)
        """
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = relu(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = softmax(self.Z2)
        return self.A2

    def backward(self, X, y_true):
        """Computes backpropagation to find gradients of loss w.r.t parameters."""
        m = X.shape[0]  # Batch size
        
        # Gradient of loss w.r.t Z2 (for cross-entropy + softmax, it simplifies beautifully to A2 - y_true)
        dZ2 = (self.A2 - y_true) / m
        
        # Gradients for Layer 2 parameters
        self.dW2 = np.dot(self.A1.T, dZ2)
        self.db2 = np.sum(dZ2, axis=0, keepdims=True)
        
        # Gradient of loss w.r.t hidden layer activation A1
        dA1 = np.dot(dZ2, self.W2.T)
        
        # Gradient of loss w.r.t pre-activation Z1
        dZ1 = dA1 * relu_derivative(self.Z1)
        
        # Gradients for Layer 1 parameters
        self.dW1 = np.dot(X.T, dZ1)
        self.db1 = np.sum(dZ1, axis=0, keepdims=True)

    def update_parameters(self, lr):
        """Updates the weights and biases using Gradient Descent."""
        self.W1 -= lr * self.dW1
        self.b1 -= lr * self.db1
        self.W2 -= lr * self.dW2
        self.b2 -= lr * self.db2

def calculate_accuracy(predictions, labels):
    """Computes accuracy from class predictions and actual labels."""
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(labels, axis=1)
    return np.mean(pred_classes == true_classes)

def calculate_loss(predictions, labels):
    """Computes Cross-Entropy loss."""
    # Clip predictions to prevent log(0)
    predictions = np.clip(predictions, 1e-15, 1.0 - 1e-15)
    return -np.sum(labels * np.log(predictions)) / labels.shape[0]

def train_and_export():
    # Load dataset
    x_train, y_train, x_test, y_test, y_train_labels, y_test_labels = load_data()
    
    # Initialize network
    print("\nInitializing model...")
    nn = NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
    
    num_samples = x_train.shape[0]
    
    print("\n--- Starting Training ---")
    for epoch in range(1, EPOCHS + 1):
        # Shuffle training data at the start of each epoch
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        x_train_shuffled = x_train[indices]
        y_train_shuffled = y_train[indices]
        
        # Mini-batch training
        epoch_loss = 0
        num_batches = int(np.ceil(num_samples / BATCH_SIZE))
        
        for b in range(num_batches):
            start = b * BATCH_SIZE
            end = min(start + BATCH_SIZE, num_samples)
            
            X_batch = x_train_shuffled[start:end]
            y_batch = y_train_shuffled[start:end]
            
            # Forward pass
            predictions = nn.forward(X_batch)
            
            # Calculate loss
            loss = calculate_loss(predictions, y_batch)
            epoch_loss += loss * (end - start)
            
            # Backward pass (compute gradients)
            nn.backward(X_batch, y_batch)
            
            # Update parameters
            nn.update_parameters(LEARNING_RATE)
            
        epoch_loss /= num_samples
        
        # Evaluate accuracy on training and test set
        train_preds = nn.forward(x_train)
        train_acc = calculate_accuracy(train_preds, y_train)
        
        test_preds = nn.forward(x_test)
        test_acc = calculate_accuracy(test_preds, y_test)
        test_loss = calculate_loss(test_preds, y_test)
        
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {epoch_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}%")
        
    print("\nTraining completed!")
    
    # Final evaluation
    test_preds = nn.forward(x_test)
    final_acc = calculate_accuracy(test_preds, y_test)
    print(f"Final Test Accuracy: {final_acc*100:.2f}%")
    
    # Export weights to JavaScript
    print(f"\nExporting weights to {WEIGHTS_JS_PATH}...")
    if not os.path.exists("web"):
        os.makedirs("web")
        print("Created web directory.")
        
    # Round parameters to 5 decimal places to reduce file size
    w1_rounded = np.round(nn.W1.flatten(), 5).tolist()
    b1_rounded = np.round(nn.b1.flatten(), 5).tolist()
    w2_rounded = np.round(nn.W2.flatten(), 5).tolist()
    b2_rounded = np.round(nn.b2.flatten(), 5).tolist()
    
    weights_js_content = f"""// This file is auto-generated by train.py
// It contains the weights and biases for the 2-layer Neural Network (784 -> 64 -> 10)
// trained on the MNIST dataset using NumPy.

const MODEL_WEIGHTS = {{
  input_size: {INPUT_SIZE},
  hidden_size: {HIDDEN_SIZE},
  output_size: {OUTPUT_SIZE},
  
  // W1 shape: (784, 64) flattened
  W1_flat: {json.dumps(w1_rounded)},
  
  // b1 shape: (64)
  b1: {json.dumps(b1_rounded)},
  
  // W2 shape: (64, 10) flattened
  W2_flat: {json.dumps(w2_rounded)},
  
  // b2 shape: (10)
  b2: {json.dumps(b2_rounded)}
}};
"""
    with open(WEIGHTS_JS_PATH, "w") as f:
        f.write(weights_js_content)
        
    print(f"Model exported successfully! File size: {os.path.getsize(WEIGHTS_JS_PATH) / 1024:.1f} KB")

    # Also export directly to model_weights.json to keep them synchronized
    weights_json_path = os.path.join("web", "model_weights.json")
    weights_json_content = {
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "output_size": OUTPUT_SIZE,
        "W1_flat": w1_rounded,
        "b1": b1_rounded,
        "W2_flat": w2_rounded,
        "b2": b2_rounded
    }
    with open(weights_json_path, "w") as f:
        json.dump(weights_json_content, f, indent=2)
    print(f"Model JSON weights exported successfully to {weights_json_path}!")



if __name__ == "__main__":
    # Seed for reproducibility
    np.random.seed(42)
    train_and_export()
