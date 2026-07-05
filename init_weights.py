import random
import json
import os

INPUT_SIZE = 784
HIDDEN_SIZE = 64
OUTPUT_SIZE = 10

def init_weights():
    # He (Kaiming) initialization scale for W1
    scale1 = (2.0 / INPUT_SIZE) ** 0.5
    W1_flat = [round(random.gauss(0, scale1), 5) for _ in range(INPUT_SIZE * HIDDEN_SIZE)]
    b1 = [0.0] * HIDDEN_SIZE
    
    # Xavier initialization scale for W2
    scale2 = (1.0 / HIDDEN_SIZE) ** 0.5
    W2_flat = [round(random.gauss(0, scale2), 5) for _ in range(HIDDEN_SIZE * OUTPUT_SIZE)]
    b2 = [0.0] * OUTPUT_SIZE
    
    weights_js_content = f"""// This file is initialized with random weights.
// Run train.py to train the network on MNIST and update this file with real weights.

const MODEL_WEIGHTS = {{
  input_size: {INPUT_SIZE},
  hidden_size: {HIDDEN_SIZE},
  output_size: {OUTPUT_SIZE},
  W1_flat: {json.dumps(W1_flat)},
  b1: {json.dumps(b1)},
  W2_flat: {json.dumps(W2_flat)},
  b2: {json.dumps(b2)}
}};
"""
    os.makedirs("web", exist_ok=True)
    with open(os.path.join("web", "weights.js"), "w") as f:
        f.write(weights_js_content)
    print("Random weights initialized successfully in web/weights.js!")
    
    # Also write JSON format
    weights_json_path = os.path.join("web", "model_weights.json")
    weights_json_content = {
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "output_size": OUTPUT_SIZE,
        "W1_flat": W1_flat,
        "b1": b1,
        "W2_flat": W2_flat,
        "b2": b2
    }
    with open(weights_json_path, "w") as f:
        json.dump(weights_json_content, f, indent=2)
    print(f"Random JSON weights initialized successfully in {weights_json_path}!")
    


if __name__ == "__main__":
    random.seed(42) # For reproducibility
    init_weights()
