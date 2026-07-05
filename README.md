# DigitVision AI: Handwritten Digit Recognition System

An interactive machine learning system that recognizes handwritten digits (0–9) in real-time. This project features a high-fidelity web dashboard alongside a pure Python training script that implements a 2-layer Neural Network from scratch using only NumPy.

## Project Structure

```text
├── train.py            # Python training script (NumPy-based ML)
├── README.md           # Documentation and educational explanation
├── data/               # Downloaded MNIST dataset (created automatically)
└── web/                # Client-side web dashboard files
    ├── index.html      # Main visual interface & dashboard
    ├── style.css       # Custom dark mode stylesheet (glassmorphism)
    ├── script.js       # Drawing canvas logic, preprocessing, & JS inference
    └── weights.js      # Exported neural network weights (JSON-like format)
```

---

## Getting Started

### 1. Interactive Web Dashboard (No Install Required)
The web application is designed to be **serverless** and runs fully client-side.
1. Open the [web/index.html](file:///c:/Users/dipan/OneDrive/Documents/project/web/index.html) file directly in any web browser (double-click it, or drag it into your browser).
2. **Draw on the Canvas** using your mouse or touch screen. The model will predict the digit in real-time.
3. **Upload an Image** by dragging & dropping a PNG or JPG file into the upload zone. It will automatically detect light backgrounds, invert them, preprocess, and classify.
4. Check the **Image Preprocessing** card to see the 28x28 grayscale preview grid showing exactly what the neural network receives.

### 2. Training the Model (Python)
If you want to train the model yourself or experiment with parameters:
1. Install Python 3 and NumPy:
   ```bash
   pip install numpy
   ```
2. Run the training script:
   ```bash
   python train.py
   ```
3. The script will:
   - Download the MNIST database (`mnist.npz`) from TensorFlow's public repository.
   - Train a 2-layer Multilayer Perceptron (MLP) for 10 epochs.
   - Export the trained weights (rounded to 5 decimal places) to [web/weights.js](file:///c:/Users/dipan/OneDrive/Documents/project/web/weights.js) automatically.

---

## How It Works: Under the Hood

### 1. Preprocessing Pipeline
MNIST digits were collected as centered 28x28 grayscale images. To ensure high accuracy, the input image must be preprocessed identically:
- **Grayscaling**: Compresses RGB channels to a single luminance channel:
  $$Y = 0.299R + 0.587G + 0.114B$$
- **Downsampling**: Draws the high-res canvas (280x280) onto an offscreen 28x28 buffer canvas using bicubic scaling.
- **Normalization**: Scales pixel values from standard byte integers `[0, 255]` to floats `[0.0, 1.0]`.
- **Bounding Box Centering (Center of Mass)**: Computes the spatial center of gravity (mass) of the active pixels and translates the digit to the exact center of the 28x28 canvas. This is critical because user drawings are rarely perfectly centered, and off-center digits confuse MLP models trained on centered MNIST data.
- **Background Inversion**: If an uploaded image has a light background (detected via corner luminance), it is automatically inverted because the neural network is trained on black backgrounds with white digits.

### 2. Neural Network Architecture
The network is a **Multilayer Perceptron (MLP)** with one hidden layer:
- **Input Layer**: 784 neurons (representing the flattened 28x28 pixels).
- **Hidden Layer**: 64 neurons with Rectified Linear Unit (ReLU) activation.
- **Output Layer**: 10 neurons (representing digits 0–9) with Softmax activation.

#### Mathematical Equations (Forward Pass)
For a given input vector $X \in \mathbb{R}^{1 \times 784}$:
1. **Hidden Layer Activation**:
   $$Z_1 = X \cdot W_1 + B_1$$
   $$A_1 = \text{ReLU}(Z_1) = \max(0, Z_1)$$
   *Where $W_1 \in \mathbb{R}^{784 \times 64}$ and $B_1 \in \mathbb{R}^{1 \times 64}$.*

2. **Output Layer Activation**:
   $$Z_2 = A_1 \cdot W_2 + B_2$$
   $$A_2 = \text{Softmax}(Z_2) = \frac{e^{Z_2}}{\sum_{k=0}^{9} e^{Z_{2,k}}}$$
   *Where $W_2 \in \mathbb{R}^{64 \times 10}$, $B_2 \in \mathbb{R}^{1 \times 10}$, and $A_2$ represents the probability distribution.*

### 3. Backpropagation and Training
The Python script `train.py` trains these parameters ($W_1, B_1, W_2, B_2$) using mini-batch gradient descent:
- **Loss Function**: Cross-Entropy Loss:
  $$L = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=0}^{9} Y_{i,k} \log(A_{2,i,k})$$
- **Gradient Calculation**:
  - Output error: $dZ_2 = A_2 - Y_{true}$
  - Weights 2 gradient: $dW_2 = A_1^T \cdot dZ_2$
  - Biases 2 gradient: $db_2 = \sum dZ_2$
  - Hidden activation error: $dA_1 = dZ_2 \cdot W_2^T$
  - Hidden error: $dZ_1 = dA_1 \odot \text{ReLU}'(Z_1)$
  - Weights 1 gradient: $dW_1 = X^T \cdot dZ_1$
  - Biases 1 gradient: $db_1 = \sum dZ_1$
- **Parameter Updates**:
  $$\theta \leftarrow \theta - \alpha \cdot d\theta$$
  *Where $\alpha$ is the learning rate ($0.1$).*
