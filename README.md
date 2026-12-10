# Neural Network From Scratch

This project was built for learning. It demonstrates neural network fundamentals step by step using NumPy, Pygame visualizations, and a PyTorch MNIST example.

The project is organized from simple math to a working hand-written digit recognizer:

- Forward propagation
- Sigmoid activation
- Mean squared error
- Backpropagation
- Gradient descent
- A hidden-layer neural network
- Interactive Pygame visualizations
- MNIST digit classification with PyTorch

## What is Included

| File | Purpose |
|---|---|
| `network.py` | NumPy functions for forward propagation, activation, loss, backpropagation, and weight updates |
| `train.py` | Small NumPy training example using a sample input and target |
| `visualizer.py` | Interactive 3D-style visualization of an XOR/XNOR neural network |
| `train_mnist.py` | Trains a small fully connected network on MNIST |
| `draw_predict.py` | Lets you draw a digit and receive predictions from the trained MNIST model |
| `mnist_model.pt` | Saved PyTorch model weights |
| `REPORT.md` | Detailed learning notes and explanations |

## Requirements

- Python 3
- NumPy
- Pygame
- PyTorch
- torchvision

Install the Python packages with:

```powershell
py -m pip install numpy pygame torch torchvision
```

## Quick Start

Open a terminal in the project folder.

### 1. Try a basic training loop

```powershell
py train.py
```

This uses NumPy to train a small network and print the loss every 100 epochs.

### 2. Run the neural network visualizer

```powershell
py visualizer.py
```

The visualizer trains a network to solve a four-sample XOR/XNOR problem.

Controls:

- `1` to `4`: Select an input sample
- `Space`: Pause or resume training
- `R`: Reset the network
- Mouse drag: Rotate the network

### 3. Train the MNIST model

```powershell
py train_mnist.py
```

The script trains for five epochs and saves the result to `mnist_model.pt`.

The MNIST files are already included under `data/MNIST/raw/`. The script will use the local data when available.

### 4. Draw and predict a digit

```powershell
py draw_predict.py
```

Draw a digit from `0` to `9` on the black canvas. The model updates the predicted digit and probability bars as you draw.

Controls:

- Mouse drag: Draw
- `C`, `Space`, or `Backspace`: Clear the canvas

## How the NumPy Network Works

The core process is:

1. Multiply inputs by weights and add a bias.
2. Apply an activation function.
3. Compare the output with the target using loss.
4. Use backpropagation to calculate gradients.
5. Update weights and biases with gradient descent.

For a simple network:

```text
Input -> Weighted Sum -> Sigmoid -> Prediction -> Loss
                                      |
                                      v
                         Backpropagation and Update
```

The MLP visualizer uses an input layer, a sigmoid hidden layer, and a sigmoid output layer. This structure is what allows it to learn XOR/XNOR, a problem that a single straight-line boundary cannot solve.

## MNIST Architecture

The PyTorch model uses:

```text
28 x 28 image
-> Flatten
-> Linear: 784 -> 128
-> ReLU
-> Linear: 128 -> 64
-> ReLU
-> Linear: 64 -> 10
```

The 10 outputs represent digits `0` through `9`. During prediction, the digit with the highest output is selected as the result.

## Project Structure

```text
NeuralNetworkFromScratch/
|-- network.py
|-- train.py
|-- visualizer.py
|-- train_mnist.py
|-- draw_predict.py
|-- mnist_model.pt
|-- REPORT.md
|-- README.md
`-- data/
    `-- MNIST/
        `-- raw/
```

## Learning Path

For a clear study order:

1. Read `network.py`.
2. Run `train.py`.
3. Run `visualizer.py` and observe weights and activations.
4. Read `train_mnist.py`.
5. Run `train_mnist.py`.
6. Run `draw_predict.py`.
7. Read `REPORT.md` for the detailed explanations and lessons learned.

## Notes

- The NumPy implementation is designed for understanding, not maximum speed.
- MNIST preprocessing centers and scales the drawn digit to make it closer to the training data format.
- Model accuracy depends on both the training run and how clearly the digit is drawn.
