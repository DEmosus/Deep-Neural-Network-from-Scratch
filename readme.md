# 🧠 Deep Neural Network from Scratch (NumPy)

A complete implementation of a **deep neural network built entirely from scratch using NumPy**, without relying on high-level machine learning frameworks such as TensorFlow or PyTorch.

This project demonstrates a **deep, low-level understanding** of how neural networks work internally by implementing **every core component manually**, including:

- Forward propagation
- Backward propagation (backpropagation)
- Activation functions (ReLU, Sigmoid)
- Binary cross-entropy loss
- Gradient descent parameter updates

---

## 📌 Project Motivation

Modern deep learning libraries abstract away most of the mathematics and mechanics of neural networks.  
This project was built to:

- Understand **what actually happens inside a neural network**
- Practice **vectorized NumPy implementations**
- Strengthen intuition around **gradients, tensor shapes, and data flow**
- Create a **strong portfolio project** demonstrating mastery of ML fundamentals

---

## 🧱 Architecture Overview

The implemented model follows the standard **L-layer neural network** architecture:

$$
[ \text{LINEAR} \rightarrow \text{RELU} ] \times (L - 1) \rightarrow [ \text{LINEAR} \rightarrow \text{SIGMOID} ]
$$

Where:

- **ReLU** is used in all hidden layers
- **Sigmoid** is used in the output layer for binary classification
- **Binary cross-entropy loss** is used as the cost function

---

## 📂 Repository Structure

```
├── dnn_utils.py        # Activation functions and their backward passes
├── testCases.py        # Deterministic test cases for every function
├── README.md           # This documentation
└── Deep_Neural_Network.ipynb
```

---

## 🧮 Core Components

### 1️⃣ Activation Functions (`dnn_utils.py`)

Implemented from scratch:

- `sigmoid(Z)` and `sigmoid_backward(dA, cache)`
- `relu(Z)` and `relu_backward(dA, cache)`

Each activation:

- Caches intermediate values during the forward pass
- Uses cached values during backward pass for numerical efficiency and correctness

### 2️⃣ Forward Propagation

#### Linear Forward

$$
Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}
$$

#### Linear → Activation Forward

$$
A^{[l]} = g(Z^{[l]})
$$

Supported activations: `"relu"`, `"sigmoid"`

Each layer stores a structured cache:

This enables efficient and accurate backpropagation.

### 3️⃣ Cost Function

**Binary cross-entropy loss**:

$$ J = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(a^{[L]}) + (1 - y^{(i)}) \log(1 - a^{[L]}) \right] $$

Features:

- Fully vectorized for performance
- Shape validation to prevent silent errors
- Numerically stable implementation

### 4️⃣ Backward Propagation

Backpropagation is implemented **layer by layer**, using cached values from the forward pass:

1. Compute initial gradient:
   
   $$dA^{[L]} = -\left( \frac{Y}{A^{[L]}} - \frac{1 - Y}{1 - A^{[L]}} \right)$$

3. Backpropagate through:

   - **Sigmoid** (output layer)
   - **ReLU** (hidden layers)

4. Compute gradients for all parameters:
   - $dW^{[l]}$
   - $db^{[l]}$
   - $dA^{[l-1]}$

All gradients are stored in a dictionary:

### 5️⃣ Parameter Updates

Applies **gradient descent** update rule for all layers:

$$
W^{[l]} := W^{[l]} - \alpha \cdot dW^{[l]} \\
$$
$$
b^{[l]} := b^{[l]} - \alpha \cdot db^{[l]}
$$

- Works for **any number of layers**
- Uses consistent naming for seamless integration

---

## 🧪 Testing & Validation (`testCases.py`)

Every major function includes a **deterministic test case** with:

- Fixed random seeds (`np.random.seed`)
- Known input shapes and expected outputs
- Full shape and value assertions

### Included Test Cases:

- `linear_forward_test_case`
- `linear_activation_forward_test_case`
- `L_model_forward_test_case`
- `compute_cost_test_case`
- `linear_backward_test_case`
- `linear_activation_backward_test_case`
- `L_model_backward_test_case`
- `update_parameters_test_case`

Ensures:
   - ✅ Correct mathematical implementation  
   - ✅ Safe tensor shapes  
   - ✅ Reliable debugging and grading

---

## ▶️ Example Usage

```python
# Forward propagation
AL, caches = L_model_forward(X, parameters)

# Compute cost
cost = compute_cost(AL, Y)

# Backward propagation
grads = L_model_backward(AL, Y, caches)

# Update parameters
parameters = update_parameters(parameters, grads, learning_rate=0.01)
```

Typical training loop step:

1. **Forward propagation**: `AL, caches = L_model_forward(X, parameters)`
2. **Compute cost**: `cost = compute_cost(AL, Y)`
3. **Backward propagation**: `grads = L_model_backward(AL, Y, caches)`
4. **Update parameters**: `parameters = update_parameters(parameters, grads, learning_rate=0.01)`

---

## 🧠 Key Learning Outcomes

By completing this project, you gain hands-on experience with:

- **Vectorized NumPy programming**
- **Shape management** in deep networks (critical for avoiding bugs)
- **Backpropagation mechanics** from first principles
- **Gradient flow** through composite functions
- **Modular design** of deep learning systems
- **Debugging** neural networks at the computational level

---

## 🚀 Future Improvements

Potential extensions to explore:

- Mini-batch gradient descent
- L2 regularization
- Dropout
- Multi-class classification with softmax
- Training on real-world datasets (e.g., cat vs. non-cat images)
- Performance benchmarking against PyTorch/TensorFlow

---

## 📌 Final Note

> **“If you can build it from scratch, you truly understand it.”**

This project prioritizes **deep understanding over abstraction**.  
By implementing every component manually, you gain insight into the inner workings of modern deep learning frameworks—and the confidence to debug, extend, and innovate beyond them.
