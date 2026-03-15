# 🧠 LSTM Numerical Example

A step-by-step manual implementation of an LSTM (Long Short-Term Memory) network in pure Python — no deep learning frameworks required.

Built as part of a university assignment to demonstrate understanding of LSTM internals through a numerical walkthrough.
![LSTM Diagram](lstm_diagram.png)
---

## 📌 Overview

Given the input sequence **[1, 2, 3]**, the LSTM processes each value step-by-step, maintaining a **cell state** and **hidden state**, then predicts the next value in the sequence.

**Result:** The model predicts ≈ **3.8**, which is close to the expected value of **4** ✅

---

## 🗂️ Files

| File | Description |
|------|-------------|
| `LSTM_Numerical_Example.ipynb` | Full Jupyter Notebook with equations, code, and results |
| `lstm_numerical_example.py` | Plain Python script version |
| `LSTM_numerical_example.pdf` | Original problem statement from the assignment |

---

## 🔧 LSTM Architecture

At each time step $t$, the LSTM computes:

$$f_t = \sigma(W_f x_t + W_{hf} h_{t-1} + b_f) \quad \text{(Forget Gate)}$$

$$i_t = \sigma(W_i x_t + W_{hi} h_{t-1} + b_i) \quad \text{(Input Gate)}$$

$$\tilde{C}_t = \tanh(W_c x_t + W_{hc} h_{t-1} + b_c) \quad \text{(Candidate Cell)}$$

$$C_t = f_t \cdot C_{t-1} + i_t \cdot \tilde{C}_t \quad \text{(Cell State Update)}$$

$$o_t = \sigma(W_o x_t + W_{ho} h_{t-1} + b_o) \quad \text{(Output Gate)}$$

$$h_t = o_t \cdot \tanh(C_t) \quad \text{(Hidden State Update)}$$

**Final prediction:**
$$\hat{y} = W_y \cdot h_t + b_y$$

---

## ⚙️ Parameters Used

| Gate | $W_x$ | $W_h$ | $b$ |
|------|--------|--------|-----|
| Forget | 0.5 | 0.1 | 0 |
| Input | 0.6 | 0.2 | 0 |
| Candidate | 0.7 | 0.3 | 0 |
| Output | 0.8 | 0.4 | 0 |

Output layer: $W_y = 4$, $b_y = 0$

Initial states: $h_0 = 0$, $C_0 = 0$

---

## ▶️ How to Run

### Option 1 — Jupyter Notebook (recommended)
```bash
jupyter notebook LSTM_Numerical_Example.ipynb
```

### Option 2 — Google Colab
Upload `LSTM_Numerical_Example.ipynb` directly to [Google Colab](https://colab.research.google.com) and run all cells.

### Option 3 — Plain Python script
```bash
python lstm_numerical_example.py
```

> **Requirements:** Python 3.x only — uses built-in `math` module, no pip installs needed.

---

## 📊 Sample Output

```
── Time Step t=1  |  x=1 ──
   Forget Gate   f1  = 0.6225
   Input Gate    i1  = 0.6457
   Candidate     C̃1  = 0.6640
   Cell State    C1  = 0.4288
   Output Gate   o1  = 0.6900
   Hidden State  h1  = 0.2771

...

   ŷ = 4 × h4 + 0
   ✅ Final Prediction = 3.8
```

---

## 📚 Concepts Covered

- LSTM gates: forget, input, output
- Cell state vs hidden state
- Sigmoid and tanh activation functions
- Manual forward pass computation
- Linear output layer for regression

---

## 🧑‍💻 Author

Built for a Deep Learning / Neural Networks university assignment.
