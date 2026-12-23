# Neural networks from scratch

**Lesson 01: how neurons team up, how the whole team learns, and how to build it in NumPy and PyTorch.**

Roadmap item 1 · Level: beginner · You need: Python and lesson 00

> **The whole lesson in five lines**
> 1. One neuron can only draw **one straight line** between answers. Many problems need more than that.
> 2. A **hidden layer** gives you many lines, and ReLU lets them join into **any shape**.
> 3. The **forward pass** is multiply, add, bend, layer after layer, until you get a prediction.
> 4. **Backprop** sends the blame back, and every weight moves a little against its gradient.
> 5. **PyTorch** does the same steps in about 10 lines, because it works out the gradients for you.

---

## Part 1: Quick recap of your questions

### 1.1 Slope and gradient

![Slope is rise divided by run](assets/01/s1_slope_basics.png)

**Slope** is how much the output changes when the input moves one step. On a curve, each point has its own slope:

![Slope on a curve](assets/01/s2_slope_on_curve.png)

In ML, the **gradient** is the slope of the loss for each weight. Negative means "increase this weight", positive means "decrease it", and near 0 means the weight is close to a good place.

### 1.2 Why we need an activation function

![Two ReLU bends make a hill](assets/01/relu_hill.png)

`ReLU(z) = max(0, z)`: negatives become 0, positives pass through. Each ReLU neuron adds **one bend**. Without it, stacked layers collapse into one straight line. (The comfort data is made up.)

### 1.3 Why ReLU instead of sigmoid in hidden layers

![Slopes of ReLU and sigmoid](assets/01/s3_activation_slopes.png)

Backprop multiplies slopes layer by layer. Sigmoid's slope is at most 0.25, so the signal shrinks fast: that's **vanishing gradients**. ReLU's slope is 1 for positive inputs. Sigmoid is still fine at the **output**, where it's used once to make a probability.

---

## Part 2: Why one neuron is not enough

### 2.1 One neuron draws one line

A neuron with two inputs computes `z = w1·x1 + w2·x2 + b`. Where `z = 0`, it's undecided. All those points form a straight line, called the **decision boundary**. One side is answer 1, the other is answer 0.

- The **weights** set the tilt of the line.
- The **bias** slides it around. Without a bias, the line must pass through (0, 0).

![AND, OR and XOR gates](assets/01/g1_gates.png)

| x1 | x2 | AND (both) | OR (at least one) | XOR (exactly one) |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 |
| 1 | 0 | 0 | 1 | 1 |
| 1 | 1 | 1 | 1 | 0 |

I trained a single neuron on all three. AND and OR were solved in 4 epochs. **XOR was still wrong after 1,000**, because no single line can separate it. This is the 1969 result from lesson 00 that helped cool interest in neural networks.

<!-- widget:line -->

### 2.2 A hidden layer solves it

Use two neurons to draw two lines, then a third to combine them:

```
hidden 1 (OR):    fires if  x1 + x2 − 0.5 ≥ 0
hidden 2 (NAND):  fires if −x1 − x2 + 1.5 ≥ 0     (NAND = "not both")
output  (AND):    fires if  h1 + h2 − 1.5 ≥ 0
```

"At least one, and not both" is exactly XOR.

![The hidden layer moves the points so one line works](assets/01/g2_xor_hidden.png)

**This is the key idea of deep learning.** The hidden layer turned the inputs into new values where the problem became easy. The points (0,1) and (1,0) land on the same spot, and one line finishes the job. Here we picked the weights by hand. In a real network, training finds them.

---

## Part 3: The forward pass

### 3.1 A small network with real numbers

Two inputs, two hidden ReLU neurons, one sigmoid output. The hidden biases are 0 and the output bias is −1.

![Worked example with numbers](assets/01/g3_worked_example.png)

```
hidden 1:  z = 0.5·1 + 0.5·2 = 1.5      ReLU → 1.5
hidden 2:  z = 1·1 + (−1)·2  = −1       ReLU → 0
output:    z = 2·1.5 + 1·0 − 1 = 2      sigmoid → 0.88
```

The network says "88% sure the answer is 1".

### 3.2 The same thing as matrices

Real networks don't loop over neurons. They put all weights of a layer in one **matrix** and do everything in one multiplication, `X @ W + b`. GPUs are very fast at exactly this.

For our main network (2 inputs → 8 hidden → 1 output) with 240 training points:

| Step | Shapes | Result |
|---|---|---|
| Input `X` | 240 points × 2 values | (240, 2) |
| `X @ W1 + b1` | (240, **2**) @ (**2**, 8) | (240, 8) |
| ReLU | bends each number, shape stays | (240, 8) |
| `h @ W2 + b2` | (240, **8**) @ (**8**, 1) | (240, 1) |
| Sigmoid | one probability per point | (240, 1) |

**The rule: the two inner numbers must match**, and the outer two are the result's shape. Shape errors are among the most common bugs you'll meet, so print `.shape` whenever you're lost.

**Counting the parameters:** 2×8 weights + 8 biases + 8×1 weights + 1 bias = **33**.

Some code writes `W @ x` with the matrix flipped, as the course does. It's the same maths.

---

## Part 4: Backprop through a layer

### 4.1 Same example, going backwards

Say the right answer was 1. We predicted 0.88, and cross-entropy loss is `−log(0.88) = 0.13`.

**Start at the output.** With sigmoid and cross-entropy together, the slope simplifies to something lovely:

```
blame at output = prediction − target = 0.88 − 1 = −0.12
```

**Output weights:** the gradient is blame × the value that came in through that weight.

```
weight from hidden 1:  −0.12 × 1.5 = −0.18
weight from hidden 2:  −0.12 × 0   =  0       (it sent nothing, so no blame)
```

**Pass blame back to the hidden neurons:** blame × connecting weight × ReLU slope.

```
hidden 1:  −0.12 × 2 × 1 = −0.24      (ReLU on,  slope 1)
hidden 2:  −0.12 × 1 × 0 =  0         (ReLU off, slope 0)
```

**Hidden weights:** again blame × input.

```
x1 → hidden 1:  −0.24 × 1 = −0.24
x2 → hidden 1:  −0.24 × 2 = −0.48
```

**Update** everything with learning rate 0.5 (`w = w − 0.5 × gradient`):

| Weight | Before | After |
|---|---|---|
| x1 → hidden 1 | 0.5 | 0.62 |
| x2 → hidden 1 | 0.5 | 0.74 |
| hidden 1 → output | 2 | 2.09 |
| hidden 1 bias | 0 | 0.12 |
| output bias | −1 | −0.94 |
| everything on hidden 2 | unchanged | unchanged |

New prediction: **0.98** (was 0.88). Loss: **0.02** (was 0.13).

### 4.2 The pattern to remember

> **Gradient of a weight = the blame at its output end × the value at its input end.**

That one line is all of backprop for a layer. It's the same chain rule you did with w1 and w2, repeated for every connection.

**The bias:** its input is always 1, so its gradient is just the blame.

---

## Part 5: Build it in NumPy

Create a file and type this yourself, step by step. The finished version is `experiments/01_neural_network_from_scratch.py`. You need `pip install numpy`.

**The task:** given a point (x1, x2), is it inside a circle or outside? No straight line can do that.

### Step 1: make the data

```python
import numpy as np

rng = np.random.default_rng(42)
X = rng.uniform(-1, 1, (300, 2))                       # 300 random points
y = (X[:, 0]**2 + X[:, 1]**2 < 0.36).astype(float)     # 1 if inside the circle
y = y.reshape(-1, 1)                                   # shape (300, 1)

X_train, y_train = X[:240], y[:240]                    # learn from these
X_val, y_val     = X[240:], y[240:]                    # only check on these
```

### Step 2: random starting weights

```python
n_hidden = 8
rng = np.random.default_rng(0)
W1 = rng.normal(0, np.sqrt(2 / 2), (2, n_hidden))
b1 = np.zeros(n_hidden)
W2 = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, 1))
b2 = np.zeros(1)
```

**Why random and not all zeros?** With zeros here, every hidden neuron outputs 0 and gets no blame, so none of them ever learns. If they all start equal at some other value, they all get the same update and stay copies of each other. The `sqrt(2 / inputs)` size (called **He initialisation**) keeps signals from growing or shrinking too much with ReLU.

### Step 3: forward pass and loss

```python
def forward(X):
    z1 = X @ W1 + b1              # weighted sums
    h  = np.maximum(0, z1)        # ReLU
    z2 = h @ W2 + b2
    p  = 1 / (1 + np.exp(-z2))    # sigmoid: probability of "inside"
    return z1, h, p

def loss_fn(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)     # avoid log(0)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
```

This is **binary cross-entropy**. If the answer is 1 only the first part counts, and if it's 0 only the second part does.

### Step 4: the training loop

```python
lr = 0.5
for epoch in range(3001):
    # 1. forward
    z1, h, p = forward(X_train)

    # 2. loss, just for us to watch
    if epoch % 500 == 0:
        val_p = forward(X_val)[2]
        print(epoch, round(loss_fn(p, y_train), 3), round(loss_fn(val_p, y_val), 3))

    # 3. backward: blame × input, layer by layer
    dz2 = (p - y_train) / len(y_train)
    dW2 = h.T @ dz2
    db2 = dz2.sum(axis=0)
    dz1 = (dz2 @ W2.T) * (z1 > 0)     # × ReLU slope (1 or 0)
    dW1 = X_train.T @ dz1
    db1 = dz1.sum(axis=0)

    # 4. update
    W1 -= lr * dW1;  b1 -= lr * db1
    W2 -= lr * dW2;  b2 -= lr * db2
```

`(z1 > 0)` is the ReLU slope: 1 where the neuron was on, 0 where it was off. Dividing by `len(y_train)` averages over the points.

### Step 5: check it on new points

```python
val_p = forward(X_val)[2]
print("validation accuracy:", ((val_p >= 0.5) == y_val).mean())
```

### What happened when I ran the finished script

![The boundary taking shape during training](assets/01/g4_training.png)

The black line is where the network is 50/50. It starts random, then folds itself around the circle. Notice the **straight edges with corners**: those are the ReLU bends.

![Training and validation loss](assets/01/g5_loss.png)

| Epoch | Training loss | Validation loss |
|---|---|---|
| 0 | 0.668 | 0.669 |
| 100 | 0.393 | 0.455 |
| 500 | 0.090 | 0.169 |
| 1000 | 0.050 | 0.130 |
| 3000 | 0.019 | 0.128 |

Final accuracy: **99.6%** on training points and **93.3%** on validation.

- After about epoch 1000, training loss keeps falling but validation is **flat**. More training isn't helping on new points, so you could stop there.
- **Always compare with a lazy guess.** Answering "outside" every time scores 66.7% on validation, so 93.3% is real learning, but 67% would have been worth nothing.

### How many neurons?

![Different hidden layer sizes](assets/01/g6_hidden_size.png)

- **8 neurons without activation:** 67%, the same as the lazy guess. Eight straight lines added together are still one straight line.
- **2 ReLU neurons:** 67%. Two folds can't close a shape around the circle.
- **8 ReLU neurons:** 93%. **32:** 95%, with a rounder shape.

In my run, **3 neurons also got stuck at 67%**, although three lines can make a triangle. Training only finds what it can reach from its random start, so small networks can get stuck. Try it below with different starts.

<!-- widget:train -->

---

## Part 6: The same network in PyTorch

Install it with `pip install torch`. The full file is `experiments/01_neural_network_pytorch.py`. **I haven't run the PyTorch version**, so your printed numbers will be the first ones, and they'll differ from the NumPy run because the starting weights differ.

Add this after Step 1 above:

```python
import torch
from torch import nn

Xt = torch.tensor(X_train, dtype=torch.float32)
yt = torch.tensor(y_train, dtype=torch.float32)
Xv = torch.tensor(X_val, dtype=torch.float32)
yv = torch.tensor(y_val, dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(2, 8),      # W1 and b1
    nn.ReLU(),
    nn.Linear(8, 1),      # W2 and b2
)
loss_fn = nn.BCEWithLogitsLoss()       # sigmoid + cross-entropy together
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for epoch in range(3001):
    loss = loss_fn(model(Xt), yt)      # forward + loss
    optimizer.zero_grad()              # clear the old gradients
    loss.backward()                    # backprop, all of it
    optimizer.step()                   # update every weight

with torch.no_grad():                  # just checking, not learning
    accuracy = ((model(Xv) >= 0) == yv.bool()).float().mean()
print("validation accuracy:", accuracy.item())
```

| Your NumPy code | PyTorch |
|---|---|
| `W1, b1, W2, b2` and their random start | `nn.Linear(2, 8)`, `nn.Linear(8, 1)` |
| `np.maximum(0, z1)` | `nn.ReLU()` |
| sigmoid + `loss_fn` | `nn.BCEWithLogitsLoss()` |
| all the `dW`, `db` lines | `loss.backward()` |
| `W -= lr * dW` | `optimizer.step()` |

Three things that trip people up:

- **There's no sigmoid in the model.** `BCEWithLogitsLoss` applies it inside, which is safer numerically. So the model outputs raw scores (**logits**), and "probability ≥ 0.5" becomes "logit ≥ 0".
- **`zero_grad()` matters.** PyTorch *adds* new gradients to old ones. Forget this line and your updates use a pile of old gradients.
- **`no_grad()`** tells PyTorch not to track gradients while you're only checking, which saves time and memory.

**In real projects** people often use the **Adam** optimizer, which adapts the step size for each weight: `torch.optim.Adam(model.parameters(), lr=0.01)`. They also train on small **mini-batches** (say 32 examples at a time) instead of the whole dataset at once.

---

## Part 7: When training goes wrong

| What you see | Likely cause | Try |
|---|---|---|
| Loss is `nan` or shoots up | Learning rate too high | Divide it by 10 |
| Loss barely moves | Learning rate too low, or bad starting weights | Multiply it by 3 to 10, or change the seed |
| Loss flat from the start, accuracy = lazy guess | Network too small, or no activation | Add neurons, check that ReLU is there |
| Training good, validation bad | Overfitting | More data, a smaller network, stop earlier |
| Shape mismatch error | Inner numbers don't match | Print `.shape` at each step |

**A useful trick:** first try to overfit about 5 examples. If the network can't even memorise those, there's a bug in your code.

**Checking backprop:** nudge one weight a tiny bit and see how the loss changes, as you did by hand. The script does this for all 16 weights in `W1`. The biggest difference from backprop was about 0.000000000008.

---

## Part 8: Where this shows up in your job

- **Inside every Transformer block** there's a network like this one, called the **feed-forward** or MLP layer. In small GPT-2 it goes 768 → 3072 → 768 with GELU, about **4.7 million** parameters in each of its 12 blocks. Attention mixes information between tokens, then this part processes each token.
- **Fine-tuning** (items 14–15) is this same loop: forward, loss, backward, update, on a model that's already trained. Learning rate, epochs and validation loss are the settings you'll control.
- **Small classifiers on top of embeddings** are common in real products: turn a support ticket into an embedding, then let a tiny network like this pick the category. It's cheap and fast compared with an LLM call.

---

## Practice

Type the NumPy version yourself first, then try these:

1. **Change the learning rate** to 0.01, then to 50. Write down what the loss does.
2. **Remove the ReLU** (`h = z1`, and drop `* (z1 > 0)`). What accuracy do you get, and why?
3. **Solve XOR:** set `X_train` to the four XOR points and `y_train` to `[[0], [1], [1], [0]]`, and skip the validation lines.
4. **Start with all zeros** in `W1` and `W2`. What happens to the loss?
5. **PyTorch:** add a second hidden layer (`nn.Linear(8, 8), nn.ReLU()`) and swap SGD for Adam with `lr=0.01`.

In the course, this matches **Phase 3, lessons 01 to 04 and 11** (perceptron, multi-layer networks, backpropagation, activation functions, intro to PyTorch). For more practice, `/check-understanding 3` quizzes you on the whole phase, including topics we haven't covered yet.

---

## Self-check

<details markdown="1">
<summary>1. Why can't one neuron solve XOR?</summary>

One neuron draws one straight line, and no single line has both XOR "1" points on one side and both "0" points on the other.
</details>

<details markdown="1">
<summary>2. What does the hidden layer actually do for XOR?</summary>

It turns the inputs into new values where one line is enough. Both "1" points land on the same spot.
</details>

<details markdown="1">
<summary>3. You multiply a (100, 5) matrix by a (5, 16) one. What's the result's shape? What about (100, 5) by (16, 5)?</summary>

(100, 16), because the inner 5s match. The second is an error: 5 and 16 don't match.
</details>

<details markdown="1">
<summary>4. How many parameters does a 4 → 10 → 3 network have?</summary>

4×10 + 10 + 10×3 + 3 = **83**.
</details>

<details markdown="1">
<summary>5. A hidden ReLU neuron had z = −2 for an example. What gradient do its incoming weights get from that example?</summary>

0. ReLU's slope is 0 for negative z, so no blame passes through.
</details>

<details markdown="1">
<summary>6. The model predicts 0.3 and the target is 0. What is the blame at the output, and which way should the output bias move?</summary>

Blame = 0.3 − 0 = +0.3. It's positive, so the bias goes **down**, which lowers the prediction.
</details>

<details markdown="1">
<summary>7. Your classifier has 90% accuracy and 90% of the data is class 0. Is that good?</summary>

No. Always answering "class 0" gets the same score. Compare with the lazy guess first.
</details>

<details markdown="1">
<summary>8. What goes wrong if you forget optimizer.zero_grad()?</summary>

Gradients from earlier steps pile up, so each update uses a sum of old and new gradients and training becomes unreliable.
</details>

---

**Next:** items 2 (RNNs) and 3 (CNNs) are marked skip on your roadmap, so the next lesson is item 4, **coding simple attention**.

*Based on Phase 3 of [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) by Rohit Ghumare and contributors (MIT licence), rewritten for this roadmap.*
