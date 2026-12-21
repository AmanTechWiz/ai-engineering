# 00 — History: what is AI, how we got to Transformers, what DL / backprop / NLP are

Roadmap items: History 1 and History 2. Level: beginner, applied-AI focus.
Code: `experiments/00_backprop_one_weight.py`

---

## Part 1 — What is AI, and how did we end up at Transformers?

### 1.1 The nested circles

```
┌──────────────────────────────────────────────────┐
│ AI: machines doing tasks that look "smart"       │
│  ┌────────────────────────────────────────────┐  │
│  │ ML: the machine learns the rules from data │  │
│  │  ┌──────────────────────────────────────┐  │  │
│  │  │ DL: ML with big neural networks      │  │  │
│  │  │  ┌────────────────────────────────┐  │  │  │
│  │  │  │ GenAI / LLMs: DL that creates  │  │  │  │
│  │  │  │ text, images, code             │  │  │  │
│  │  │  └────────────────────────────────┘  │  │  │
│  │  └──────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
```

The big mental shift from normal programming to ML:

```
Normal programming:   rules + data     ──►  answers
Machine learning:     data  + answers  ──►  rules   (the "model")
```

Spam filter example: you don't write `if "free money" in email`. You show
100,000 emails labelled spam / not spam, and the model works out the rules.

### 1.2 Timeline

```
1950   Turing: "Can machines think?"
1956   Dartmouth workshop: the term "Artificial Intelligence" is born
1958   Perceptron: the first trainable artificial neuron
  │
1960s–80s  SYMBOLIC AI: humans hand-write rules
  │          IF fever AND cough THEN flu   ("expert systems")
  │          Brittle: nobody can write a rule for everything
  ▼          → "AI winters": hype fails, funding dries up
1986   Backpropagation popularised: multi-layer networks can now be trained
1997   LSTM: a neural network with better memory for sequences
  │
1990s–2000s  MACHINE LEARNING: learn patterns from data
  │          spam filters, recommendations, fraud detection
  ▼          Catch: humans still hand-pick the "features" to look at
2012   DEEP LEARNING breakthrough: AlexNet crushes the ImageNet contest
  │          Why then? Internet-scale DATA + GPUs + better tricks
  ▼
2013   word2vec: words become vectors; meaning becomes numbers
2014   Seq2seq (RNN/LSTM) for translation + ATTENTION is invented
  ▼
2017   "Attention Is All You Need": the TRANSFORMER
  ▼
2018   BERT (reads / understands)  ·  GPT-1 (writes / generates)
2020   GPT-3 (175B weights): just make it bigger → it does tasks from
       examples in the prompt
2022   ChatGPT: GPT + instruction tuning + RLHF → a helpful chat assistant
2023+  GPT-4, Claude, Gemini, Llama (open weights); RAG and tool use
2024+  Reasoning models, agents, MCP, computer use
```

### 1.3 Why Transformers won (the most important story)

**Before: the RNN** reads one word at a time and passes a small "memory" forward.

```
 "The  cat  that  the  dog  chased  was  black"
   │    │    │     │    │     │      │     │
   ▼    ▼    ▼     ▼    ▼     ▼      ▼     ▼
  [h]─►[h]─►[h]──►[h]─►[h]──►[h]───►[h]──►[h]
  all meaning squeezed through one small box, step by step
```

Two problems:
1. **Slow.** Step 8 has to wait for step 7, so a GPU can't work on all the words at once. You can't scale it.
2. **Forgets.** By the time it reaches "was", the memory of "cat" has faded.

**After: the Transformer.** Every word looks at every other word directly. This is **attention**.

```
                 "was" asks: "who am I describing?"
                   │
   ┌──────┬────────┼───────┬────────┬─────────┐
   ▼      ▼        ▼       ▼        ▼         ▼
  The    cat     that     dog    chased     black
  0.02   0.71    0.03     0.15    0.05      0.04   ← attention weights (sum to 1)
```

All the words are processed **at the same time**. That runs in parallel on GPUs, so
you can train on the whole internet. That gives you scale, and scale gives you LLMs.

> Transformers didn't win because each step is smarter. They won because they **scale**.
> Scaling laws: more data + more weights + more compute → predictably better models.

### 1.4 How a chat model (ChatGPT, Claude) is made

```
 STAGE 1: PRETRAINING        STAGE 2: INSTRUCTION TUNING    STAGE 3: RLHF / preferences
 read trillions of tokens ─► train on question→answer   ─► people (or AI) rank answers;
 task: predict next token    examples                       model learns which is better
 → "base model": knows a     → follows instructions         → helpful, safer assistant
   lot, but just rambles
 cost: $$$$$, months         cost: $$                        cost: $$
```

As an **applied AI engineer** you mostly use the finished model through an API.
Sometimes you do a small Stage 2 yourself: that's fine-tuning (roadmap items 14–15).

---

## Part 2 — Deep learning, backprop and NLP

### 2.1 One neuron

```
 inputs    weights
 x1 ──(w1)──┐
 x2 ──(w2)──┼──► Σ = x1·w1 + x2·w2 + x3·w3 + b ──► activation ──► output
 x3 ──(w3)──┘                                     (ReLU: negatives become 0)
```

Example: "should I go outside?"
- sunny = 1, raining = 0, tired = 1
- weights = +3, −5, −2, and bias b = 0
- Σ = 3 + 0 − 2 = 1, and ReLU(1) = 1, so: go.

**The weights are the thing that gets learned.** "Training" means finding good weights.

Why have an activation at all? Without it, stacking layers still gives you one
straight-line function. The non-linearity lets the network learn curves and
complex patterns.

### 2.2 A network is layers of neurons

```
 INPUT          HIDDEN LAYERS            OUTPUT
  ○ ─────┬──── ○ ───┬──── ○ ───┬──────── ○  cat 0.92
  ○ ─────┼──── ○ ───┼──── ○ ───┼──────── ○  dog 0.08
  ○ ─────┴──── ○ ───┴──── ○ ───┘
 (pixels)    ("edges" → "shapes" → "ears, whiskers")
```

"Deep" means many hidden layers. Each layer builds more abstract features **on its
own**. That's why deep learning beat classic ML: nobody hand-picks features anymore.
(GPT-3 has 175 billion weights.)

### 2.3 How it learns: the training loop

```
     ┌───────────────────────────────────────────────┐
     ▼                                               │
 1. FORWARD   input → network → prediction           │
 2. LOSS      how wrong is it? (prediction vs truth) │  repeat
 3. BACKWARD  backprop: how much did EACH weight     │  millions
              contribute to the error?               │  of times
 4. UPDATE    gradient descent: nudge every weight   │
              in the direction that lowers the loss  │
     └───────────────────────────────────────────────┘
```

Gradient descent is walking down a hill while blindfolded:

```
 loss
  │\
  │ \          ● you: feel the slope under your feet (= gradient)
  │  \        ╱   take a step downhill (step size = learning rate)
  │   \      ╱
  │    \____╱
  │       ▲ the bottom = the best weights
  └───────────────────────── weight value
```

### 2.4 Backprop by hand: one weight

Model: `pred = w · x`, with x = 2 and target = 6. (The right answer is w = 3.) Start at w = 1, learning rate 0.1.

```
Forward:   pred = 1 × 2 = 2
Loss:      (pred − target)² = (2 − 6)² = 16
Backward:  dLoss/dw = 2·(pred − target)·x = 2·(−4)·2 = −16
           negative slope → increasing w will lower the loss
Update:    w = w − lr·grad = 1 − 0.1·(−16) = 2.6
Check:     pred = 5.2, loss = 0.64      (16 → 0.64 in one step)
```

Output of `experiments/00_backprop_one_weight.py`:

```
step 0: w=1.0000  loss=16.0000
step 1: w=2.6000  loss=0.6400
step 2: w=2.9200  loss=0.0256
step 3: w=2.9840  loss=0.0010
...
final w = 2.9999 (target 3.0)
```

**Backprop** is the chain rule from calculus, applied from the output layer back toward the input.
In one backward pass, every weight (even billions of them) gets its own "blame" number.
In PyTorch that's the single line `loss.backward()`.

### 2.5 NLP: how text becomes numbers

How NLP evolved: hand-written grammar rules → statistics (counting words) →
word embeddings (2013) → RNNs/LSTMs → Transformers (2017 onward).

What happens inside a modern LLM:

```
 "I love pizza"
      │ 1. TOKENIZE: split into pieces (tokens are often parts of words)
      ▼
 ["I", " love", " pizza"]
      │ 2. TOKEN IDs: look each one up in the vocabulary
      ▼
 [40, 3021, 23317]                      (example numbers)
      │ 3. EMBEDDINGS: each ID becomes a vector (a list of numbers)
      ▼
 [0.1, −0.3, …]  [0.8, 0.2, …]  [0.5, 0.9, …]
      │ 4. TRANSFORMER LAYERS: attention mixes in context
      ▼
 5. NEXT-TOKEN PROBABILITIES
      " is"    0.32   ◄── pick one (temperature = how random the pick is)
      "!"      0.21
      " and"   0.10
      │ append the chosen token, run again, repeat → "generation"
```

Embedding space: similar meanings sit close together.

```
   ▲
   │  king ●        ● queen
   │  man  ●        ● woman
   │
   │                  ● pizza   ● burger
   └──────────────────────────────────────►
```

This is exactly what vector databases and RAG rely on (roadmap item 8).

### 2.6 What an applied AI engineer actually needs from all this

| Concept | Why it matters at work |
|---|---|
| An LLM is a next-token predictor | It writes *plausible* text, not verified facts. That's why it hallucinates, and why you need RAG, grounding and evals |
| Tokens | You pay per token; context limits and latency are counted in tokens |
| Context window | Everything the model can see in one call. Managing it well is context engineering (item 9) |
| Embeddings | Semantic search, RAG, clustering |
| Temperature | Low = consistent answers, high = creative answers |
| Pretraining cutoff | The model doesn't know recent events or your company's data. Fix with RAG, tools or fine-tuning |
| Attention cost grows with length | Long prompts are slower and cost more. The KV cache helps (item 5) |

---

## Self-check

1. Why couldn't RNNs scale the way Transformers do?
2. In the backprop example, why did `w` go **up** when the gradient was negative?
3. Your support bot confidently invents a refund policy. Use "next-token predictor" to explain why, and name one fix.
4. What are the three stages that turn a pile of text into a chat assistant?
