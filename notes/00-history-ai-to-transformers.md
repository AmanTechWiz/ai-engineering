# From rules to Transformers

**Lesson 00: what AI is, how we got to Transformers, and what deep learning, backprop and NLP really are.**

Roadmap items: History 1 and History 2 · Level: beginner · Goal: applied AI engineering
Code: [`experiments/00_backprop_one_weight.py`](../experiments/00_backprop_one_weight.py) · Figures: [`assets/00/make_figures.py`](assets/00/make_figures.py)

> **The whole lesson in five lines**
> 1. AI used to mean humans writing rules. That broke, so we switched to machines **learning rules from data**.
> 2. **Deep learning** (many-layer neural networks) won in 2012, once big data and GPUs arrived.
> 3. Networks learn with one loop: **predict → measure the error → backprop → nudge the weights**.
> 4. For language, the **Transformer** (2017) replaced RNNs because attention runs in parallel, so it **scales**.
> 5. Scale it up, add instruction tuning and human feedback, and you get **ChatGPT and Claude**: next-token predictors you call through an API.

---

## Part 1: What AI is, and how we got to Transformers

### 1.1 AI, ML, DL and GenAI fit inside each other

![AI contains ML, which contains DL, which contains GenAI](assets/00/f01_nested.png)

| Term | Plain meaning | Example |
|---|---|---|
| **Artificial Intelligence** | Any machine doing a task that looks smart. Can be rules, search or learning | A chess program, a spam filter, ChatGPT |
| **Machine Learning** | AI that **learns its rules from examples** instead of being hand-coded | Netflix recommendations, fraud detection |
| **Deep Learning** | ML using **neural networks with many layers** | Face unlock, speech-to-text |
| **Generative AI / LLMs** | Deep learning that **creates** new text, code or images | ChatGPT, Claude, Midjourney |

"AI" in the news today almost always means the innermost circle. Every company job post for "AI engineer" means building products **on top of** that circle.

### 1.2 The big flip: from writing rules to learning them

![Traditional programming vs machine learning](assets/00/f02_programming_vs_ml.png)

- **Traditional programming:** a human writes the rules. That works when the rules are clear (tax calculation, sorting).
- **Machine learning:** you give examples with answers, and an algorithm finds the rules. You need this when rules are too fuzzy to write: "is this a cat?", "is this email spam?", "what does this sentence mean?"

The three main kinds of ML:

| Kind | You give it | It learns to | Example |
|---|---|---|---|
| **Supervised** | Inputs **with** correct answers (labels) | Predict the answer for new inputs | Spam / not spam, house prices |
| **Unsupervised** | Inputs **without** answers | Find structure or groups | Customer segments |
| **Reinforcement learning** | A goal and a reward signal | Take actions that earn reward | Game-playing AIs, part of RLHF |

LLM pretraining is a special case called **self-supervised** learning. The "answer" is just the next word of real text, so no human has to label anything. That's why it can use the whole internet.

### 1.3 The timeline

![Timeline of AI from 1950 to today](assets/00/f03_timeline.png)

Walk through it one era at a time.

**1950–1956: the idea is born.** Alan Turing asks "can machines think?" and proposes the imitation game (the "Turing test"). In 1956 a workshop at Dartmouth coins the term *Artificial Intelligence*.

**1956–1974: symbolic AI.** Researchers try to write intelligence down as logic and rules: `IF fever AND cough THEN flu`. It works on toy problems. In 1958 the **perceptron** appears, the first machine that *learns* its own weights. But in 1969 a famous book (Minsky and Papert's *Perceptrons*) shows that a single-layer perceptron can't even learn simple patterns like XOR. Interest in neural networks collapses.

**1974–1980: the first AI winter.** Promises far outrun results, and funding dries up.

**1980–1987: expert systems.** Companies pay experts to write thousands of rules for narrow jobs, like configuring computers or diagnosing infections. These are useful but **brittle**. Every new case needs a new rule, and nobody can write rules for the messy real world. That's called the *knowledge bottleneck*.

**1987–1993: the second AI winter.** Expert systems are too costly to maintain, and the market collapses.

**1986: backpropagation is popularised.** Rumelhart, Hinton and Williams show how to train networks with **many layers**, which fixes the perceptron's limits. The idea is right, but computers are too slow and datasets too small. It has to wait about 25 years.

**1993–2011: statistical machine learning.** Instead of rules, models learn patterns from data: decision trees, support vector machines, Bayesian spam filters. The catch is **feature engineering**. Humans still decide *what to look at* ("count the exclamation marks", "measure the edge angles"), and the model only learns how to weigh those features. In 1997 the LSTM (a neural network for sequences) is invented. IBM's Deep Blue beats Kasparov at chess, but that's brute-force search, not learning.

**2006–2012: deep learning wakes up.** Geoffrey Hinton's group shows that deep networks can be trained well. Fei-Fei Li's team builds **ImageNet**, about 14 million labelled images. NVIDIA's CUDA (2007) makes graphics cards programmable for maths.

**2012: the big bang.**

![Why deep learning took off in 2012](assets/00/f04_why_2012.png)

**AlexNet**, a deep neural network trained on two gaming GPUs, wins the ImageNet contest with a top-5 error of **15.3%**. The next best entry scores **26.2%**. That's not a small improvement, it's a different league. Within two years almost every computer-vision team switches to deep learning. The lesson: **the algorithms had existed since the 1980s, and data plus compute finally caught up.**

**2013–2016: deep learning spreads.** word2vec (2013) turns words into vectors. Seq2seq models (2014) translate whole sentences with RNNs, and **attention** is invented the same year to help them. ResNet (2015) trains networks over 100 layers deep. AlphaGo (2016) beats the world champion at Go.

**2017: the Transformer.** A Google paper, *"Attention Is All You Need"*, drops the RNN entirely and keeps only attention. This is the architecture behind every major LLM today. Section 1.4 explains why it won.

**2018–2020: pretrain, then adapt.** GPT-1 (2018, 117M parameters) and BERT (2018) show that you can pretrain one big model on raw text and then adapt it to many tasks. GPT-2 (2019, 1.5B) writes surprisingly fluent text. GPT-3 (2020, **175B**) can do new tasks from a few examples in the prompt, with no retraining. That's called *in-context learning*. **Scaling laws** (2020) show that loss falls predictably as you add data, parameters and compute, so labs start scaling hard.

**2022: ChatGPT.** OpenAI adds **instruction tuning** and **RLHF** (reinforcement learning from human feedback) to GPT-3.5 and wraps it in a chat window. It reportedly reaches 100 million users in about two months. AI becomes a product, not a research project.

**2023 onward: the applied era.** GPT-4, Claude, Gemini and open-weight models like Llama arrive. Models learn to **call tools** (functions), read images and handle long documents. **RAG** (retrieval-augmented generation) becomes the standard way to give models your own data. In 2024: **reasoning models** that think before answering, **computer use**, and **MCP** (Model Context Protocol), a standard way to plug tools into models. **This era is your job market**: building reliable products from these models.

### 1.4 Why Transformers won: the most important story here

![RNN vs Transformer](assets/00/f05_rnn_vs_transformer.png)

Before 2017, language models were **RNNs** (recurrent neural networks) and their upgrade, **LSTMs**. They read text **one word at a time**, updating a small memory vector `h` at each step.

That design has two problems:

1. **It's slow and can't be parallelised.** Step 8 needs the result of step 7. A GPU has thousands of cores that want to work *at the same time*, and an RNN makes them wait in line. So you can't train on internet-scale data in reasonable time.
2. **It forgets.** Everything the model knows about word 1 must squeeze through that small `h` box at every step. By word 50 it has mostly faded. LSTMs help but don't fix it. Technically, gradients shrink as they pass back through many steps (*vanishing gradients*).

**The Transformer's idea:** let every word look **directly** at every other word, and learn **how much** to look at each. That's attention.

![Attention matrix](assets/00/f06_attention_matrix.png)

How to read this table: each **row** is a word asking "which earlier words help me understand myself?" Each row's numbers add up to 1. Look at the row for **"it"**: most of its attention goes to **"cat"**. That's how the model works out what "it" refers to, in one step, however far apart the words are.

How attention works, in brief (you'll code it in roadmap item 4). Every token makes three vectors:

- a **Query**: "what am I looking for?"
- a **Key**: "what do I contain?"
- a **Value**: "what will I pass on if you pick me?"

Each query is compared with every key (a dot product: similar means a high score). The scores go through **softmax** to become weights that add up to 1. Then the token takes the weighted mix of the values.

Why this matters:

- **Parallel.** All tokens are processed at once with big matrix multiplications, which is exactly what GPUs are built for.
- **No forgetting by distance.** Word 1 and word 1,000 are one step apart.
- **It scales.** Parallel training meant labs could train on trillions of tokens. Scaling laws showed that bigger reliably means better. That's the road from the Transformer to GPT-3 to ChatGPT.

> Transformers didn't win because each step is smarter. They won because they **scale**.

The cost: every token compares with every other token, so compute grows roughly with the **square** of the length. Doubling the prompt can mean about 4× the attention work. That's why long prompts are slower and cost more, and why tricks like the **KV cache** exist (roadmap item 5).

### 1.5 Three Transformer families

| Family | Reads | Good at | Examples |
|---|---|---|---|
| **Encoder-only** | The whole text, both directions | Understanding: classify, search, **embeddings** | BERT and most embedding models |
| **Decoder-only** | Left to right, predicting the next token | **Generating** text: chat, code, agents | GPT and Llama-style LLMs |
| **Encoder-decoder** | Input with the encoder, output with the decoder | Translating, summarising | T5, the original 2017 Transformer |

In applied AI work you'll mostly use decoder models for generation and encoder models for embeddings in RAG.

### 1.6 How a chat model is made

![The three stages of making a chat model](assets/00/f07_three_stages.png)

1. **Pretraining.** The model reads trillions of tokens and learns to predict the next one. To do that well it has to absorb grammar, facts, reasoning patterns and code. The result is a **base model**. It's knowledgeable, but if you ask it a question it might just continue with more questions. This takes months and huge GPU clusters.
2. **Instruction tuning** (supervised fine-tuning). Train on many examples of *instruction → good response*. Now it behaves like an assistant.
3. **RLHF / preference tuning.** Show people (or another AI) two answers and ask which is better. The model is tuned to prefer answers people prefer: helpful, honest, harmless. This step turned GPT-3.5 into ChatGPT.

**Where you come in:** applied AI engineers mostly **use** the finished model through an API, with good prompts, retrieved context (RAG), tools and evals. When that isn't enough, you **fine-tune**, which is a small stage 2 on your own data (roadmap items 14–15).

### 1.7 Open vs closed models

- **Closed (API) models** like GPT, Claude and Gemini: you send text to the provider and pay per token. They're the strongest and need no infrastructure, but your data goes to the provider.
- **Open-weight models** like Llama, Mistral and Qwen: you download the weights and run them yourself or on a host such as Hugging Face (roadmap item 6). You get more control, privacy and fine-tuning, but you run the infrastructure.

---

## Part 2: Deep learning, backprop and NLP

### 2.1 One neuron

![One artificial neuron](assets/00/f08_neuron.png)

A neuron does three things:

1. **Multiply** each input by a **weight** (how important that input is; negative means it votes against).
2. **Add** them up, plus a **bias** (a nudge that sets how easily it fires).
3. Pass the total through an **activation function**.

In code:

```python
inputs  = [1, 0, 1]      # sunny, raining, tired
weights = [3, -5, -2]
bias    = 0
z = sum(x * w for x, w in zip(inputs, weights)) + bias   # 1
output = max(0, z)                                        # ReLU → 1
```

The **weights and biases are the parameters**, the numbers training adjusts. When someone says a model has "70 billion parameters", they mean 70 billion of these numbers.

### 2.2 Activation functions: why networks can learn curves

![Activation functions](assets/00/f09_activations.png)

Without an activation, a neuron is just `w·x + b`, a straight line. Stack 100 straight-line layers and you still get one straight line. The maths collapses. Activations **bend** the output, so stacked layers can model curves, edges, faces and grammar.

- **Sigmoid** squashes to 0–1. It was the classic choice, now mostly used for final yes/no outputs.
- **Tanh** squashes to −1 to 1.
- **ReLU** (`max(0, z)`) is simple, fast and the most common default. It helped deep learning take off because its gradient doesn't fade for positive inputs.
- **GELU** is a smooth ReLU, used inside most Transformers.

### 2.3 A network is layers of neurons

![A neural network](assets/00/f10_network.png)

- **Input layer:** the raw numbers (pixel values, or token vectors).
- **Hidden layers:** each one combines the previous layer's outputs into more abstract features. In an image network, early layers find **edges**, middle layers find **shapes**, and later layers find **ears and whiskers**. Nobody programs those features. They **emerge** from training. That's the big win over the feature-engineering era.
- **Output layer:** the answer, usually turned into probabilities with **softmax**, so cat 0.92 and dog 0.08 add up to 1.

"Deep" just means many hidden layers. Counting parameters for the small net above (3 → 4 → 4 → 2): weights 3·4 + 4·4 + 4·2 = 36, and biases 4 + 4 + 2 = 10, so **46** in total.

### 2.4 Loss: measuring how wrong the model is

Training needs a single number that says "how bad was that?" That number is the **loss**. Lower is better.

- **Mean squared error** for predicting numbers: `(prediction − target)²`. A house-price model guesses 300k for a 350k house, and the squared error penalises big misses heavily.
- **Cross-entropy** for picking a class or the **next token**: `−log(probability given to the right answer)`.

![Cross-entropy loss](assets/00/f11_cross_entropy.png)

If the model gave the right answer 90% probability, the loss is 0.11, which is small. If it gave it 10%, the loss is 2.30, which is big. **LLM pretraining minimises exactly this**, averaged over trillions of next-token guesses. That number is the "loss" in every LLM training chart.

### 2.5 The training loop

![The training loop](assets/00/f12_training_loop.png)

1. **Forward pass:** feed in a batch of examples and get predictions.
2. **Loss:** compare the predictions with the right answers.
3. **Backward pass (backprop):** work out each weight's share of the blame, called its **gradient**.
4. **Update:** move every weight a little in the direction that reduces the loss.

Vocabulary you'll hear:

| Word | Meaning |
|---|---|
| **Batch** | The group of examples processed together in one step (for example 32 images) |
| **Step / iteration** | One forward + backward + update |
| **Epoch** | One full pass over the whole training set |
| **Learning rate (lr)** | How big each update step is |
| **Optimizer** | The update rule. Plain gradient descent, or **Adam**, the usual default, which adapts the step size per weight |
| **Train / validation / test split** | Learn on train, tune choices on validation, report the final score on test, which the model never saw |

#### Learning vs memorising

![Underfitting, good fit and overfitting](assets/00/f13_fitting.png)

- **Underfit:** the model is too simple, so it misses the pattern. Training loss stays high.
- **Overfit:** the model memorised the training data, noise included. Training loss keeps falling, but **validation loss starts rising**. It will fail on new data.
- The fix: watch validation loss and stop when it bottoms out. Get more data, or use regularisation such as dropout.

This matters directly to applied AI. **Evals** (roadmap item 17) exist because looking good on examples you've seen proves nothing.

### 2.6 Gradient descent: walking downhill

The **gradient** is the slope of the loss with respect to each weight. It says "if you increase this weight a little, the loss goes up (positive) or down (negative) by this much." To reduce loss, step **against** the slope:

```
new_weight = weight − learning_rate × gradient
```

Here's the smallest possible example, with real numbers. The model is `pred = w · x`, with x = 2 and target = 6, so the right answer is w = 3. Start at w = 1 with a learning rate of 0.1.

![Gradient descent on a real loss curve](assets/00/f14_gradient_descent.png)

| | Calculation | Result |
|---|---|---|
| Forward | pred = 1 × 2 | 2 |
| Loss | (2 − 6)² | **16** |
| Gradient | dLoss/dw = 2·(pred − target)·x = 2·(−4)·2 | −16 |
| Update | w = 1 − 0.1·(−16) | **2.6** |
| Check | pred = 5.2, loss = (5.2 − 6)² | **0.64** |

The gradient is **negative**, which means increasing `w` lowers the loss. Subtracting a negative number *increases* `w`. One step takes the loss from 16 to 0.64. Run `python experiments/00_backprop_one_weight.py` to watch it reach w = 2.9999.

#### Learning rate: the most important setting

![Effect of different learning rates](assets/00/f15_learning_rates.png)

- **Too small** (0.02): every step is safe but tiny. After 8 steps the loss is still 0.98.
- **Just right** (0.1): the loss is 0.00 after 8 steps.
- **Too big** (0.24): it overshoots, zig-zags across the valley and settles slowly.
- **Far too big** (0.27): each overshoot is bigger than the last, and the loss *explodes* to 172.

When fine-tuning runs go wrong, the learning rate is the first thing to check.

<!-- widget:gd -->

### 2.7 Backpropagation: blame flows backwards

One weight is easy. A real network has billions in a chain, and changing an early weight affects everything after it. **Backpropagation** computes every gradient in one backward sweep using the **chain rule** from calculus: *the slope through a chain = the product of the slopes of each link.*

![Backprop through two weights](assets/00/f16_backprop_chain.png)

Step by step, with x = 1, w1 = 2, w2 = 3 and target 10:

1. **Forward:** h = w1·x = 2, then y = w2·h = 6, then loss = (6 − 10)² = 16.
2. **Start at the end:** dL/dy = 2·(y − 10) = −8. ("If y goes up, loss goes down 8 per unit.")
3. **Gradient for w2:** y = w2·h, so a change in w2 moves y by h. Then dL/dw2 = dL/dy × h = −8 × 2 = **−16**.
4. **Pass the blame back to h:** y = w2·h, so dL/dh = dL/dy × w2 = −8 × 3 = −24.
5. **Gradient for w1:** h = w1·x, so dL/dw1 = dL/dh × x = −24 × 1 = **−24**.
6. **Update** with lr 0.01: w1 = 2.24, w2 = 3.16, and the new loss is **8.54**, down from 16.

Notice that step 4 **reused** dL/dy from step 2. That reuse is the whole trick. Each layer passes its gradient back to the layer before, so one backward pass costs about the same as one forward pass, even with billions of weights. In PyTorch you never do this by hand:

```python
loss.backward()      # backprop: fills in .grad for every weight
optimizer.step()     # update: w = w − lr × grad (or Adam's version)
optimizer.zero_grad()
```

**Vanishing gradients:** multiplying many small slopes together (e.g. 0.5 × 0.5 × … 50 times) gives almost zero, so early layers stop learning. This is the real reason RNNs forgot long-ago words. ReLU, residual (skip) connections and normalisation layers are the fixes, and Transformers use all three.

### 2.8 NLP: how computers learned language

![How NLP evolved](assets/00/f17_nlp_evolution.png)

1. **Rules (1950s–90s):** linguists hand-write grammar. It breaks on slang, typos and ambiguity.
2. **Statistics (1990s–2000s):**
   - **Bag of words:** represent a text by word counts. *"not good, actually bad"* and *"not bad, actually good"* get **identical** counts, because word order is lost.
   - **N-grams:** count pairs or triples ("New York", "New York City") to predict the next word. They can't see far back, and most long phrases never appear in the data.
3. **Word embeddings (2013):** represent each word as a short list of numbers learned from context. *"You shall know a word by the company it keeps."*
4. **RNNs / LSTMs (2014–17):** read in order, with memory. Better, but slow and forgetful (section 1.4).
5. **Transformers (2017 onward):** attention over everything. These are today's LLMs.

### 2.9 Embeddings: meaning as numbers

![One-hot vs embedding](assets/00/f18_onehot_vs_embedding.png)

The naive way to give a word to a network is **one-hot**: a vector as long as the vocabulary, with a single 1. It's huge, and every word is equally different from every other, so "cat" is as far from "dog" as from "pizza".

An **embedding** is a short, dense vector (hundreds to a few thousand numbers) that the model **learns**. Words used in similar contexts end up with similar vectors.

![Embedding space](assets/00/f19_embedding_space.png)

- **Similar meanings sit close together:** cat near kitten, pizza near pasta.
- **Directions carry meaning:** the famous word2vec result is *king − man + woman ≈ queen*.
- **Context matters:** older embeddings gave "bank" one vector. A Transformer gives "bank" in *river bank* a different vector from "bank" in *bank loan*, because attention mixes in the surrounding words. These are called **contextual embeddings**.

**Why you care:** **semantic search** and **RAG** (roadmap item 8) work by turning documents and questions into embeddings and finding the closest ones. Closeness is usually measured with **cosine similarity**, the angle between two vectors.

### 2.10 Tokens: what the model actually reads

![From text to tokens to next-token probabilities](assets/00/f20_text_to_tokens.png)

LLMs don't read words or letters. They read **tokens**, which are word pieces, made by a tokenizer (usually **BPE**, byte-pair encoding, which learns the most common chunks of text).

- Common words are one token (`" pizza"`). Rare words are split (`"Un" + "believ" + "able"`). The leading space is often part of the token.
- English averages about **4 characters per token**, roughly ¾ of a word. Many other languages, code and numbers use **more tokens** for the same content.
- Each token maps to an **ID**, each ID maps to an **embedding vector**, the Transformer layers process the vectors, and the output is a probability for **every token in the vocabulary**: often 100,000 or more possibilities.

Tokens explain several odd LLM behaviours. Models can be bad at counting letters (`"strawberry"` might be 2–3 tokens, not 10 letters), and they're inconsistent with digits, because numbers get split unpredictably.

**Why you care:** you **pay per token** (input and output separately), **context limits** are counted in tokens, and **speed** depends on how many tokens are generated.

### 2.11 Generation: one token at a time

![The generation loop](assets/00/f22_generation_loop.png)

An LLM generates text with a loop: predict a probability for every possible next token, pick one, append it, and run again. This is called **autoregressive** generation. That's all "writing" is.

How it picks is called **sampling**, and **temperature** controls it:

![Temperature](assets/00/f21_temperature.png)

- **Temperature near 0:** almost always picks the top token. It's consistent and repeatable. Use it for extraction, classification and code.
- **Temperature 1:** the model's own probabilities.
- **High temperature:** flatter odds, more variety, and more nonsense ("dinosaurs" becomes possible).
- **Top-p** (nucleus sampling) is a related setting: only sample from the smallest set of tokens whose probabilities add up to p (for example 0.9).

<!-- widget:temp -->

### 2.12 What this means for your job

| Fact from this lesson | What it means at work |
|---|---|
| An LLM is a **next-token predictor** trained to sound plausible | It can **hallucinate**: fluent, confident and wrong. Ground it with RAG, make it cite sources, and measure with evals |
| Knowledge is frozen at **pretraining** | It doesn't know recent events or **your** company's data. Use RAG, tools or fine-tuning |
| Everything is **tokens** | Cost, context limits and speed are all in tokens. Count them |
| **Context window** = all the model sees in one call | Choosing what to put in it is **context engineering** (item 9). Agent **memory** (item 12) is about managing it across calls |
| Attention cost grows with **length²** | Long prompts are slower and dearer. The KV cache and summarisation help |
| **Embeddings** capture meaning | The basis of semantic search, RAG, clustering and deduplication |
| **Temperature** controls randomness | Use a low value for reliable pipelines and a higher value for brainstorming |
| **Overfitting** is real | Never trust a demo on examples you picked. Build an eval set (item 17) |
| Learning rate, loss and epochs | You'll set these yourself when fine-tuning (items 14–15) |

---

## Glossary

| Term | Meaning |
|---|---|
| Parameter / weight | A number inside the model that training adjusts |
| Bias | An extra learnable number added before the activation |
| Activation | The bend (ReLU, GELU…) that lets networks learn non-linear patterns |
| Loss | A single number for how wrong the model is |
| Gradient | The slope of the loss for one weight: which way and how strongly to change it |
| Backpropagation | The chain rule run backwards to get every gradient in one pass |
| Gradient descent | Updating weights against the gradient: `w − lr × grad` |
| Learning rate | Step size for each update |
| Epoch / batch | One pass over the data / the examples in one step |
| Overfitting | Memorising the training data instead of learning the pattern |
| Token | A chunk of text (often part of a word) that the model reads and writes |
| Embedding | A learned vector of numbers that captures meaning |
| Attention | Each token taking a weighted mix of the other tokens' information |
| Softmax | Turns scores into probabilities that add up to 1 |
| Context window | The maximum number of tokens the model can see at once |
| Pretraining / fine-tuning | Learning general language from huge data / adapting to a specific task |
| RLHF | Tuning a model on human preferences between answers |
| Temperature | How random the next-token choice is |

---

## Self-check

Try each question before opening its answer.

<details markdown="1">
<summary>1. Why did symbolic AI and expert systems hit a wall?</summary>

Every situation needed a hand-written rule. The real world has endless exceptions, so the systems were brittle and too costly to maintain. This is the knowledge bottleneck. ML avoids it by learning rules from data.
</details>

<details markdown="1">
<summary>2. Backprop was popularised in 1986. Why did deep learning only take off in 2012?</summary>

Two ingredients were missing: enough labelled data (ImageNet) and enough parallel compute (GPUs with CUDA). Better tricks like ReLU and dropout helped too.
</details>

<details markdown="1">
<summary>3. Give two reasons RNNs couldn't scale the way Transformers do.</summary>

They process tokens one after another, so they can't use GPU parallelism. And information from early tokens fades because of vanishing gradients through a long chain. Attention sees all tokens at once and links any two tokens directly.
</details>

<details markdown="1">
<summary>4. In the one-weight example, why did w go UP when the gradient was −16?</summary>

The update is `w − lr × grad` = 1 − 0.1 × (−16) = 1 + 1.6. A negative gradient means "loss falls as w rises", so the update moves w up.
</details>

<details markdown="1">
<summary>5. Your training loss keeps falling but validation loss started rising at epoch 20. What's happening and what do you do?</summary>

The model is overfitting: memorising the training data. Stop around epoch 20 (early stopping), add more or more varied data, or add regularisation.
</details>

<details markdown="1">
<summary>6. Your support bot confidently invents a refund policy. Explain why, and name two fixes.</summary>

It's a next-token predictor that produces plausible text, and it was never trained on your policy. Fixes: RAG, meaning you retrieve the real policy and put it in the prompt; instruct it to answer only from that context and say "I don't know" otherwise; and add evals that check answers against the source.
</details>

<details markdown="1">
<summary>7. Which three stages turn raw internet text into a chat assistant?</summary>

Pretraining (predict the next token: a base model), instruction tuning (follow instructions), then RLHF or preference tuning (prefer helpful, safe answers).
</details>

<details markdown="1">
<summary>8. You're extracting invoice fields into JSON. Which temperature, and why?</summary>

Low, close to 0. You want the same, most-likely answer every time, not creative variety.
</details>

<details markdown="1">
<summary>9. Why might the same paragraph cost more tokens in Hindi than in English?</summary>

Tokenizers learn their chunks mostly from English-heavy data. Other scripts and languages get split into more, smaller pieces, so the same content uses more tokens. That means more cost and less room in the context window.
</details>

---

**Next:** roadmap item 1, **Neural networks** (course Phase 3). We'll build a small network from scratch in Python with NumPy, then the same network in PyTorch.
