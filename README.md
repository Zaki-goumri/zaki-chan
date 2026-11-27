# zaki-chan

A tiny GPT language model written from scratch with numpy. No PyTorch, no TensorFlow: every layer, including its backward pass, is written by hand.

It reads and writes text **one character at a time**. It was trained on Shakespeare and on Moroccan Darija written in Arabic letters.

```
you: O Romeo, Romeo! wherefore art thou Romeo?
O Romeo, Romeo! wherefore art thou Romeo?
At some stands fellow that is something hell,
as will not be perceived me.
Sirrah, simple mad to this true buried show,
```

It is a learning project. It has about 115,000 weights. Real small models (SLMs) have hundreds of millions.

---

## How it works

### The big idea

A language model does one thing: **given some text, guess the next character**.

To write a sentence, it guesses one character, adds it to the text, and guesses again. It repeats this until it has enough text.

Training teaches it to guess well. We show it real text, let it guess each next character, measure how wrong it was, and adjust its weights a little. After thousands of rounds, the guesses get good.

### From text to numbers

The model only works with numbers. Each character gets an ID:

```
"a" -> 0, "b" -> 1, "c" -> 2, ...
"KING" -> [23, 21, 26, 19]
```

The list of all characters is the **vocabulary**. Shakespeare uses about 80, the Darija text about 72.

### The path through the model

```
character IDs           (batch, seq_len)
   |
Embedding               each ID becomes a vector of 64 numbers
   |
+ Positional encoding   adds "I am at position 0, 1, 2..."
   |
Transformer block x 2   characters look at each other and mix information
   |
Layer norm              keeps numbers in a stable range
   |
Linear                  one score per character in the vocabulary
   |
logits                  (batch, seq_len, vocab_size)
```

The output is a score for every possible next character, at every position. Softmax turns the scores into probabilities.

### Each part

**Embedding** (`embadding.py`)
A table with one row of 64 numbers per character. The model looks up the row for each ID. These numbers are learned: characters used in similar ways end up with similar vectors.

**Positional encoding** (`positional_encoding.py`)
Attention alone does not know the order of characters. "dog bites man" would look the same as "man bites dog". So we add a learned vector for each position, like GPT-2 does.

**Multi-head attention** (`multihead_attention.py`)
The core of the model. Each character asks "which earlier characters matter to me?":

1. Each character makes three vectors: a **query** (what I look for), a **key** (what I contain) and a **value** (what I share).
2. The score between two characters is query · key. A high score means "pay attention to this one".
3. A **causal mask** blocks every character from seeing future characters. Otherwise it could cheat by looking at the answer.
4. Softmax turns the scores into weights. Each character takes a weighted mix of the values.
5. This happens in 4 **heads** in parallel. Each head can learn a different pattern, for example one for the previous letter and one for the start of the word.

**Feed forward** (`feed_forward.py`)
Two linear layers with ReLU between them. After attention mixes information between characters, this step processes each character on its own.

**Layer normalization** (`normalization.py`)
Rescales each vector to mean 0 and spread 1, then applies a learned scale and shift. This keeps training stable.

**Transformer block** (`transformer.py`)
Puts it together, "pre-norm" style like GPT-2:

```
x = x + attention(norm(x))
x = x + feed_forward(norm(x))
```

The `x + ...` is a **skip connection**. Each block only adds a change on top of its input. This lets the signal and the gradients flow through many layers easily.

**Loss** (`cross_entropy_loss.py`)
Measures how wrong the guesses are. If the model gave the right next character a probability of p, the loss is -log(p). A sure, correct guess gives a loss near 0, and a bad guess gives a big loss. We average it over every position.

### Learning: backward pass

Every layer has a `forward` (compute the output) and a `backward` (compute gradients).

A gradient says: "if this weight goes up a little, how much does the loss change?". `backward` runs through the layers in reverse order and uses the chain rule to compute a gradient for every weight.

Then each weight takes a small step against its gradient:

```python
p -= learning_rate * g
```

This is plain gradient descent (SGD). Repeat it thousands of times and the loss goes down.

Each layer's `backward` was checked against numeric gradients (nudge a weight, measure how the loss changes).

### Writing text: generation

`GPT.generate`:

1. Run the prompt through the model.
2. Take the probabilities for the last position.
3. Pick a character at random by those probabilities.
4. Add it to the text and repeat.

**Temperature** controls the randomness. Low (0.2) gives safe, repetitive text. High (1.2) gives creative but messy text. 0.8 is a good middle.

---

## Files

| file | what it does |
|---|---|
| `backend.py` | uses CuPy on an NVIDIA GPU, numpy otherwise; all math is float32 |
| `linear.py` | fully connected layer |
| `relu.py` | ReLU activation |
| `softmax.py` | softmax and its backward |
| `normalization.py` | layer normalization |
| `feed_forward.py` | linear -> ReLU -> linear |
| `embadding.py` | character embedding table |
| `positional_encoding.py` | learned position vectors |
| `multihead_attention.py` | causal multi-head self-attention |
| `transformer.py` | one transformer block |
| `cross_entropy_loss.py` | the loss |
| `gpt.py` | the full model, plus `generate`, `save` and `load` |
| `tokenizer.py` | character tokenizer class (not used by `train.py` yet) |
| `train.py` | training script |
| `chat.py` | type a start of text and the model continues it |
| `dataset/alllines.txt` | Shakespeare, 4.5 MB |
| `dataset/darija_ar.txt` | Moroccan Darija in Arabic letters, 48,777 sentences, from the [Darija Open Dataset](https://github.com/darija-open-dataset/dataset) |
| `models/model_en.npz` | trained Shakespeare model |
| `models/model_darija.npz` | trained Darija model |

---

## Setup

```bash
python -m venv .venv
.venv/bin/pip install numpy
```

## Train

The settings are at the top of `train.py`:

```python
seq_len = 64
batch_size = 16
learning_rate = 0.1
steps = 30000
```

and the model size is set where `GPT(...)` is created (`d_model=64, num_heads=4, num_layers=2`).

Run:

```bash
.venv/bin/python train.py
```

It prints the loss every 100 steps, saves `model.npz` at the end, and prints a sample.

To train on Darija, point `train.py` at the other file and change the prompt:

```python
with open("dataset/darija_ar.txt", encoding="utf-8") as f:
prompt = [stoi[c] for c in "واش"]
```

### Train on a free GPU (Google Colab)

On a CPU, numpy is slow. Colab gives a free NVIDIA T4 GPU, and `backend.py` uses it automatically through CuPy.

1. Zip the project: `zip -r zaki-chan.zip *.py dataset`
2. In Colab: **Runtime -> Change runtime type -> T4 GPU**.
3. Upload the zip, then:
   ```python
   !unzip -o /content/zaki-chan.zip -d /content/zaki-chan
   %cd /content/zaki-chan
   !python train.py
   ```
   The first line should say `running on GPU`.
4. Download `model.npz` from the Files panel.

On the GPU, use a bigger batch so it has enough work: `batch_size = 128`, `learning_rate = 0.5`.

## Chat

`chat.py` loads `model.npz` from the project folder. Copy the model you want there first:

```bash
cp models/model_en.npz model.npz
.venv/bin/python chat.py
```

Type the start of some text, like `ROMEO:` or `واش`. The model continues it for 300 characters. An empty line quits.

It is not a chatbot. It never learned questions and answers, only how to continue text in the style it was trained on.

---

## Results

Shakespeare, 10,000 steps on a Colab T4 (`batch_size = 128`, `learning_rate = 0.5`): loss went from about 4.4 to about 1.56.

Loss 1.56 means the model is about as unsure as picking between 4 or 5 characters (e^1.56 ≈ 4.8), out of about 80. A loss far below 1 on this kind of data usually means the model is memorizing, not learning.

## Limits

- **Tiny:** 2 layers and 64 numbers per character. It learns spelling, common words and style, but not meaning.
- **Short memory:** it only sees the last 64 characters.
- **Plain SGD:** simple to understand, but slower to learn than Adam.
- **Character level:** real models use word pieces ("the", "ing") and vocabularies of 50,000+ tokens.

## Ideas for next steps

- Add the Adam optimizer.
- Make it bigger: `num_layers = 4`, `d_model = 128`, `seq_len = 128`.
- Keep 10% of the text aside and measure the loss on it, to catch memorizing.
- Replace learned positions with RoPE (rotary position encoding), like Llama.
