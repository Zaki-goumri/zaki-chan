from backend import GPU, np
from cross_entropy_loss import CrossEntropyLoss
from gpt import GPT

print("running on", "GPU" if GPU else "CPU")

with open("dataset/alllines.txt") as f:
    text = "\n".join(line.strip().strip('"') for line in f)

chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text])

seq_len = 64
batch_size = 16
learning_rate = 0.1
steps = 30000

model = GPT(
    vocab_size=len(chars), max_seq_len=seq_len, d_model=64, num_heads=4, num_layers=2
)
loss_fn = CrossEntropyLoss()

for step in range(steps):
    starts = np.random.randint(0, len(data) - seq_len - 1, batch_size)
    positions = starts[:, None] + np.arange(seq_len)
    x = data[positions]
    y = data[positions + 1]

    logits = model.forward(x)
    loss = loss_fn.forward(logits, y)

    model.zero_grad()
    model.backward(loss_fn.backward())

    params, grads = model.get_params()
    for p, g in zip(params, grads):
        p -= learning_rate * g

    if step % 100 == 0:
        print(f"step {step}: loss {float(loss):.3f}")

model.save("model.npz", chars)
print("saved model.npz")

prompt = [stoi[c] for c in "KING"]
output = model.generate(prompt, 300, temperature=0.8)[0]
print("".join(itos[i] for i in output.tolist()))
