from gpt import GPT

model, chars = GPT.load("model.npz")
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}

print("type a start of text, empty line to quit")
while True:
    prompt = input("\nyou: ")
    if not prompt:
        break
    ids = [stoi[c] for c in prompt if c in stoi]
    if not ids:
        print("none of these characters are in the training text")
        continue
    output = model.generate(ids, 300, temperature=0.8)[0]
    print("".join(itos[i] for i in output.tolist()))
