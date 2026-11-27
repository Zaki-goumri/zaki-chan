import numpy

from backend import np, to_cpu
from embadding import EmbaddingLayer
from linear import Linear
from normalization import LayerNormalization
from positional_encoding import PositionalEncoding
from softmax import apply_softmax
from transformer import TransformerBlock


class GPT:
    def __init__(self, vocab_size, max_seq_len, d_model, num_heads, num_layers):
        self.config = [vocab_size, max_seq_len, d_model, num_heads, num_layers]
        self.max_seq_len = max_seq_len
        self.embedding = EmbaddingLayer(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(max_seq_len, d_model)
        self.blocks = [TransformerBlock(d_model, num_heads) for _ in range(num_layers)]
        self.final_norm = LayerNormalization(d_model)
        self.output = Linear(d_model, vocab_size)

    def forward(self, token_ids):
        x = self.embedding.forward(token_ids)
        x = self.pos_encoding.forward(x)
        for block in self.blocks:
            x = block.forward(x)
        x = self.final_norm.forward(x)
        return self.output.forward(x)

    def backward(self, grad):
        grad = self.output.backward(grad)
        grad = self.final_norm.backward(grad)
        for block in reversed(self.blocks):
            grad = block.backward(grad)
        grad = self.pos_encoding.backward(grad)
        self.embedding.backward(grad)

    def get_params(self):
        params, grads = [], []
        layers = [self.embedding, self.pos_encoding, *self.blocks, self.final_norm, self.output]
        for layer in layers:
            p, g = layer.get_params()
            params += p
            grads += g
        return params, grads

    def zero_grad(self):
        for grad in self.get_params()[1]:
            grad.fill(0)

    def save(self, path, chars):
        weights = [to_cpu(p) for p in self.get_params()[0]]
        numpy.savez(path, *weights, config=numpy.array(self.config), chars=numpy.array(chars))

    @classmethod
    def load(cls, path):
        data = numpy.load(path)
        model = cls(*data["config"].tolist())
        for i, p in enumerate(model.get_params()[0]):
            p[...] = np.asarray(data[f"arr_{i}"])
        return model, data["chars"].tolist()

    def generate(self, token_ids, max_new_tokens, temperature=1.0):
        token_ids = np.array(token_ids)
        if token_ids.ndim == 1:
            token_ids = token_ids[None, :]
        for _ in range(max_new_tokens):
            logits = self.forward(token_ids[:, -self.max_seq_len :])[:, -1, :]
            probs = apply_softmax(logits / temperature)
            random_values = np.random.rand(probs.shape[0], 1)
            next_ids = (np.cumsum(probs, axis=-1) < random_values).sum(axis=-1)
            next_ids = np.minimum(next_ids, probs.shape[-1] - 1)
            token_ids = np.concatenate([token_ids, next_ids[:, None]], axis=1)
        return token_ids
