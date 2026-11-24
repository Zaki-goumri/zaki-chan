import math

from backend import np
from linear import Linear
from softmax import apply_softmax, softmax_backward


class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.w_q = Linear(d_model, d_model)
        self.w_k = Linear(d_model, d_model)
        self.w_v = Linear(d_model, d_model)
        self.w_o = Linear(d_model, d_model)

        self.query = None
        self.key = None
        self.value = None
        self.attention_weights = None

    def split_heads(self, x):
        batch_size, seq_length, _ = x.shape
        x = x.reshape(batch_size, seq_length, self.num_heads, self.head_dim)
        return x.transpose(0, 2, 1, 3)

    def combine_heads(self, x):
        batch_size, num_heads, seq_length, head_dim = x.shape
        return x.transpose(0, 2, 1, 3).reshape(batch_size, seq_length, num_heads * head_dim)

    def forward(self, inputs):
        seq_length = inputs.shape[1]
        self.query = self.split_heads(self.w_q.forward(inputs))
        self.key = self.split_heads(self.w_k.forward(inputs))
        self.value = self.split_heads(self.w_v.forward(inputs))

        scores = (self.query @ self.key.transpose(0, 1, 3, 2)) * self.scale
        future = np.triu(np.ones((seq_length, seq_length), dtype=bool), k=1)
        scores = np.where(future, -1e9, scores)
        self.attention_weights = apply_softmax(scores)

        context = self.attention_weights @ self.value
        return self.w_o.forward(self.combine_heads(context))

    def backward(self, grad_output):
        grad_context = self.split_heads(self.w_o.backward(grad_output))

        grad_weights = grad_context @ self.value.transpose(0, 1, 3, 2)
        grad_value = self.attention_weights.transpose(0, 1, 3, 2) @ grad_context

        grad_scores = softmax_backward(self.attention_weights, grad_weights) * self.scale
        grad_query = grad_scores @ self.key
        grad_key = grad_scores.transpose(0, 1, 3, 2) @ self.query

        return (
            self.w_q.backward(self.combine_heads(grad_query))
            + self.w_k.backward(self.combine_heads(grad_key))
            + self.w_v.backward(self.combine_heads(grad_value))
        )

    def get_params(self):
        params, grads = [], []
        for layer in (self.w_q, self.w_k, self.w_v, self.w_o):
            p, g = layer.get_params()
            params += p
            grads += g
        return params, grads
