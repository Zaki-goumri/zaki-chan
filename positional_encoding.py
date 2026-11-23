from backend import DTYPE, np


class PositionalEncoding:
    def __init__(self, max_seq_len, d_model):
        self.max_seq_len = max_seq_len
        self.positions = (np.random.randn(max_seq_len, d_model) * 0.02).astype(DTYPE)
        self.gradients = np.zeros_like(self.positions)
        self.seq_len = None

    def forward(self, inputs):
        self.seq_len = inputs.shape[1]
        if self.seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {self.seq_len} is larger than max_seq_len {self.max_seq_len}"
            )
        return inputs + self.positions[: self.seq_len]

    def backward(self, prev_grad):
        self.gradients[: self.seq_len] += np.sum(prev_grad, axis=0)
        return prev_grad

    def get_params(self):
        return [self.positions], [self.gradients]
