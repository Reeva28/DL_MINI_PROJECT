"""
rnn_model.py
============
Vanilla RNN for deadlock prediction.

Architecture
-----------
  Input  →  [RNN stack]  →  Dropout  →  FC(64)  →  ReLU  →  Dropout  →  FC(1)

The RNN processes the time series left-to-right; only the LAST hidden state
is used for classification (many-to-one pattern).

Why vanilla RNN?
  + Very fast to train; interpretable hidden state
  - Suffers from vanishing gradients on longer sequences
  - Cannot model long-range dependencies well
  Compare with LSTM which solves this via gating.
"""

import torch
import torch.nn as nn


class DeadlockRNN(nn.Module):
    """
    Parameters
    ----------
    input_size   : number of features per timestep (default 10)
    hidden_size  : number of hidden units per RNN layer (default 128)
    num_layers   : stacked RNN depth (default 2)
    dropout      : dropout probability between layers (default 0.3)
    bidirectional: use bidirectional RNN (default False)
    """

    def __init__(
        self,
        input_size: int = 10,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.rnn = nn.RNN(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,          # (batch, seq, feature)
            dropout     = dropout if num_layers > 1 else 0.0,
            bidirectional = bidirectional,
            nonlinearity  = "tanh",
        )

        classifier_in = hidden_size * self.num_directions
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(classifier_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),            # binary output (raw logit)
        )

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, seq_len, input_size)
        returns logits : (batch,)
        """
        # out: (batch, seq, hidden * directions)
        # h_n: (num_layers * directions, batch, hidden)
        out, h_n = self.rnn(x)

        # Take the last timestep's output (handles bidirectional automatically)
        last = out[:, -1, :]                   # (batch, hidden * directions)
        logits = self.classifier(last).squeeze(1)  # (batch,)
        return logits

    # ------------------------------------------------------------------
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self):
        return (
            f"DeadlockRNN("
            f"hidden={self.hidden_size}, layers={self.num_layers}, "
            f"bidir={self.bidirectional}, "
            f"params={self.count_parameters():,})"
        )


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = DeadlockRNN()
    print(model)
    x = torch.randn(32, 20, 10)   # batch=32, seq=20, features=10
    out = model(x)
    print(f"Output shape : {out.shape}")   # should be (32,)
    print(f"Sample logit : {out[0].item():.4f}")
