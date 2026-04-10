"""
lstm_model.py
=============
LSTM-based deadlock predictor.

Architecture
-----------
  Input  →  [LSTM stack]  →  Dropout  →  FC(64)  →  ReLU  →  Dropout  →  FC(1)

Why LSTM over vanilla RNN?
  The LSTM (Long Short-Term Memory) cell adds:
    • Forget gate  – decides what to erase from cell state
    • Input gate   – decides what new information to store
    • Output gate  – decides what to expose from cell state
    • Cell state c – a "conveyor belt" that carries long-range information

  This allows the model to remember that resource utilisation started
  climbing 10 timesteps ago, even when predicting now.

  Gating summary:
    f_t = σ(W_f·[h_{t-1}, x_t] + b_f)     # forget gate
    i_t = σ(W_i·[h_{t-1}, x_t] + b_i)     # input gate
    c̃_t = tanh(W_c·[h_{t-1}, x_t] + b_c) # candidate cell
    c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t      # new cell state
    o_t = σ(W_o·[h_{t-1}, x_t] + b_o)     # output gate
    h_t = o_t ⊙ tanh(c_t)                 # hidden state

  Tradeoff: ~4× more parameters than vanilla RNN per layer, slower training.
"""

import torch
import torch.nn as nn


class DeadlockLSTM(nn.Module):
    """
    Parameters
    ----------
    input_size   : number of features per timestep (default 10)
    hidden_size  : LSTM hidden dimension (default 128)
    num_layers   : stacked LSTM depth (default 2)
    dropout      : dropout probability (default 0.3)
    bidirectional: bidirectional LSTM (default False)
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
        self.hidden_size    = hidden_size
        self.num_layers     = num_layers
        self.bidirectional  = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size    = input_size,
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,
            dropout       = dropout if num_layers > 1 else 0.0,
            bidirectional = bidirectional,
        )

        classifier_in = hidden_size * self.num_directions
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(classifier_in, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x      : (batch, seq_len, input_size)
        returns: logits (batch,)
        """
        # out : (batch, seq, hidden * dirs)
        # h_n : (layers * dirs, batch, hidden)
        # c_n : (layers * dirs, batch, hidden)  — cell state (not used directly)
        out, (h_n, c_n) = self.lstm(x)

        last   = out[:, -1, :]                      # last timestep
        logits = self.classifier(last).squeeze(1)   # (batch,)
        return logits

    # ------------------------------------------------------------------
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self):
        return (
            f"DeadlockLSTM("
            f"hidden={self.hidden_size}, layers={self.num_layers}, "
            f"bidir={self.bidirectional}, "
            f"params={self.count_parameters():,})"
        )


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = DeadlockLSTM()
    print(model)
    x = torch.randn(32, 20, 10)
    out = model(x)
    print(f"Output shape : {out.shape}")
    print(f"Sample logit : {out[0].item():.4f}")
