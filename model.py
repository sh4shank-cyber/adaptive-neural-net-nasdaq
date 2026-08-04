"""
The network IS the strategy: it does not predict price and defer to a hand-coded
rule. It directly outputs a position in [-1, 1] (short..flat..long) for the next
bar, and is trained end-to-end by gradient descent to maximize a differentiable,
cost-aware, risk-adjusted return objective. This is "direct reinforcement" /
policy learning for trading (Moody & Saffell), not supervised price prediction.
"""
import torch
import torch.nn as nn


class PolicyNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 24, window: int = 24):
        super().__init__()
        self.window = window
        self.gru = nn.GRU(input_size=n_features, hidden_size=hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        # x: (batch, window, n_features)
        out, h = self.gru(x)
        last = out[:, -1, :]              # representation at current bar
        pos = torch.tanh(self.head(last)) # position in [-1, 1]
        return pos.squeeze(-1)


def make_windows(features: torch.Tensor, window: int):
    """features: (T, F) -> windows: (T-window+1, window, F), aligned so that
    windows[i] ends at raw index i+window-1 (uses only past & current bar)."""
    T = features.shape[0]
    idx = torch.arange(window).unsqueeze(0) + torch.arange(T - window + 1).unsqueeze(1)
    return features[idx]


def strategy_returns(positions: torch.Tensor, fwd_ret: torch.Tensor, cost_per_turn: float):
    """
    positions[t] is decided using info up to bar t, held to earn fwd_ret[t]
    (= log return from close[t] to close[t+1]). Transaction cost is charged
    on the change in position (turnover), proportional to |Δposition|.
    """
    turnover = torch.abs(positions - torch.roll(positions, 1, dims=0))
    turnover[0] = torch.abs(positions[0])  # entering from flat
    pnl = positions * fwd_ret - cost_per_turn * turnover
    return pnl


def sharpe_loss(pnl: torch.Tensor, eps: float = 1e-6):
    mean = pnl.mean()
    std = pnl.std()
    sharpe = mean / (std + eps)
    return -sharpe  # maximize Sharpe == minimize negative Sharpe
