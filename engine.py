import time
import numpy as np
import torch
import torch.optim as optim

from model import PolicyNet, make_windows, strategy_returns, sharpe_loss


def walk_forward(
    X: np.ndarray,          # (T, F) causal features, already scaled
    fwd_ret: np.ndarray,    # (T,) forward 1-bar log return aligned to X
    window: int = 24,
    train_lookback: int = 6000,
    retrain_every: int = 1000,
    epochs: int = 25,
    lr: float = 3e-3,
    cost_per_turn: float = 0.00005,
    hidden: int = 24,
    seed: int = 7,
    verbose: bool = True,
):
    """
    True walk-forward, no look-ahead:
      - At each retrain point r, the network is (re)trained ONLY on data
        strictly before r (the trailing `train_lookback` window).
      - It then trades the next `retrain_every` bars out-of-sample, unseen
        during that training step.
      - This repeats forward through the whole dataset -> the network keeps
        adapting to the latest regime ("adaptive").
    """
    torch.manual_seed(seed)
    T, F = X.shape
    Xt = torch.tensor(X, dtype=torch.float32)
    rt = torch.tensor(fwd_ret, dtype=torch.float32)

    all_windows = make_windows(Xt, window)          # (T-window+1, window, F)
    aligned_fwd = rt[window - 1:]                     # fwd_ret aligned to window end
    N = all_windows.shape[0]

    oos_positions = np.full(N, np.nan)
    oos_pnl = np.full(N, np.nan)
    fold_bounds = []            # (start, end) per retrain, for fold-level analysis
    fold_grad_importance = []   # mean |d position / d feature| per fold, shape (F,)

    net = PolicyNet(n_features=F, hidden=hidden, window=window)
    opt = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)

    start = train_lookback
    t0 = time.time()
    n_retrains = 0
    while start < N:
        end_train = start                     # train strictly on [train_start, start)
        train_start = max(0, end_train - train_lookback)
        test_end = min(N, start + retrain_every)

        Xtr = all_windows[train_start:end_train]
        rtr = aligned_fwd[train_start:end_train]

        # --- (re)train net on trailing window only ---
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            pos = net(Xtr)
            pnl = strategy_returns(pos, rtr, cost_per_turn)
            turnover_penalty = torch.abs(pos - torch.roll(pos, 1, dims=0)).mean()
            loss = (
                sharpe_loss(pnl)
                + 1e-3 * (pos ** 2).mean()      # discourages max-leverage saturation
                + 5e-2 * turnover_penalty       # discourages churn beyond what raw cost already penalizes
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        n_retrains += 1

        # --- trade forward, strictly out-of-sample, net stays fixed ---
        net.eval()
        Xte = all_windows[start:test_end].clone().requires_grad_(True)
        rte = aligned_fwd[start:test_end]
        pos_te = net(Xte)
        pnl_te = strategy_returns(pos_te, rte, cost_per_turn)

        # gradient-based feature importance: how sensitive is the position
        # decision to each feature, averaged over this fold's OOS window
        net.zero_grad()
        pos_te.sum().backward()
        grad_importance = Xte.grad.abs().mean(dim=(0, 1)).detach().numpy()  # (F,)
        fold_grad_importance.append(grad_importance)
        fold_bounds.append((start, test_end))

        oos_positions[start:test_end] = pos_te.detach().numpy()
        oos_pnl[start:test_end] = pnl_te.detach().numpy()

        if verbose:
            print(f"  retrain {n_retrains:3d}  bars [{start:6d}:{test_end:6d})  "
                  f"train_loss={loss.item(): .4f}  elapsed={time.time()-t0:5.1f}s")

        start = test_end

    return oos_positions, oos_pnl, window, n_retrains, fold_bounds, fold_grad_importance
