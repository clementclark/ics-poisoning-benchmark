"""Anomaly detectors with one interface: fit(X_train) then score(X) -> one score per row.

Classic models come from PyOD. The two deep models are small PyTorch autoencoders
so they train on a laptop CPU in minutes. Both deep models accept trim > 0, the
"trimmed loss" defence: in each batch the highest-loss share of samples is
ignored, which limits how much a few poisoned rows can pull the model.

To add a model (e.g. USAD, TranAD), write a class with fit/score and register it
in DETECTORS at the bottom.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

MAX_FIT_ROWS = {"ocsvm": 10000, "knn": 20000}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class ResidualScorer:
    """Turns per-sensor reconstruction errors into one robust score per row.

    Raw squared error is dominated by a few noisy sensors (e.g. setpoints), which hides
    attacks on quiet sensors. As in GDN (Deng & Hooi, 2021), each sensor's error is
    normalised by its median and inter-quartile range on training data, and the row
    score is the mean of the `topk` largest normalised errors.
    """
    topk = 3

    def _fit_norm(self, E):
        self.med = np.median(E, axis=0)
        q75, q25 = np.percentile(E, [75, 25], axis=0)
        self.iqr = np.maximum(q75 - q25, 1e-6)

    def _aggregate(self, E):
        Z = np.abs(E - self.med) / self.iqr
        k = min(self.topk, Z.shape[1])
        return np.sort(Z, axis=1)[:, -k:].mean(axis=1)


class PCAResidual(ResidualScorer):
    """PCA reconstruction error (the SPE / Q statistic), standardised inputs.

    Replaces PyOD's weighted PCA, whose score divides by tiny eigenvalues and explodes
    (scores of 1e8) on ICS data with near-constant sensors.
    """

    def __init__(self, var=0.95, **kw):
        self.var = var

    def fit(self, X):
        from sklearn.decomposition import PCA as SKPCA
        self.mu, self.sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-3)
        Z = (X - self.mu) / self.sd
        self.pca = SKPCA(n_components=self.var, svd_solver="full").fit(Z)
        self._fit_norm(self._errors(X))
        return self

    def _errors(self, X):
        Z = (X - self.mu) / self.sd
        return (Z - self.pca.inverse_transform(self.pca.transform(Z))) ** 2

    def score(self, X):
        return self._aggregate(self._errors(X))


class PyODDetector:
    def __init__(self, name: str, seed: int = 0, **kw):
        self.name, self.seed = name, seed
        from pyod.models.hbos import HBOS
        from pyod.models.iforest import IForest
        from pyod.models.knn import KNN
        from pyod.models.ocsvm import OCSVM
        from pyod.models.pca import PCA
        factory = {
            "pca": lambda: PCA(random_state=seed),
            "iforest": lambda: IForest(n_estimators=200, random_state=seed, n_jobs=-1),
            "ocsvm": lambda: OCSVM(kernel="rbf", nu=0.01),
            "hbos": lambda: HBOS(n_bins=20),
            "knn": lambda: KNN(n_neighbors=5, method="mean", n_jobs=-1),
        }
        self.model = factory[name]()

    def fit(self, X):
        cap = MAX_FIT_ROWS.get(self.name)
        if cap and len(X) > cap:  # keep runtime laptop-friendly
            idx = np.random.default_rng(self.seed).choice(len(X), cap, replace=False)
            X = X[np.sort(idx)]
        self.model.fit(X)
        return self

    def score(self, X):
        return self.model.decision_function(X)


# ---------------------------------------------------------------------------
# deep models
# ---------------------------------------------------------------------------
def _trimmed_mean(per_sample_loss: torch.Tensor, trim: float) -> torch.Tensor:
    if trim <= 0:
        return per_sample_loss.mean()
    k = max(1, int(len(per_sample_loss) * (1 - trim)))
    return torch.topk(per_sample_loss, k, largest=False).values.mean()


class DenseAE(ResidualScorer):
    """Point-wise autoencoder; anomaly score = reconstruction error."""

    def __init__(self, seed=0, epochs=30, batch=256, lr=1e-3, trim=0.0, hidden=None, **kw):
        self.seed, self.epochs, self.batch, self.lr, self.trim, self.hidden = seed, epochs, batch, lr, trim, hidden

    def _build(self, d):
        h = self.hidden or max(16, d // 2)  # tiny layers (few sensors) can die and output the mean
        z = max(4, d // 4)
        return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, z), nn.ReLU(),
                             nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))

    def fit(self, X):
        torch.manual_seed(self.seed)
        dev = _device()
        self.net = self._build(X.shape[1]).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Xt = torch.tensor(X, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.batch):
                xb = Xt[perm[i:i + self.batch]].to(dev)
                loss = _trimmed_mean(((self.net(xb) - xb) ** 2).mean(dim=1), self.trim)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self._fit_norm(self._errors(X))
        return self

    @torch.no_grad()
    def _errors(self, X):
        dev = _device()
        out = []
        for i in range(0, len(X), 4096):
            xb = torch.tensor(X[i:i + 4096], dtype=torch.float32, device=dev)
            out.append(((self.net(xb) - xb) ** 2).cpu().numpy())
        return np.concatenate(out)

    def score_torch(self, X: torch.Tensor) -> torch.Tensor:
        """Differentiable score, used by the adaptive attack's surrogate."""
        return ((self.net(X) - X) ** 2).mean(dim=1)

    def score(self, X):
        return self._aggregate(self._errors(X))


class _LSTMAENet(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.enc = nn.LSTM(d, h, batch_first=True)
        self.dec = nn.LSTM(h, h, batch_first=True)
        self.out = nn.Linear(h, d)

    def forward(self, x):
        _, (hT, _) = self.enc(x)
        z = hT[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(z)
        return self.out(y)


class LSTMAE(ResidualScorer):
    """Sequence autoencoder on sliding windows; the score of a window is given to its last row."""

    def __init__(self, seed=0, window=30, stride=5, epochs=15, batch=128, lr=1e-3, trim=0.0, hidden=64, **kw):
        self.seed, self.w, self.stride = seed, window, stride
        self.epochs, self.batch, self.lr, self.trim, self.hidden = epochs, batch, lr, trim, hidden

    def _windows(self, X, stride):
        idx = np.arange(0, len(X) - self.w + 1, stride)
        return np.stack([X[i:i + self.w] for i in idx]), idx

    def fit(self, X):
        torch.manual_seed(self.seed)
        dev = _device()
        W, _ = self._windows(X, self.stride)
        self.net = _LSTMAENet(X.shape[1], self.hidden).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Wt = torch.tensor(W, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Wt), generator=g)
            for i in range(0, len(Wt), self.batch):
                xb = Wt[perm[i:i + self.batch]].to(dev)
                loss = _trimmed_mean(((self.net(xb) - xb) ** 2).mean(dim=(1, 2)), self.trim)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self._fit_norm(self._errors(X))
        return self

    @torch.no_grad()
    def _errors(self, X):
        """Per-sensor error of each window, given to the window's last row."""
        dev = _device()
        W, idx = self._windows(X, 1)
        E = np.zeros((len(X), X.shape[1]))
        for i in range(0, len(W), 2048):
            xb = torch.tensor(W[i:i + 2048], dtype=torch.float32, device=dev)
            E[idx[i:i + 2048] + self.w - 1] = ((self.net(xb) - xb) ** 2).mean(dim=1).cpu().numpy()
        E[: self.w - 1] = E[self.w - 1]  # first rows have no full window
        return E

    def score(self, X):
        return self._aggregate(self._errors(X))


class _LSTMForecastNet(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.lstm = nn.LSTM(d, h, num_layers=2, batch_first=True)
        self.out = nn.Linear(h, d)

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.out(y[:, -1])


class LSTMForecaster(ResidualScorer):
    """Forecasting detector (revision): an LSTM predicts row t from the previous `window` rows;
    the per-sensor squared prediction error is the residual, scored like the autoencoders."""

    def __init__(self, seed=0, window=30, stride=5, epochs=15, batch=128, lr=1e-3, trim=0.0, hidden=64, **kw):
        self.seed, self.w, self.stride = seed, window, stride
        self.epochs, self.batch, self.lr, self.trim, self.hidden = epochs, batch, lr, trim, hidden

    def _pairs(self, X, stride):
        idx = np.arange(self.w, len(X), stride)
        return np.stack([X[i - self.w:i] for i in idx]), X[idx], idx

    def fit(self, X):
        torch.manual_seed(self.seed)
        dev = _device()
        W, Y, _ = self._pairs(X, self.stride)
        self.net = _LSTMForecastNet(X.shape[1], self.hidden).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Wt, Yt = torch.tensor(W, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Wt), generator=g)
            for i in range(0, len(Wt), self.batch):
                b = perm[i:i + self.batch]
                xb, yb = Wt[b].to(dev), Yt[b].to(dev)
                loss = _trimmed_mean(((self.net(xb) - yb) ** 2).mean(dim=1), self.trim)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self._fit_norm(self._errors(X))
        return self

    @torch.no_grad()
    def _errors(self, X):
        dev = _device()
        W, Y, idx = self._pairs(X, 1)
        E = np.zeros((len(X), X.shape[1]))
        for i in range(0, len(W), 2048):
            xb = torch.tensor(W[i:i + 2048], dtype=torch.float32, device=dev)
            yb = torch.tensor(Y[i:i + 2048], dtype=torch.float32, device=dev)
            E[idx[i:i + 2048]] = ((self.net(xb) - yb) ** 2).cpu().numpy()
        E[: self.w] = E[self.w]
        return E

    def score(self, X):
        return self._aggregate(self._errors(X))


class USAD(ResidualScorer):
    """USAD (Audibert et al., 2020), revision: one encoder, two decoders trained adversarially
    on flattened windows. Score = a*|x - AE1(x)|^2 + b*|x - AE2(AE1(x))|^2 per sensor, averaged
    over the window and given to its last row (a = b = 0.5)."""

    def __init__(self, seed=0, window=10, stride=5, epochs=30, batch=256, lr=1e-3, trim=0.0, latent=None,
                 alpha=0.5, beta=0.5, **kw):
        self.seed, self.w, self.stride, self.epochs, self.batch, self.lr = seed, window, stride, epochs, batch, lr
        self.trim, self.latent, self.alpha, self.beta = trim, latent, alpha, beta

    def _windows(self, X, stride):
        idx = np.arange(0, len(X) - self.w + 1, stride)
        return np.stack([X[i:i + self.w].ravel() for i in idx]), idx

    def fit(self, X):
        torch.manual_seed(self.seed)
        dev = _device()
        self.d = X.shape[1]
        n = self.w * self.d
        z = self.latent or max(8, n // 8)
        enc = lambda: nn.Sequential(nn.Linear(n, n // 2), nn.ReLU(), nn.Linear(n // 2, n // 4), nn.ReLU(),
                                    nn.Linear(n // 4, z), nn.ReLU())
        dec = lambda: nn.Sequential(nn.Linear(z, n // 4), nn.ReLU(), nn.Linear(n // 4, n // 2), nn.ReLU(),
                                    nn.Linear(n // 2, n), nn.Sigmoid())
        self.E, self.D1, self.D2 = enc().to(dev), dec().to(dev), dec().to(dev)
        o1 = torch.optim.Adam(list(self.E.parameters()) + list(self.D1.parameters()), lr=self.lr)
        o2 = torch.optim.Adam(list(self.E.parameters()) + list(self.D2.parameters()), lr=self.lr)
        W, _ = self._windows(np.clip(X, 0, 1), self.stride)
        Wt = torch.tensor(W, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(1, self.epochs + 1):
            perm = torch.randperm(len(Wt), generator=g)
            for i in range(0, len(Wt), self.batch):
                xb = Wt[perm[i:i + self.batch]].to(dev)
                zb = self.E(xb)
                w1, w2 = self.D1(zb), self.D2(zb)
                w3 = self.D2(self.E(w1))
                l1 = _trimmed_mean((1 / ep) * ((xb - w1) ** 2).mean(1) + (1 - 1 / ep) * ((xb - w3) ** 2).mean(1), self.trim)
                o1.zero_grad(); l1.backward(); o1.step()
                zb = self.E(xb)
                w1, w2 = self.D1(zb), self.D2(zb)
                w3 = self.D2(self.E(w1))
                l2 = _trimmed_mean((1 / ep) * ((xb - w2) ** 2).mean(1) - (1 - 1 / ep) * ((xb - w3) ** 2).mean(1), self.trim)
                o2.zero_grad(); l2.backward(); o2.step()
        self._fit_norm(self._errors(X))
        return self

    @torch.no_grad()
    def _errors(self, X):
        dev = _device()
        W, idx = self._windows(np.clip(X, 0, 1), 1)
        E = np.zeros((len(X), X.shape[1]))
        for i in range(0, len(W), 4096):
            xb = torch.tensor(W[i:i + 4096], dtype=torch.float32, device=dev)
            w1 = self.D1(self.E(xb))
            w3 = self.D2(self.E(w1))
            err = self.alpha * (xb - w1) ** 2 + self.beta * (xb - w3) ** 2
            E[idx[i:i + 4096] + self.w - 1] = err.view(len(xb), self.w, self.d).mean(1).cpu().numpy()
        E[: self.w - 1] = E[self.w - 1]
        return E

    def score(self, X):
        return self._aggregate(self._errors(X))


DETECTORS = ["pca", "iforest", "ocsvm", "hbos", "knn", "ae", "lstm_ae"]
EXTRA_DETECTORS = ["lstm_fc", "usad"]  # added in the revision; not in the default grids


def make(name: str, seed: int = 0, trim: float = 0.0, fast: bool = False):
    if name == "pca":
        return PCAResidual()
    if name in ("iforest", "ocsvm", "hbos", "knn"):
        return PyODDetector(name, seed=seed)
    if name == "ae":
        return DenseAE(seed=seed, trim=trim, epochs=10 if fast else 30)
    if name == "lstm_ae":
        return LSTMAE(seed=seed, trim=trim, epochs=5 if fast else 15)
    if name == "lstm_fc":
        return LSTMForecaster(seed=seed, trim=trim, epochs=5 if fast else 15)
    if name == "usad":
        return USAD(seed=seed, trim=trim, epochs=10 if fast else 30)
    raise ValueError(f"unknown detector {name}; choose from {DETECTORS + EXTRA_DETECTORS}")
