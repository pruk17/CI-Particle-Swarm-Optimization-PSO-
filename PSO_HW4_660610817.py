# PSO_HW4_660610817.py
# ------------------------------------------------------------
# Train a custom Multilayer Perceptron (MLP) with Particle Swarm
# Optimization (PSO) to predict Benzene concentration (attribute #5)
# using attributes #3,6,8,10,11,12,13,14 as inputs.
#
# Two forecasting horizons are evaluated:
#   - 5 days ahead  = 120 hours
#   - 10 days ahead = 240 hours
#
# A time-ordered 90%/10% split is used (last 10% as test) to mimic
# "10% cross validation" for validity checking without leakage.
# We try multiple hidden-layer configurations and report MAE.
#
# Notes:
# - AirQualityUCI.csv must be placed in the same folder as this file.
# - Missing values in this dataset are often encoded as -200; those
#   rows are removed for selected features and the target.
# - Code is self-contained; only uses numpy/pandas.
#
# Author: 660610817
# ------------------------------------------------------------

import math
import time
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd


# ============ Utility: Reproducibility ============
RNG = np.random.default_rng(42)


# ============ Data Loading & Preparation ============
def load_airqualityuci(csv_path: str):
    import pandas as pd

    # Try common separators; choose decimal consistent with each separator
    tried = []
    for sep, dec in [(';', ','), (',', '.'), ('\t', '.'), (None, ',')]:
        try:
            df = pd.read_csv(csv_path, sep=sep, decimal=dec, engine='python')
            df = df.dropna(axis=1, how='all')
            if df.shape[1] >= 15:
                cols15 = [
                    "Date","Time","CO(GT)","PT08.S1(CO)","NMHC(GT)","C6H6(GT)",
                    "PT08.S2(NMHC)","NOx(GT)","PT08.S3(NOx)","NO2(GT)",
                    "PT08.S4(NO2)","PT08.S5(O3)","T","RH","AH"
                ]
                df.columns = cols15 + list(df.columns[15:])

                # Build datetime from Date + Time (Time may be HH.MM.SS)
                dt_str = df["Date"].astype(str) + " " + df["Time"].astype(str).str.replace('.', ':', regex=False)
                df["_datetime"] = pd.to_datetime(dt_str, format='%d/%m/%Y %H:%M:%S', errors='coerce')
                df = df.dropna(subset=["_datetime"]).sort_values("_datetime").reset_index(drop=True)

                name_map = {i: cols15[i] for i in range(15)}
                return df, name_map
            tried.append((sep, dec, df.shape))
        except Exception as e:
            tried.append((sep, dec, str(e)))

    raise ValueError(f"Failed to parse CSV with common separators. Tried: {tried}")




def build_supervised_matrix(df: pd.DataFrame,
                            name_map: Dict[int, str],
                            horizon_hours: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create X, y for a given forecast horizon (in hours).
    X uses attributes [3,6,8,10,11,12,13,14]; y uses attribute [5].
    We align y_t = benzene_{t + horizon}.
    Rows with -200 in any selected input or target are removed.

    Returns: X, y as numpy arrays (float32).
    """
    in_cols = [name_map[i] for i in [3, 6, 8, 10, 11, 12, 13, 14]]
    y_col = name_map[5]

    # Shift target by +horizon (future)
    y = df[y_col].shift(-horizon_hours)

    # Filter invalid (-200 often denotes missing)
    data = df[in_cols].copy()
    data['target'] = y

    # Remove rows with any -200 in inputs or target, and any NaNs from shifting
    mask_valid = (~data[in_cols + ['target']].isna().any(axis=1))
    for c in in_cols + ['target']:
        mask_valid &= (data[c] != -200)

    data = data[mask_valid].reset_index(drop=True)

    X = data[in_cols].to_numpy(dtype=np.float32)
    y = data['target'].to_numpy(dtype=np.float32).reshape(-1, 1)
    return X, y


def time_split_train_test(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.1):
    """
    Time-ordered split: last test_ratio portion is held out as test set.
    """
    n = len(X)
    n_test = int(math.ceil(n * test_ratio))
    n_train = n - n_test
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_te, y_te = X[n_train:], y[n_train:]
    return X_tr, y_tr, X_te, y_te


# ============ Simple Scaler (for X only) ============
class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0, keepdims=True)
        self.std_ = X.std(axis=0, keepdims=True)
        self.std_[self.std_ == 0.0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, Xs):
        return Xs * self.std_ + self.mean_


# ============ MLP (forward only; PSO optimizes weights) ============
@dataclass
class MLPShape:
    input_dim: int
    hidden_layers: List[int]  # e.g., [32] or [64, 32]
    output_dim: int = 1       # one-step regression output (Benzene)

def mlp_param_shapes(shape: MLPShape) -> List[Tuple[int, int]]:
    """
    Return a list of (rows, cols) for each weight matrix and bias vector
    in the order: W1,b1, W2,b2, ..., W_out,b_out.
    """
    sizes = [shape.input_dim] + list(shape.hidden_layers) + [shape.output_dim]
    shapes = []
    for i in range(len(sizes) - 1):
        W_rc = (sizes[i], sizes[i + 1])
        b_rc = (1, sizes[i + 1])
        shapes.append(W_rc)
        shapes.append(b_rc)
    return shapes

def mlp_num_params(shape: MLPShape) -> int:
    return sum(r * c for (r, c) in mlp_param_shapes(shape))

def unflatten_params(vec: np.ndarray, shape: MLPShape) -> List[np.ndarray]:
    """
    Convert a flat parameter vector to a list [W1,b1, W2,b2, ..., W_out,b_out].
    """
    shapes = mlp_param_shapes(shape)
    params = []
    idx = 0
    for (r, c) in shapes:
        n = r * c
        block = vec[idx:idx + n].reshape(r, c)
        params.append(block.copy())
        idx += n
    return params

def mlp_forward(X: np.ndarray, params: List[np.ndarray], act: str = 'tanh') -> np.ndarray:
    """
    Forward pass with tanh or relu activation for hidden layers and linear output.
    params: [W1, b1, W2, b2, ..., Wout, bout]
    """
    H = X
    L = (len(params) // 2) - 1  # number of hidden layers
    for i in range(L):
        W = params[2 * i]
        b = params[2 * i + 1]
        H = H @ W + b
        if act == 'tanh':
            H = np.tanh(H)
        elif act == 'relu':
            H = np.maximum(0, H)
        else:
            raise ValueError("Unsupported activation")
    # Output layer (linear)
    W = params[-2]
    b = params[-1]
    Y = H @ W + b
    return Y

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


# ============ Particle Swarm Optimization ============
@dataclass
class PSOConfig:
    swarm_size: int = 30
    iters: int = 150
    w: float = 0.7          # inertia
    c1: float = 1.5         # cognitive
    c2: float = 1.5         # social
    v_clamp: float = 0.2    # max velocity magnitude (relative to param range)
    param_scale: float = 0.5  # initial param range ~ [-scale, +scale]
    seed: int = 42

class PSO:
    """
    Basic global-best PSO minimizing a given objective f(theta).
    """
    def __init__(self, dim: int, fobj, cfg: PSOConfig):
        self.dim = dim
        self.fobj = fobj
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        scale = cfg.param_scale
        self.X = self.rng.uniform(-scale, scale, size=(cfg.swarm_size, dim))
        self.V = self.rng.uniform(-scale, scale, size=(cfg.swarm_size, dim)) * 0.1

        self.P = self.X.copy()
        self.P_val = np.array([np.inf] * cfg.swarm_size, dtype=float)

        self.G = None
        self.G_val = np.inf

    def step(self):
        w, c1, c2 = self.cfg.w, self.cfg.c1, self.cfg.c2
        for i in range(self.cfg.swarm_size):
            # Evaluate
            val = self.fobj(self.X[i])
            if val < self.P_val[i]:
                self.P_val[i] = val
                self.P[i] = self.X[i].copy()
            if val < self.G_val:
                self.G_val = val
                self.G = self.X[i].copy()

        # Update velocities and positions
        r1 = self.rng.random((self.cfg.swarm_size, self.dim))
        r2 = self.rng.random((self.cfg.swarm_size, self.dim))
        cognitive = c1 * r1 * (self.P - self.X)
        social = c2 * r2 * (self.G - self.X)
        self.V = w * self.V + cognitive + social

        # Velocity clamp
        vmax = self.cfg.v_clamp
        self.V = np.clip(self.V, -vmax, vmax)

        # Position update
        self.X = self.X + self.V

    def run(self, verbose: bool = True) -> Tuple[np.ndarray, float]:
        start = time.time()
        for t in range(self.cfg.iters):
            self.step()
            if verbose and (t % 10 == 0 or t == self.cfg.iters - 1):
                print(f"[PSO] iter={t+1:03d}/{self.cfg.iters}, best_mae={self.G_val:.4f}")
        if verbose:
            print(f"[PSO] Done in {time.time()-start:.2f}s, best_mae={self.G_val:.4f}")
        return self.G, self.G_val


# ============ Training Wrapper ============
def fit_mlp_with_pso(X_tr: np.ndarray,
                     y_tr: np.ndarray,
                     X_te: np.ndarray,
                     y_te: np.ndarray,
                     hidden_layers: List[int],
                     act: str = 'tanh',
                     pso_cfg: PSOConfig = PSOConfig()) -> Dict:
    """
    Train an MLP (forward only) by minimizing MAE on the training set using PSO.
    Report MAE on train and test with the best-found weights.
    """
    shape = MLPShape(input_dim=X_tr.shape[1], hidden_layers=hidden_layers, output_dim=1)
    dim = mlp_num_params(shape)

    # Objective: MAE on training set (original target scale)
    def fobj(theta_flat: np.ndarray) -> float:
        params = unflatten_params(theta_flat, shape)
        y_hat = mlp_forward(X_tr, params, act=act)
        return mae(y_tr, y_hat)

    pso = PSO(dim=dim, fobj=fobj, cfg=pso_cfg)
    best_theta, best_mae_tr = pso.run(verbose=False)

    # Evaluate on train and test
    best_params = unflatten_params(best_theta, shape)
    y_tr_hat = mlp_forward(X_tr, best_params, act=act)
    y_te_hat = mlp_forward(X_te, best_params, act=act)

    res = {
        'hidden_layers': tuple(hidden_layers),
        'activation': act,
        'train_MAE': mae(y_tr, y_tr_hat),
        'test_MAE': mae(y_te, y_te_hat),
        'best_theta': best_theta,  # can be large; keep if you want reuse
        'params_count': dim
    }
    return res


def run_experiments(csv_path: str = 'AirQualityUCI.csv'):
    # 1) Load and prepare
    df, name_map = load_airqualityuci(csv_path)

    # 2) Build supervised sets for the two horizons
    horizons = {
        'H+5days_120h': 120,
        'H+10days_240h': 240,
    }

    # Input scaler for each horizon will be fit on the training split only (to avoid leakage)
    hidden_grids = [
        [16],
        [32],
        [32, 16],
        [64, 32]
    ]
    activation = 'tanh'  # You can also try 'relu'

    # PSO settings (tune as needed; PSO is compute-heavy)
    pso_cfg = PSOConfig(
        swarm_size=30,
        iters=120,       # increase for potentially better results
        w=0.72,
        c1=1.6,
        c2=1.6,
        v_clamp=0.2,
        param_scale=0.3,
        seed=123
    )

    all_results = []
    for tag, H in horizons.items():
        print(f"\n=== Horizon: {tag} ({H} hours ahead) ===")
        X, y = build_supervised_matrix(df, name_map, horizon_hours=H)

        # Train/test split (time-ordered)
        X_tr, y_tr, X_te, y_te = time_split_train_test(X, y, test_ratio=0.1)

        # Standardize inputs (fit on train only)
        xsc = StandardScaler().fit(X_tr)
        X_tr_s = xsc.transform(X_tr)
        X_te_s = xsc.transform(X_te)

        best_for_h = None
        for hl in hidden_grids:
            print(f" -> Training config hidden_layers={hl}, act={activation}")
            res = fit_mlp_with_pso(X_tr_s, y_tr, X_te_s, y_te, hidden_layers=hl, act=activation, pso_cfg=pso_cfg)
            res.update({'horizon_tag': tag, 'n_train': len(X_tr_s), 'n_test': len(X_te_s)})
            print(f"    train_MAE={res['train_MAE']:.4f} | test_MAE={res['test_MAE']:.4f} | params={res['params_count']}")
            all_results.append(res)
            if (best_for_h is None) or (res['test_MAE'] < best_for_h['test_MAE']):
                best_for_h = res

        print(f"Best for {tag}: hidden_layers={best_for_h['hidden_layers']}, "
              f"act={best_for_h['activation']}, test_MAE={best_for_h['test_MAE']:.4f}")

    # Collect and show summary
    summary = pd.DataFrame([
        {
            'horizon': r['horizon_tag'],
            'hidden_layers': r['hidden_layers'],
            'activation': r['activation'],
            'params_count': r['params_count'],
            'train_MAE': r['train_MAE'],
            'test_MAE': r['test_MAE'],
            'n_train': r['n_train'],
            'n_test': r['n_test'],
        }
        for r in all_results
    ])
    print("\n=== Summary (sorted by test_MAE) ===")
    summary = summary.sort_values(['horizon', 'test_MAE'], ascending=[True, True])
    print(summary.to_string(index=False))

    # Optional: save summary to CSV
    try:
        summary.to_csv('PSO_MLP_results_summary.csv', index=False)
        print("\nSaved: PSO_MLP_results_summary.csv")
    except Exception as e:
        print(f"Could not save summary CSV: {e}")


if __name__ == '__main__':
    run_experiments('AirQualityUCI.csv')
