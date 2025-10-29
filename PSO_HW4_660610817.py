# PSO_HW4_660610817.py
# MLP + PSO for Benzene forecasting (H+120h, H+240h) with MAE; print to terminal 

import math, time
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd

# ---------- Data ----------
def load_airqualityuci(csv_path: str):
    for sep, dec in [(';', ','), (',', '.'), ('\t', '.'), (None, ',')]:
        try:
            df = pd.read_csv(csv_path, sep=sep, decimal=dec, engine='python').dropna(axis=1, how='all')
            if df.shape[1] >= 15:
                cols15 = ["Date","Time","CO(GT)","PT08.S1(CO)","NMHC(GT)","C6H6(GT)",
                          "PT08.S2(NMHC)","NOx(GT)","PT08.S3(NOx)","NO2(GT)",
                          "PT08.S4(NO2)","PT08.S5(O3)","T","RH","AH"]
                df.columns = cols15 + list(df.columns[15:])
                dt = df["Date"].astype(str) + " " + df["Time"].astype(str).str.replace('.', ':', regex=False)
                df["_datetime"] = pd.to_datetime(dt, format="%d/%m/%Y %H:%M:%S", errors="coerce")
                df = df.dropna(subset=["_datetime"]).sort_values("_datetime").reset_index(drop=True)
                return df, {i: c for i, c in enumerate(cols15)}
        except Exception:
            pass
    raise ValueError("Failed to parse CSV. Check separator/decimals.")

def build_supervised_matrix(df: pd.DataFrame, name_map: Dict[int,str], horizon_hours: int) -> Tuple[np.ndarray, np.ndarray]:
    in_cols = [name_map[i] for i in [3,6,8,10,11,12,13,14]]
    y_col = name_map[5]
    y = df[y_col].shift(-horizon_hours)
    data = df[in_cols].copy()
    data["target"] = y
    m = ~data.isna().any(axis=1)
    for c in in_cols + ["target"]:
        m &= (data[c] != -200)
    data = data[m].reset_index(drop=True)
    X = data[in_cols].to_numpy(np.float32)
    y = data["target"].to_numpy(np.float32).reshape(-1,1)
    return X, y

def time_split_train_test(X, y, test_ratio=0.1):
    n_test = int(math.ceil(len(X)*test_ratio))
    n_train = len(X) - n_test
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]

class StandardScaler:
    def fit(self, X):
        self.mean_ = X.mean(0, keepdims=True)
        self.std_  = X.std(0, keepdims=True)
        self.std_[self.std_==0] = 1.0
        return self
    def transform(self, X): return (X - self.mean_) / self.std_
    def fit_transform(self, X): return self.fit(X).transform(X)

# ---------- MLP (forward only) ----------
def _shapes(input_dim:int, hidden:List[int], output_dim:int=1)->List[Tuple[int,int]]:
    sizes = [input_dim] + list(hidden) + [output_dim]
    shp=[]
    for i in range(len(sizes)-1):
        shp.append((sizes[i], sizes[i+1]))  # W
        shp.append((1,        sizes[i+1]))  # b
    return shp

def _num_params(input_dim:int, hidden:List[int], output_dim:int=1)->int:
    return sum(r*c for (r,c) in _shapes(input_dim, hidden, output_dim))

def _unflatten(theta: np.ndarray, input_dim:int, hidden:List[int], output_dim:int=1)->List[np.ndarray]:
    params=[]; idx=0
    for (r,c) in _shapes(input_dim, hidden, output_dim):
        n=r*c; params.append(theta[idx:idx+n].reshape(r,c)); idx+=n
    return params

def mlp_forward(X: np.ndarray, params: List[np.ndarray], act='tanh')->np.ndarray:
    H=X; L=(len(params)//2)-1
    for i in range(L):
        W,b = params[2*i], params[2*i+1]
        H = H@W + b
        H = np.tanh(H) if act=='tanh' else np.maximum(0,H)
    W,b = params[-2], params[-1]
    return H@W + b

def mae(y, yhat): return float(np.mean(np.abs(y - yhat)))

# ---------- PSO ----------
class PSO:
    def __init__(self, dim:int, fobj, swarm=30, iters=120, w=0.72, c1=1.6, c2=1.6, v_clamp=0.2, scale=0.3, seed=123):
        self.dim, self.fobj, self.iters = dim, fobj, iters
        self.w,self.c1,self.c2,self.vc = w,c1,c2,v_clamp
        rng = np.random.default_rng(seed)
        self.X = rng.uniform(-scale, scale, size=(swarm, dim))
        self.V = rng.uniform(-scale, scale, size=(swarm, dim))*0.1
        self.P = self.X.copy(); self.Pv = np.full(swarm, np.inf); self.G = None; self.Gv = np.inf
        self.rng = rng; self.swarm = swarm
    def step(self):
        for i in range(self.swarm):
            v = self.fobj(self.X[i])
            if v < self.Pv[i]: self.Pv[i], self.P[i] = v, self.X[i].copy()
            if v < self.Gv:    self.Gv,    self.G    = v, self.X[i].copy()
        r1 = self.rng.random((self.swarm,self.dim)); r2 = self.rng.random((self.swarm,self.dim))
        self.V = self.w*self.V + self.c1*r1*(self.P-self.X) + self.c2*r2*(self.G-self.X)
        self.V = np.clip(self.V, -self.vc, self.vc); self.X += self.V
    def run(self, verbose=False):
        t0=time.time()
        for t in range(self.iters):
            self.step()
            if verbose and (t%10==0 or t==self.iters-1):
                print(f"[PSO] iter={t+1:03d}/{self.iters}, best_mae={self.Gv:.4f}")
        if verbose: print(f"[PSO] Done in {time.time()-t0:.2f}s, best_mae={self.Gv:.4f}")
        return self.G, self.Gv

# ---------- Train/Eval ----------
def fit_mlp_with_pso(Xtr, ytr, Xte, yte, hidden:List[int], act='tanh'):
    dim = _num_params(Xtr.shape[1], hidden, 1)
    def fobj(theta):
        yhat = mlp_forward(Xtr, _unflatten(theta, Xtr.shape[1], hidden, 1), act)
        return mae(ytr, yhat)
    best_theta, _ = PSO(dim, fobj).run(verbose=False)
    params = _unflatten(best_theta, Xtr.shape[1], hidden, 1)
    return {
        "hidden_layers": tuple(hidden),
        "train_MAE": mae(ytr, mlp_forward(Xtr, params, act)),
        "test_MAE":  mae(yte, mlp_forward(Xte, params, act)),
        "params_count": dim
    }

def run_experiments(csv_path='AirQualityUCI.csv'):
    df, name_map = load_airqualityuci(csv_path)
    horizons = {"H+5days_120h":120, "H+10days_240h":240}
    hidden_grids = [[16],[32],[32,16],[64,32]]
    all_res=[]
    for tag,H in horizons.items():
        print(f"\n=== Horizon: {tag} ({H} hours ahead) ===")
        X,y = build_supervised_matrix(df, name_map, H)
        Xtr,ytr,Xte,yte = time_split_train_test(X,y,0.1)
        sc = StandardScaler().fit(Xtr); Xtr = sc.transform(Xtr); Xte = sc.transform(Xte)
        best=None
        for hl in hidden_grids:
            res = fit_mlp_with_pso(Xtr,ytr,Xte,yte,hl,'tanh')
            res.update({"horizon":tag,"n_train":len(Xtr),"n_test":len(Xte)})
            print(f" -> Training config hidden_layers={hl}, act=tanh")
            print(f"    train_MAE={res['train_MAE']:.4f} | test_MAE={res['test_MAE']:.4f} | params={res['params_count']}")
            all_res.append(res)
            if best is None or res["test_MAE"] < best["test_MAE"]: best=res
        print(f"Best for {tag}: hidden_layers={best['hidden_layers']}, act=tanh, test_MAE={best['test_MAE']:.4f}")

    summary = pd.DataFrame(all_res).sort_values(['horizon','test_MAE'])
    print("\n=== Summary (sorted by test_MAE) ===")
    print(summary[['horizon','hidden_layers','params_count','train_MAE','test_MAE','n_train','n_test']].to_string(index=False))

if __name__ == "__main__":
    run_experiments('AirQualityUCI.csv')
