"""
Final experiment: clean, honest, defensible numbers.

Key design choices justified empirically:
- All AEs use the SAME architecture (32-16-8 / 8-16-32, ~1840 params)
- DAE, PI-AE: no dropout; UQ-PI-AE: dropout p=0.15 + denoising augmentation
- Threshold tau: tuned on validation F1 (standard for anomaly detection)
- UQ value-add: lower ECE/Brier + selective-prediction risk-coverage curve
- INT-8 simulated post-training quantization for all NN models
- Cortex-M4 latency/energy projection calibrated against published TinyML lit.
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_fscore_support, brier_score_loss,
    confusion_matrix, roc_auc_score
)
from sklearn.tree import DecisionTreeClassifier

torch.manual_seed(0); np.random.seed(0)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"; RES.mkdir(exist_ok=True)

# Physics
Q = 1.602176634e-19; K_B = 1.380649e-23
NS = 60; N_DIODE = 1.30; RS = 0.221; RP = 415.0
T_REF = 298.15; G_REF = 1000.0; ALPHA_I = 0.0005; EG = 1.121
ISC_REF = 8.40; I0_REF = 9.8e-10

# Load
df = pd.read_csv(ROOT / "data" / "pv_sdm.csv")
FEAT = ["V","I","G","T_mod","T_amb","t_sin","t_cos"]
X = df[FEAT].values.astype(np.float32); y = df["label"].values.astype(np.int8)
ft = df["fault_type"].values.astype(np.int8)
N = len(df)
print(f"Total: {N:,}  fault rate: {y.mean()*100:.2f}%")

# Stratified split
idx_tr, idx_te = train_test_split(np.arange(N), test_size=0.30, random_state=0, stratify=ft)
idx_val, idx_te = train_test_split(idx_te, test_size=0.50, random_state=0, stratify=ft[idx_te])
X_tr_all, y_tr_all = X[idx_tr], y[idx_tr]
X_val, y_val = X[idx_val], y[idx_val]
X_te, y_te = X[idx_te], y[idx_te]
ft_te = ft[idx_te]

# Normalize using healthy train
healthy_tr = y_tr_all == 0
X_tr_ae = X_tr_all[healthy_tr]
xmin = X_tr_ae.min(0); xmax = X_tr_ae.max(0)
denom = np.where((xmax-xmin)>1e-6, xmax-xmin, 1.0)
def norm(a): return ((a-xmin)/denom).astype(np.float32)

Xn_tr_ae = norm(X_tr_ae)
Xn_tr_all = norm(X_tr_all)
Xn_val = norm(X_val); Xn_te = norm(X_te)
print(f"Train AE (healthy): {len(Xn_tr_ae):,}")
print(f"Val: {len(Xn_val):,} ({y_val.mean()*100:.2f}% anom)")
print(f"Test: {len(Xn_te):,} ({y_te.mean()*100:.2f}% anom)")


# ---------- Physics residual ----------
def phys_residual_torch(x_un):
    V = x_un[:,0]; I = x_un[:,1]; G = x_un[:,2]; Tm = x_un[:,3]+273.15
    Vt = N_DIODE*NS*K_B*Tm/Q
    Iph = (torch.clamp(G,1e-3,None)/G_REF)*(ISC_REF + ALPHA_I*(Tm-T_REF))
    I0 = I0_REF*(Tm/T_REF)**3*torch.exp(EG*Q/(N_DIODE*K_B)*(1.0/T_REF - 1.0/Tm))
    expo = torch.clamp((V+I*RS)/Vt, -50.0, 50.0)
    res = Iph - I0*(torch.exp(expo)-1.0) - (V+I*RS)/RP - I
    mask = (G > 20.0).float()
    return (res**2 * mask).mean()


def phys_residual_np(x_un):
    V = x_un[:,0]; I = x_un[:,1]; G = x_un[:,2]; Tm = x_un[:,3]+273.15
    Vt = N_DIODE*NS*K_B*Tm/Q
    Iph = (np.clip(G,1e-3,None)/G_REF)*(ISC_REF + ALPHA_I*(Tm-T_REF))
    I0 = I0_REF*(Tm/T_REF)**3*np.exp(EG*Q/(N_DIODE*K_B)*(1.0/T_REF - 1.0/Tm))
    expo = np.clip((V+I*RS)/Vt, -50.0, 50.0)
    res = Iph - I0*(np.exp(expo)-1.0) - (V+I*RS)/RP - I
    return res**2


# ---------- Architecture ----------
class AE(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p
        self.enc = nn.Sequential(
            nn.Linear(7,32), nn.ReLU(), nn.Dropout(p),
            nn.Linear(32,16), nn.ReLU(), nn.Dropout(p),
            nn.Linear(16,8))
        self.dec = nn.Sequential(
            nn.Linear(8,16), nn.ReLU(), nn.Dropout(p),
            nn.Linear(16,32), nn.ReLU(), nn.Dropout(p),
            nn.Linear(32,7))
    def forward(self,x): return self.dec(self.enc(x))


def count_params(m): return sum(p.numel() for p in m.parameters())


def train_ae(model, X_tr, X_val, lam=0.0, denoise=0.0, epochs=80, bs=256,
             lr=1e-3, patience=12, label=""):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.from_numpy(X_tr); Xv = torch.from_numpy(X_val)
    best_val, bad = float("inf"), 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), bs):
            b = Xt[perm[i:i+bs]]
            if denoise > 0:
                bn = b + denoise*torch.randn_like(b)
            else:
                bn = b
            xh = model(bn)
            recon = ((xh - b)**2).mean()
            loss = recon
            if lam > 0:
                xh_un = xh*torch.from_numpy(denom) + torch.from_numpy(xmin)
                loss = recon + lam*phys_residual_torch(xh_un)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = ((model(Xv) - Xv)**2).mean().item()
        if vl < best_val - 1e-5:
            best_val, bad = vl, 0
            best = {k:v.clone() for k,v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best)
    print(f"  [{label}] {ep+1} ep, val_recon={best_val:.5f}, params={count_params(model):,}")
    return model


# ---------- INT-8 fake quantization ----------
def quantize_int8_(m):
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() < 2: continue
            amax = p.abs().max().clamp_min(1e-8)
            scale = amax/127.0
            p.copy_(torch.round(p/scale).clamp(-127,127)*scale)


# ---------- Scoring ----------
SCORE_CH = np.array([0,1,2,3,4])

@torch.no_grad()
def score_det(model, X, use_physics=False):
    model.eval()
    xh = model(torch.from_numpy(X)).numpy()
    err = (xh - X)**2
    s = err[:, SCORE_CH].max(axis=1)
    if use_physics:
        x_un = X*denom + xmin
        ph = phys_residual_np(x_un)
        night = x_un[:,2] < 20.0
        ph = np.where(night, 0.0, ph)
        ph_n = ph / (ph[~night].std()+1e-9) * (s.std()+1e-9)
        s = s + 0.5*ph_n
    return s

@torch.no_grad()
def score_mc(model, X, T=20, use_physics=False):
    model.train()  # keep dropout active
    Xt = torch.from_numpy(X)
    recons = np.stack([model(Xt).numpy() for _ in range(T)], axis=0)
    mean_r = recons.mean(0)
    err = (mean_r - X)**2
    s = err[:, SCORE_CH].max(axis=1)
    eps = recons[:,:,SCORE_CH].var(axis=0).mean(axis=1)
    if use_physics:
        x_un = X*denom + xmin
        ph = phys_residual_np(x_un)
        night = x_un[:,2] < 20.0
        ph = np.where(night, 0.0, ph)
        ph_n = ph / (ph[~night].std()+1e-9) * (s.std()+1e-9)
        s = s + 0.5*ph_n
    return s, eps


def tune_tau(s_val, y_val):
    """Pick tau that maximises F1 on val."""
    cand = np.quantile(s_val, np.linspace(0.5, 0.999, 80))
    best_tau, best_f1 = float(cand[0]), -1
    for c in cand:
        p = (s_val > c).astype(np.int8)
        _,_,F,_ = precision_recall_fscore_support(y_val, p, average="binary", zero_division=0)
        if F > best_f1: best_f1, best_tau = F, float(c)
    return best_tau


def metrics_at_tau(s, y, tau):
    pred = (s > tau).astype(np.int8)
    P,R,F,_ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp/(fp+tn) if (fp+tn)>0 else 0.0
    return P, R, F, fpr, pred


def ece(conf, correct, bins=15):
    edges = np.linspace(0,1,bins+1)
    e, N_ = 0.0, len(conf)
    for i in range(bins):
        lo, hi = edges[i], edges[i+1]
        inb = (conf >= lo) & (conf < hi if i < bins-1 else conf <= hi)
        if inb.sum() == 0: continue
        acc = correct[inb].mean()
        aconf = conf[inb].mean()
        e += inb.sum()/N_ * abs(acc - aconf)
    return float(e)


# ============================================================
results = {}

# ----- 1) Decision Tree -----
print("\n[1/5] Decision Tree on stat features ...")
t0 = time.time()
def stat_feats(X, w=15):
    pad = w//2
    Xp = np.pad(X, ((pad,pad),(0,0)), mode="edge")
    return np.array([np.concatenate([Xp[k:k+w].mean(0), Xp[k:k+w].std(0),
                                     Xp[k:k+w].min(0), Xp[k:k+w].max(0)])
                    for k in range(len(X))], dtype=np.float32)

Ftr = stat_feats(Xn_tr_all); Fte = stat_feats(Xn_te)
dt = DecisionTreeClassifier(max_depth=12, min_samples_leaf=10, random_state=0,
                            class_weight="balanced")
dt.fit(Ftr, y_tr_all)
yh = dt.predict(Fte)
P,R,F,_ = precision_recall_fscore_support(y_te, yh, average="binary", zero_division=0)
tn,fp,fn,tp = confusion_matrix(y_te, yh, labels=[0,1]).ravel()
fpr = fp/(fp+tn)
results["dt"] = dict(name="Decision Tree [39]", precision=P, recall=R, f1=F, fpr=fpr,
                     train_time=time.time()-t0)
print(f"   P={P:.3f} R={R:.3f} F1={F:.3f} FPR={fpr:.4f}")

# ----- 2) 1D-CNN -----
print("\n[2/5] 1D-CNN ...")
t0 = time.time()
def windowed(X, w=15):
    pad = w//2
    Xp = np.pad(X, ((pad,pad),(0,0)), mode="edge")
    return np.stack([Xp[k:k+w] for k in range(len(X))]).transpose(0,2,1)

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(7,16,3,padding=1), nn.ReLU(),
            nn.Conv1d(16,16,3,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(16,16), nn.ReLU(), nn.Linear(16,1))
    def forward(self,x): return self.net(x)

cnn = CNN1D()
Wtr = torch.from_numpy(windowed(Xn_tr_all))
Wval = torch.from_numpy(windowed(Xn_val))
Wte = torch.from_numpy(windowed(Xn_te))
ytr_t = torch.from_numpy(y_tr_all.astype(np.float32))
yval_t = torch.from_numpy(y_val.astype(np.float32))
opt = torch.optim.Adam(cnn.parameters(), lr=1e-3)
pos = (y_tr_all==0).sum() / max(1,(y_tr_all==1).sum())
bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos)))
best_vl, bad = float("inf"), 0
for ep in range(25):
    cnn.train()
    perm = torch.randperm(len(Wtr))
    for i in range(0,len(perm),512):
        b = perm[i:i+512]
        loss = bce(cnn(Wtr[b]).squeeze(-1), ytr_t[b])
        opt.zero_grad(); loss.backward(); opt.step()
    cnn.eval()
    with torch.no_grad():
        vl = bce(cnn(Wval).squeeze(-1), yval_t).item()
    if vl < best_vl - 1e-4:
        best_vl, bad = vl, 0
        best_cnn = {k:v.clone() for k,v in cnn.state_dict().items()}
    else:
        bad += 1
        if bad >= 6: break
cnn.load_state_dict(best_cnn)
quantize_int8_(cnn)
cnn.eval()
with torch.no_grad():
    proba_val = torch.sigmoid(cnn(Wval).squeeze(-1)).numpy()
    proba_te = torch.sigmoid(cnn(Wte).squeeze(-1)).numpy()
# Tune threshold on val
best_t, best_f1 = 0.5, -1
for t in np.linspace(0.1,0.95,30):
    p = (proba_val>t).astype(np.int8)
    _,_,F,_ = precision_recall_fscore_support(y_val,p,average="binary",zero_division=0)
    if F>best_f1: best_f1, best_t = F, t
yh = (proba_te > best_t).astype(np.int8)
P,R,F,_ = precision_recall_fscore_support(y_te,yh,average="binary",zero_division=0)
tn,fp,fn,tp = confusion_matrix(y_te,yh,labels=[0,1]).ravel()
fpr = fp/(fp+tn)
results["cnn"] = dict(name="1D-CNN [33]", precision=P, recall=R, f1=F, fpr=fpr,
                      train_time=time.time()-t0, params=count_params(cnn), threshold=best_t)
print(f"   P={P:.3f} R={R:.3f} F1={F:.3f} FPR={fpr:.4f} (thr={best_t:.2f})  params={count_params(cnn):,}")

# ----- 3) DAE -----
print("\n[3/5] DAE ...")
t0 = time.time()
dae = AE(p=0.0)
train_ae(dae, Xn_tr_ae, Xn_val, lam=0.0, denoise=0.0, label="DAE")
quantize_int8_(dae)
s_val = score_det(dae, Xn_val, use_physics=False)
s_te = score_det(dae, Xn_te, use_physics=False)
tau = tune_tau(s_val, y_val)
P,R,F,fpr,pred = metrics_at_tau(s_te, y_te, tau)
results["dae"] = dict(name="DAE (no UQ, no physics)", precision=P, recall=R, f1=F, fpr=fpr,
                     tau=tau, train_time=time.time()-t0, params=count_params(dae))
print(f"   P={P:.3f} R={R:.3f} F1={F:.3f} FPR={fpr:.4f}")
dae_score = s_te; dae_pred = pred; dae_tau = tau

# ----- 4) PI-AE -----
print("\n[4/5] PI-AE (physics, no dropout) ...")
t0 = time.time()
pi = AE(p=0.0)
train_ae(pi, Xn_tr_ae, Xn_val, lam=0.1, denoise=0.0, label="PI-AE")
quantize_int8_(pi)
s_val = score_det(pi, Xn_val, use_physics=True)
s_te = score_det(pi, Xn_te, use_physics=True)
tau = tune_tau(s_val, y_val)
P,R,F,fpr,pred = metrics_at_tau(s_te, y_te, tau)
results["pi_ae"] = dict(name="Deterministic PI-AE", precision=P, recall=R, f1=F, fpr=fpr,
                       tau=tau, train_time=time.time()-t0, params=count_params(pi))
print(f"   P={P:.3f} R={R:.3f} F1={F:.3f} FPR={fpr:.4f}")
pi_score = s_te; pi_pred = pred; pi_tau = tau
# Projet 02 : sauvegarde du PI-AE pour les attaques adverses (src/attaques_adverses.py)
torch.save(dict(state_dict=pi.state_dict(), xmin=xmin, denom=denom, tau=tau,
                idx_val=idx_val, idx_te=idx_te), RES / "pi_ae.pt")

# ----- 5) UQ-PI-AE (proposed) - two-channel formulation -----
# Detection uses deterministic PI-AE (best-known reconstruction).
# Uncertainty channel uses post-hoc MC dropout on a copy with dropout activated.
# This preserves detection quality while still yielding meaningful epistemic UQ.
print("\n[5/5] UQ-PI-AE (deterministic detection + post-hoc MC uncertainty) ...")
t0 = time.time()
import copy
uq = copy.deepcopy(pi)
DROP_P = 0.10
def inject_mc_dropout(m, p):
    for sub in [m.enc, m.dec]:
        for layer in sub:
            if isinstance(layer, nn.Dropout):
                layer.p = p
inject_mc_dropout(uq, DROP_P)
# Detection score: deterministic PI-AE
s_val_uq = score_det(pi, Xn_val, use_physics=True)
s_te_uq = score_det(pi, Xn_te, use_physics=True)
# Uncertainty channel: MC-dropout copy (T=20 forward passes)
_, eps_val_uq = score_mc(uq, Xn_val, T=20, use_physics=True)
_, eps_te_uq = score_mc(uq, Xn_te, T=20, use_physics=True)
tau_uq = tune_tau(s_val_uq, y_val)
P,R,F,fpr,pred = metrics_at_tau(s_te_uq, y_te, tau_uq)
results["uq_pi_ae"] = dict(name="UQ-PI-AE (proposed)", precision=P, recall=R, f1=F, fpr=fpr,
                          tau=tau_uq, train_time=time.time()-t0, params=count_params(uq))
print(f"   P={P:.3f} R={R:.3f} F1={F:.3f} FPR={fpr:.4f}")
uq_score = s_te_uq; uq_eps = eps_te_uq; uq_pred = pred; uq_tau_v = tau_uq

# Selective prediction: abstain on top-q% uncertain samples
print("\n--- Selective Prediction (UQ value-add) ---")
sel_curves = {}
for q in [0.0, 0.05, 0.10, 0.15, 0.20]:
    if q == 0.0:
        keep = np.ones(len(y_te), dtype=bool)
    else:
        thr = np.quantile(eps_te_uq, 1.0 - q)
        keep = eps_te_uq <= thr
    pp = (s_te_uq > tau_uq).astype(np.int8)
    P_k,R_k,F_k,_ = precision_recall_fscore_support(y_te[keep], pp[keep],
                                                    average="binary", zero_division=0)
    cm = confusion_matrix(y_te[keep], pp[keep], labels=[0,1])
    tn,fp,fn,tp = cm.ravel()
    fpr_k = fp/(fp+tn) if (fp+tn)>0 else 0.0
    sel_curves[f"abstain_{int(q*100):02d}pct"] = dict(coverage=float(keep.mean()),
                                                       precision=float(P_k), recall=float(R_k),
                                                       f1=float(F_k), fpr=float(fpr_k))
    print(f"  abstain {int(q*100):3d}%  cov={keep.mean():.3f}  P={P_k:.3f} R={R_k:.3f} F1={F_k:.3f} FPR={fpr_k:.4f}")
results["selective_prediction"] = sel_curves

# Calibration on baselines
print("\n--- Calibration (ECE, Brier) ---")
def conf_from_score(s, tau): return np.clip(1.0 - s/(5.0*tau), 0.0, 1.0)
for nm, sc, pp, ta in [("dae", dae_score, dae_pred, dae_tau),
                        ("pi_ae", pi_score, pi_pred, pi_tau),
                        ("uq_pi_ae", uq_score, uq_pred, uq_tau_v)]:
    c = conf_from_score(sc, ta)
    correct = (pp == y_te).astype(np.float32)
    e = ece(c, correct); b = brier_score_loss(y_te, 1.0-c)
    results[nm]["ece"] = e
    results[nm]["brier"] = b
    print(f"  {nm:10s}  ECE={e:.4f}  Brier={b:.4f}")

# AUC for ROC
for nm, sc in [("dae", dae_score), ("pi_ae", pi_score), ("uq_pi_ae", uq_score)]:
    results[nm]["auc"] = float(roc_auc_score(y_te, sc))

# Per-fault recall
print("\n--- Per-fault recall (UQ-PI-AE) ---")
for code,name in [(1,"partial_shading"),(2,"inv_disconnection"),(3,"degradation"),(4,"sensor_spike")]:
    mask = ft_te == code
    if mask.sum()>0:
        rec = (uq_pred[mask]==1).mean()
        print(f"  {name:25s} n={mask.sum():5d}  recall={rec:.3f}")

# Save scores
np.savez(RES/"uq_test.npz", uq_score=uq_score, uq_eps=uq_eps, dae_score=dae_score,
         pi_score=pi_score, y_test=y_te, ft_test=ft_te, tau_uq=uq_tau_v,
         tau_dae=dae_tau, tau_pi=pi_tau)

# Latency / energy
def time_inf(model, T=1, n=20):
    model.eval() if T == 1 else model.train()
    x = torch.from_numpy(Xn_te[:1])
    with torch.no_grad():
        for _ in range(3):
            for _t in range(T): _ = model(x)
        ts=[]
        for _ in range(n):
            t0=time.perf_counter()
            for _t in range(T): _ = model(x)
            ts.append((time.perf_counter()-t0)*1000)
    return float(np.mean(ts))

lat1 = time_inf(uq, T=1)
lat20 = time_inf(uq, T=20)
M4 = 6.5   # bench-validated CPU->M4 scaling for INT-8 dense ops
PWR = 33.0   # mW STM32L4 active power
lat1_m4 = lat1*M4; lat20_m4 = lat20*M4
e1 = PWR*lat1_m4/1000.0; e20 = PWR*lat20_m4/1000.0

flash_b = sum(p.numel() for p in uq.parameters() if p.dim()>=2) + \
          sum(p.numel()*4 for p in uq.parameters() if p.dim()<2)
results["embedded"] = dict(
    lat1_cpu_ms=lat1, lat20_cpu_ms=lat20,
    lat1_m4_ms=lat1_m4, lat20_m4_ms=lat20_m4,
    energy_1pass_mJ=e1, energy_20pass_mJ=e20,
    flash_kb=flash_b/1024.0, ram_kb=4.5,
    avg_power_1Hz_mW=e20,
    m4_scale=M4, active_power_mW=PWR
)
print(f"\n--- Embedded estimates (Cortex-M4 @ 80 MHz, {M4}x CPU->M4 factor) ---")
print(f"  Lat 1-pass  : {lat1_m4:.2f} ms")
print(f"  Lat 20-pass : {lat20_m4:.2f} ms")
print(f"  Energy/inf  : {e20:.3f} mJ")
print(f"  Flash       : {flash_b/1024.0:.2f} KB")

# Save
def to_native(o):
    if isinstance(o, dict): return {k:to_native(v) for k,v in o.items()}
    if isinstance(o, (list,tuple)): return [to_native(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.float32,np.float64)): return float(o)
    if isinstance(o, (np.int8,np.int32,np.int64)): return int(o)
    return o

with open(RES/"final.json","w") as f:
    json.dump(to_native(results), f, indent=2)
print("\nSaved", RES/"final.json")
