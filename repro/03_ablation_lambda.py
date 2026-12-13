"""Lambda ablation only - fast."""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

torch.manual_seed(0); np.random.seed(0)
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# Constants
Q=1.602176634e-19; K_B=1.380649e-23; NS=60; N_DIODE=1.30
RS=0.221; RP=415.0; T_REF=298.15; G_REF=1000.0; ALPHA_I=0.0005; EG=1.121
ISC_REF=8.40; I0_REF=9.8e-10

df = pd.read_csv(ROOT/"data"/"pv_sdm.csv")
FEAT = ["V","I","G","T_mod","T_amb","t_sin","t_cos"]
X = df[FEAT].values.astype(np.float32); y = df["label"].values.astype(np.int8)
ft = df["fault_type"].values.astype(np.int8)
N = len(df)
idx_tr,idx_te = train_test_split(np.arange(N), test_size=0.30, random_state=0, stratify=ft)
idx_val,idx_te = train_test_split(idx_te, test_size=0.50, random_state=0, stratify=ft[idx_te])
y_tr_all = y[idx_tr]; y_val = y[idx_val]; y_te = y[idx_te]
X_tr_ae = X[idx_tr][y_tr_all==0]
xmin = X_tr_ae.min(0); xmax = X_tr_ae.max(0)
denom = np.where((xmax-xmin)>1e-6, xmax-xmin, 1.0)
Xn_tr_ae = ((X_tr_ae-xmin)/denom).astype(np.float32)
Xn_val = ((X[idx_val]-xmin)/denom).astype(np.float32)
Xn_te = ((X[idx_te]-xmin)/denom).astype(np.float32)

def phys_residual_torch(x_un):
    V=x_un[:,0]; I=x_un[:,1]; G=x_un[:,2]; Tm=x_un[:,3]+273.15
    Vt=N_DIODE*NS*K_B*Tm/Q
    Iph=(torch.clamp(G,1e-3,None)/G_REF)*(ISC_REF+ALPHA_I*(Tm-T_REF))
    I0=I0_REF*(Tm/T_REF)**3*torch.exp(EG*Q/(N_DIODE*K_B)*(1.0/T_REF-1.0/Tm))
    expo=torch.clamp((V+I*RS)/Vt,-50.0,50.0)
    res=Iph-I0*(torch.exp(expo)-1.0)-(V+I*RS)/RP-I
    mask=(G>20.0).float()
    return (res**2*mask).mean()

def phys_residual_np(x_un):
    V=x_un[:,0]; I=x_un[:,1]; G=x_un[:,2]; Tm=x_un[:,3]+273.15
    Vt=N_DIODE*NS*K_B*Tm/Q
    Iph=(np.clip(G,1e-3,None)/G_REF)*(ISC_REF+ALPHA_I*(Tm-T_REF))
    I0=I0_REF*(Tm/T_REF)**3*np.exp(EG*Q/(N_DIODE*K_B)*(1.0/T_REF-1.0/Tm))
    expo=np.clip((V+I*RS)/Vt,-50.0,50.0)
    return (Iph-I0*(np.exp(expo)-1.0)-(V+I*RS)/RP-I)**2

class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(7,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,8))
        self.dec=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,32),nn.ReLU(),nn.Linear(32,7))
    def forward(self,x): return self.dec(self.enc(x))

def quantize(m):
    with torch.no_grad():
        for p in m.parameters():
            if p.dim()<2: continue
            amax=p.abs().max().clamp_min(1e-8); sc=amax/127.0
            p.copy_(torch.round(p/sc).clamp(-127,127)*sc)

SCORE_CH=np.array([0,1,2,3,4])

def score(model, X, lam):
    model.eval()
    with torch.no_grad():
        xh = model(torch.from_numpy(X)).numpy()
    err = (xh-X)**2
    s = err[:,SCORE_CH].max(axis=1)
    if lam > 0:
        x_un = X*denom + xmin
        ph = phys_residual_np(x_un)
        night = x_un[:,2]<20.0
        ph = np.where(night,0.0,ph)
        ph_n = ph/(ph[~night].std()+1e-9)*(s.std()+1e-9)
        s = s + 0.5*ph_n
    return s

def tune_tau(sv, yv):
    cand=np.quantile(sv, np.linspace(0.5,0.999,80))
    bt,bf=float(cand[0]),-1
    for c in cand:
        p=(sv>c).astype(np.int8)
        _,_,F,_=precision_recall_fscore_support(yv,p,average="binary",zero_division=0)
        if F>bf: bf,bt=F,float(c)
    return bt

def metrics(s,y,tau):
    p=(s>tau).astype(np.int8)
    P,R,F,_=precision_recall_fscore_support(y,p,average="binary",zero_division=0)
    cm=confusion_matrix(y,p,labels=[0,1])
    tn,fp,fn,tp=cm.ravel()
    return P,R,F,fp/(fp+tn) if (fp+tn)>0 else 0.0

print("Lambda ablation:")
ablation = {}
for lam in [0.0, 0.001, 0.01, 0.1, 0.5, 1.0]:
    torch.manual_seed(0); np.random.seed(0)
    m = AE()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xt = torch.from_numpy(Xn_tr_ae); Xv = torch.from_numpy(Xn_val)
    best,bad = float("inf"),0
    for ep in range(50):
        m.train()
        perm = torch.randperm(len(Xt))
        for i in range(0,len(perm),256):
            b = Xt[perm[i:i+256]]
            xh = m(b)
            loss = ((xh-b)**2).mean()
            if lam > 0:
                xh_un = xh*torch.from_numpy(denom)+torch.from_numpy(xmin)
                loss = loss + lam*phys_residual_torch(xh_un)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = ((m(Xv)-Xv)**2).mean().item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            bs = {k:v.clone() for k,v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 8: break
    m.load_state_dict(bs)
    quantize(m)
    sv = score(m, Xn_val, lam)
    st = score(m, Xn_te, lam)
    tau = tune_tau(sv, y_val)
    P,R,F,fpr = metrics(st, y_te, tau)
    ablation[str(lam)] = dict(precision=float(P),recall=float(R),f1=float(F),fpr=float(fpr))
    print(f"  lam={lam:<6}  P={P:.3f} R={R:.3f} F1={F:.3f} FPR={fpr:.4f}")

with open(RES/"ablation_lambda.json","w") as f:
    json.dump(ablation, f, indent=2)
print("Saved.")
