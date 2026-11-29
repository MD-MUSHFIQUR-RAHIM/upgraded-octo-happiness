#@title 🧠 SCIN stability-rule transfer check (Causal Chambers, GPU) {display-mode:"form"}
# Paste this single cell into Colab (GPU runtime). No pip installs needed.
# Full run ≈ 15-25 min (fp64 is REQUIRED — do NOT switch to fp32/TF32).
# Question: does the label-free selection-stability rule (validated on Sachs,
# Exp I) also place the invariance gate correctly on the chambers — i.e. does
# n_sel(vt)==n_sel(2vt) land on the working window without ground truth?
# Output: prints one JSON at the end — paste it back to chat.

SMOKE = False   # ← False = full (delivered state). Set True for a ~3-min test.

import io, json, time, zipfile
import numpy as np
import pandas as pd
import requests
import torch

torch.set_default_dtype(torch.float64)          # fp64 REQUIRED (L-BFGS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64
print("Device:", DEVICE)

# ============================ ground truth (lt/standard) =====================
GT_EDGES = [
    ("red","current"),("green","current"),("blue","current"),
    ("osr_c","current"),("v_c","current"),
    ("red","ir_1"),("red","vis_1"),("red","ir_2"),("red","vis_2"),
    ("red","ir_3"),("red","vis_3"),
    ("green","ir_1"),("green","vis_1"),("green","ir_2"),("green","vis_2"),
    ("green","ir_3"),("green","vis_3"),
    ("blue","ir_1"),("blue","vis_1"),("blue","ir_2"),("blue","vis_2"),
    ("blue","ir_3"),("blue","vis_3"),
    ("pol_1","angle_1"),("pol_1","ir_3"),("pol_1","vis_3"),
    ("pol_2","angle_2"),("pol_2","ir_3"),("pol_2","vis_3"),
    ("osr_angle_1","angle_1"),("osr_angle_2","angle_2"),
    ("v_angle_1","angle_1"),("v_angle_2","angle_2"),
    ("l_11","ir_1"),("l_11","vis_1"),("l_12","ir_1"),("l_12","vis_1"),
    ("l_21","ir_2"),("l_21","vis_2"),("l_22","ir_2"),("l_22","vis_2"),
    ("l_31","ir_3"),("l_31","vis_3"),("l_32","ir_3"),("l_32","vis_3"),
    ("diode_ir_1","ir_1"),("diode_vis_1","vis_1"),
    ("diode_ir_2","ir_2"),("diode_vis_2","vis_2"),
    ("diode_ir_3","ir_3"),("diode_vis_3","vis_3"),
    ("t_ir_1","ir_1"),("t_vis_1","vis_1"),
    ("t_ir_2","ir_2"),("t_vis_2","vis_2"),
    ("t_ir_3","ir_3"),("t_vis_3","vis_3"),
]

# ============================ metrics ========================================
def prf_(Wt, We):
    t, e = Wt.astype(bool), We.astype(bool)
    tp = int(np.sum(t & e)); fp = int(np.sum(~t & e)); fn = int(np.sum(t & ~e))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f

def shd_(Wt, We):
    T, E = Wt.astype(bool), We.astype(bool)
    extra = int(np.sum(E & ~T)); miss = 0; rev = 0
    cnt = np.zeros_like(T)
    d = T.shape[0]
    for i in range(d):
        for j in range(d):
            if T[i, j] and not E[i, j]:
                if E[j, i] and not cnt[j, i]:
                    rev += 1; cnt[j, i] = True
                else:
                    miss += 1
    return int(extra + miss + rev)

def skeleton_(B):
    S = (np.abs(B) > 0).astype(float)
    return ((S + S.T) > 0).astype(float)

# ============================ selection statistics ===========================
def select_unmasked_(st_, tau_, var_tol_):
    var_ = st_.var(axis=0)
    mag_ = np.abs(st_).mean(axis=0)
    return ((var_ < var_tol_) & (mag_ > tau_)).astype(float)

def scin_select_masked_(st_, envs_, tau_, var_tol_):
    """Masked invariance selection (per-parent over varying envs)."""
    d_ = st_.shape[1]
    env_sd_ = np.stack([e.std(0) for e in envs_])
    vary_ = env_sd_ > 0.1
    adj_ = np.zeros((d_, d_))
    for i in range(d_):
        viv = vary_[:, i]
        if viv.sum() < 3:
            continue
        vi_ = st_[:, i, :][viv].var(axis=0)
        mi_ = np.abs(st_[:, i, :])[viv].mean(axis=0)
        adj_[i, :] = ((vi_ < var_tol_) & (mi_ > tau_)).astype(float)
    return adj_

# ============================ fitters (fp64 + L-BFGS REQUIRED) ===============
def h_poly_(Wm):
    d_ = Wm.shape[0]
    M_ = torch.eye(d_, device=Wm.device, dtype=Wm.dtype) + Wm * Wm / d_
    return torch.linalg.matrix_power(M_, d_).diagonal().sum() - d_

def notears_gpu_(X_dev, lambda1=0.1, lambda_ev=1.0, scales_dev=None,
                 h_tol=1e-6, rho_max=1e12, max_iter=200, seed=0):
    torch.manual_seed(seed)
    n_, d_ = X_dev.shape
    mask_ = 1.0 - torch.eye(d_, device=DEVICE, dtype=DTYPE)
    sc2_ = (torch.ones(d_, device=DEVICE, dtype=DTYPE)
            if scales_dev is None else scales_dev ** 2)
    W_ = torch.zeros(d_, d_, device=DEVICE, requires_grad=True)
    rho_, alpha_, h_prev_ = 1.0, 0.0, float("inf")
    for _o_ in range(100):
        opt_ = torch.optim.LBFGS([W_], max_iter=max_iter, tolerance_grad=1e-7,
                                 tolerance_change=1e-11,
                                 line_search_fn="strong_wolfe")
        def closure_():
            opt_.zero_grad()
            Wm_ = W_ * mask_
            loss_ = 0.5 / n_ * torch.sum((X_dev - X_dev @ Wm_) ** 2)
            if lambda_ev != 0.0:
                r_ = X_dev - X_dev @ Wm_
                logv_ = torch.log(r_.var(dim=0, unbiased=False) * sc2_ + 1e-12)
                loss_ = loss_ + lambda_ev * ((logv_ - logv_.mean()) ** 2).sum()
            hg_ = h_poly_(Wm_)
            obj_ = (loss_ + lambda1 * W_.abs().sum()
                    + 0.5 * rho_ * hg_ ** 2 + alpha_ * hg_)
            obj_.backward()
            return obj_
        opt_.step(closure_)
        with torch.no_grad():
            hg_ = float(h_poly_(W_ * mask_))
        if hg_ < h_tol or rho_ >= rho_max:
            break
        if hg_ > 0.25 * h_prev_:
            rho_ *= 10
        else:
            alpha_ += rho_ * hg_
        h_prev_ = hg_
    return (W_ * mask_).detach().cpu().numpy().astype(np.float64)

def scin_gpu_(Xs_dev, lambda1=0.1, lambda3=0.1, lambda_ev=1.0,
              scales_dev=None, h_tol=1e-6, rho_max=1e12, max_iter=200,
              W_init=None, seed=0):
    torch.manual_seed(seed)
    d_ = Xs_dev[0].shape[1]; E_ = len(Xs_dev)
    ns_ = [X.shape[0] for X in Xs_dev]
    mask_ = 1.0 - torch.eye(d_, device=DEVICE, dtype=DTYPE)
    sc2_ = (torch.ones(d_, device=DEVICE, dtype=DTYPE)
            if scales_dev is None else scales_dev ** 2)
    W_ = ((torch.zeros(d_, d_, device=DEVICE, dtype=DTYPE) if W_init is None
           else W_init.clone()).requires_grad_(True))
    Deltas_ = [torch.zeros(d_, d_, device=DEVICE, dtype=DTYPE,
                           requires_grad=True) for _ in range(E_)]
    rho_, alpha_, h_prev_ = 1.0, 0.0, float("inf")
    for _o_ in range(100):
        opt_ = torch.optim.LBFGS([W_] + Deltas_, max_iter=max_iter,
                                 tolerance_grad=1e-7, tolerance_change=1e-11,
                                 line_search_fn="strong_wolfe")
        def closure_():
            opt_.zero_grad()
            Wse_ = [(W_ + D) * mask_ for D in Deltas_]
            recon_ = sum(0.5 / ns_[e] *
                         torch.sum((Xs_dev[e] - Xs_dev[e] @ Wse_[e]) ** 2)
                         for e in range(E_))
            l1_ = W_.abs().sum()
            ridge_ = lambda3 * sum((D ** 2).sum() for D in Deltas_)
            ev_ = torch.zeros((), device=DEVICE, dtype=DTYPE)
            if lambda_ev != 0.0:
                for e in range(E_):
                    r_ = Xs_dev[e] - Xs_dev[e] @ Wse_[e]
                    logv_ = torch.log(r_.var(dim=0, unbiased=False) * sc2_
                                      + 1e-12)
                    ev_ = ev_ + ((logv_ - logv_.mean()) ** 2).sum()
            hs_ = [h_poly_(We) for We in Wse_]
            obj_ = (recon_ + lambda1 * l1_ + ridge_ + lambda_ev * ev_
                    + sum(0.5 * rho_ * he_ ** 2 + alpha_ * he_ for he_ in hs_))
            obj_.backward()
            return obj_
        opt_.step(closure_)
        with torch.no_grad():
            hg_ = float(sum(h_poly_((W_ + D) * mask_) for D in Deltas_))
        if hg_ < h_tol or rho_ >= rho_max:
            break
        if hg_ > 0.25 * h_prev_:
            rho_ *= 10
        else:
            alpha_ += rho_ * hg_
        h_prev_ = hg_
    with torch.no_grad():
        Wse_ = [(W_ + D) * mask_ for D in Deltas_]
        return (W_.detach().cpu().numpy().astype(np.float64),
                [We.cpu().numpy().astype(np.float64) for We in Wse_])

# ============================ data download ==================================
URL_ = ("https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/"
        "lt_interventions_standard_v1.zip")
ZDATA_ = zipfile.ZipFile(io.BytesIO(requests.get(URL_, timeout=600).content))
print("dataset loaded:",
      len([n for n in ZDATA_.namelist() if n.endswith('.csv')]),
      "experiments")

VARS18 = ["red", "green", "blue", "current", "pol_1", "pol_2",
          "ir_1", "vis_1", "ir_2", "vis_2", "ir_3", "vis_3",
          "l_11", "l_12", "l_21", "l_22", "l_31", "l_32"]
MAIN12_ = ["reference", "red_mid", "green_mid", "blue_mid",
           "l_11_mid", "l_12_mid", "l_21_mid", "l_22_mid",
           "l_31_mid", "l_32_mid", "pol_1_mid", "pol_2_mid"]

def gt_matrix_(vars_, edges_):
    W = np.zeros((len(vars_), len(vars_)))
    ii = {n: i for i, n in enumerate(vars_)}
    for u, v in edges_:
        if u in ii and v in ii:
            W[ii[u], ii[v]] = 1.0
    return W

def load_envs_(env_names, vars_, n_per, drop_first, seed):
    raw = []
    for k, en in enumerate(env_names):
        with ZDATA_.open(f"lt_interventions_standard_v1/uniform_{en}.csv") as f_:
            df = pd.read_csv(f_)
        X = df[vars_].to_numpy(dtype=np.float64)[drop_first:]
        if SMOKE:
            X = X[:n_per]
        else:
            rng = np.random.default_rng(100000 * seed + 100 * k + len(en))
            X = X[rng.permutation(len(X))[:n_per]]
        raw.append(X)
    pooled = np.vstack(raw)
    mu_, sd_ = pooled.mean(0), pooled.std(0) + 1e-12
    return [(X - mu_) / sd_ for X in raw], sd_

# ============================ experiment =====================================
HP_ = {"lambda1": 0.1, "lambda3": 0.1, "lambda_ev": 1.0}
VT_GRID_ = [0.02, 0.05, 0.1, 0.2, 0.5] if not SMOKE else [0.02, 0.1]
TAU_GRID_ = [0.05, 0.1] if SMOKE else [0.05, 0.1, 0.15, 0.2]
SEEDS_ = [0] if SMOKE else [0, 1, 2, 3, 4]
N_PER_ = 100 if SMOKE else 500

out_ = {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(DEVICE), "smoke": SMOKE,
        "config": {"vt_grid": VT_GRID_, "tau_grid": TAU_GRID_,
                   "seeds": SEEDS_, "n_per_env": N_PER_, "n_envs": 12,
                   "variant": "12 MAIN12_ envs, VARS18, masked+unmasked grid"}}

W_gt_ = gt_matrix_(VARS18, GT_EDGES)

try:
    t0_ = time.time()
    fits_ = []          # (seed, envs_, st_)
    pooled_ = []
    for seed in SEEDS_:
        envs_, sd_ = load_envs_(MAIN12_, VARS18, N_PER_, 60, seed)
        sd_dev_ = torch.as_tensor(sd_, device=DEVICE, dtype=DTYPE)
        Xp_ = torch.as_tensor(np.vstack(envs_), device=DEVICE, dtype=DTYPE)
        W_p_ = notears_gpu_(Xp_, lambda1=HP_["lambda1"],
                            lambda_ev=HP_["lambda_ev"], scales_dev=sd_dev_,
                            seed=seed)
        _, Ws_ = scin_gpu_([torch.as_tensor(Xe, device=DEVICE, dtype=DTYPE)
                            for Xe in envs_],
                           lambda1=HP_["lambda1"], lambda3=HP_["lambda3"],
                           lambda_ev=HP_["lambda_ev"], scales_dev=sd_dev_,
                           seed=seed, W_init=torch.as_tensor(
                               W_p_, device=DEVICE, dtype=DTYPE))
        fits_.append((seed, envs_, np.stack(Ws_)))
        pooled_.append(W_p_)
        print(f"[fit] seed {seed} done [{time.time()-t0_:.0f}s]")

    # ---- grid: for each variant (unmasked / masked) x vt x tau ----
    grid_ = {"unmasked": {}, "masked": {}}
    pooled_rows_ = []
    for tau_ in TAU_GRID_:
        f1s_, sf1s_ = [], []
        for W_p_ in pooled_:
            b_ = (np.abs(W_p_) > tau_).astype(float)
            f1s_.append(prf_(W_gt_, b_)[2])
            sf1s_.append(prf_(skeleton_(W_gt_), skeleton_(b_))[2])
        pooled_rows_.append({"tau": tau_,
                             "f1": round(float(np.mean(f1s_)), 3),
                             "f1_std": round(float(np.std(f1s_)), 3),
                             "skel_f1": round(float(np.mean(sf1s_)), 3)})
        for variant in ["unmasked", "masked"]:
            for vt_ in VT_GRID_:
                f1s_, sf1s_, ns_ = [], [], 0.0
                for seed, envs_, st_ in fits_:
                    b_ = (select_unmasked_(st_, tau_, vt_)
                          if variant == "unmasked"
                          else scin_select_masked_(st_, envs_, tau_, vt_))
                    f1s_.append(prf_(W_gt_, b_)[2])
                    sf1s_.append(prf_(skeleton_(W_gt_), skeleton_(b_))[2])
                    ns_ += b_.sum()
                grid_[variant][f"{vt_}|{tau_}"] = {
                    "f1": round(float(np.mean(f1s_)), 3),
                    "f1_std": round(float(np.std(f1s_)), 3),
                    "skel_f1": round(float(np.mean(sf1s_)), 3),
                    "n_edges": round(ns_ / len(SEEDS_), 1)}
        print(f"[grid] tau={tau_} done [{time.time()-t0_:.0f}s]")

    # ---- stability rule per variant per tau ----
    rule_ = {}
    for variant in ["unmasked", "masked"]:
        rule_[variant] = {}
        for tau_ in TAU_GRID_:
            pick_ = None
            for vt_, vt2_ in zip(VT_GRID_, VT_GRID_[1:]):
                a_ = grid_[variant][f"{vt_}|{tau_}"]["n_edges"]
                b_ = grid_[variant][f"{vt2_}|{tau_}"]["n_edges"]
                if a_ == b_ and a_ > 0:
                    pick_ = vt_; break
            rule_[variant][str(tau_)] = {
                "picked_var_tol": pick_,
                "perf_at_pick": (grid_[variant][f"{pick_}|{tau_}"]
                                 if pick_ is not None else None),
                "n_edges_by_vt": {str(vt_): grid_[variant][f"{vt_}|{tau_}"]
                                  ["n_edges"] for vt_ in VT_GRID_}}

    best_ = {variant: max(grid_[variant].items(), key=lambda kv: kv[1]["f1"])
             for variant in ["unmasked", "masked"]}
    out_["grid"] = grid_
    out_["pooled_baseline"] = pooled_rows_
    out_["stability_rule"] = rule_
    out_["best_cell"] = {k: {"key": v[0], **v[1]} for k, v in best_.items()}
    out_["pooled_best_f1"] = max(r_["f1"] for r_ in pooled_rows_)
    out_["time_s"] = round(time.time() - t0_, 1)

    print("\n=== summary ===")
    print("pooled best F1:", out_["pooled_best_f1"])
    for variant in ["unmasked", "masked"]:
        print(f"{variant}: best {best_[variant][0]} -> "
              f"{best_[variant][1]}")
        for tau_ in TAU_GRID_:
            r_ = rule_[variant][str(tau_)]
            print(f"  rule tau={tau_}: vt={r_['picked_var_tol']} "
                  f"-> {r_['perf_at_pick']}")
except Exception as ex:
    import traceback
    out_["error"] = repr(ex)
    out_["trace"] = traceback.format_exc()[-2000:]

json.dump(out_, open("exp_stability_chambers.json", "w"), indent=1)
print("\n===== RESULTS JSON (paste this back) =====")
print(json.dumps(out_))
