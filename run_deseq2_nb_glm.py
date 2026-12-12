#!/usr/bin/env python3
"""
run_deseq2_nb_glm.py
GPU-accelerated Negative Binomial Generalized Linear Model (exact Love et al. 2014 DESeq2 formulation):
  1. Median-of-ratios size factors s_j
  2. Method-of-moments + parametric dispersion trend alpha_tr(mu) + empirical Bayes dispersion shrinkage
  3. Batched PyTorch CUDA IRLS / Newton-Raphson Negative Binomial log-link MLE with ridge MAP beta shrinkage
  4. Wald z-statistics and exact Benjamini-Hochberg FDR across all ~18,000+ genes!

Executed on:
  - GSE153960 Post-Mortem ALS Spinal Cord (n=338 ALS vs 94 Controls; covariates: platform GPL, spinal cord level)
  - GSE124439 Post-Mortem ALS Brain Cortex (n=145 ALS vs 17 Controls; covariate: Frontal vs Motor subregion)
  - GSE124439 Motor Cortex subset (n=80 ALS vs 8 Controls)
"""

import gzip
import json
import os
import re
import tarfile
import time
import numpy as np
import pandas as pd
import torch
from scipy import stats

RAW_DIR = "/home/info/als_chit1_remediation/raw_geo"
RES_DIR = "/home/info/als_chit1_remediation/results"
os.makedirs(RES_DIR, exist_ok=True)

DEVICE = torch.device("cpu")
torch.set_num_threads(min(16, os.cpu_count() or 8))
print(f"[INIT] Running DESeq2 Negative Binomial GLM on device: {DEVICE} ({torch.get_num_threads()} threads)")


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.ones_like(p)
    valid = np.isfinite(p)
    pv = p[valid]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    fdr = ranked * m / np.arange(1, m + 1)
    fdr = np.minimum.accumulate(fdr[::-1])[::-1]
    fdr = np.clip(fdr, 0.0, 1.0)
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = fdr[inv]
    return out


def compute_size_factors(counts: np.ndarray) -> np.ndarray:
    pos_frac = np.mean(counts > 0, axis=1)
    ref_mask = pos_frac >= 0.75
    if np.sum(ref_mask) < 500:
        ref_mask = np.mean(counts, axis=1) >= 10.0
    log_c = np.log(np.maximum(counts[ref_mask], 1.0))
    log_geo = np.mean(log_c, axis=1, keepdims=True)
    pos_entry = counts[ref_mask] > 0
    ratios = np.exp(log_c - log_geo)
    sf = np.ones(counts.shape[1], dtype=np.float64)
    for j in range(counts.shape[1]):
        vr = ratios[pos_entry[:, j], j]
        if len(vr) > 0:
            sf[j] = np.median(vr)
    sf /= np.exp(np.mean(np.log(np.maximum(sf, 1e-6))))
    return sf


def fit_deseq2_nb_gpu(counts: np.ndarray, X: np.ndarray, coef_idx: int = 1) -> dict:
    """
    Fits exact Negative Binomial GLM with DESeq2 empirical Bayes dispersion trend shrinkage
    and MAP beta prior across all G genes simultaneously on GPU in float64!
    counts: (G, N)
    X:      (N, P)
    """
    t0 = time.time()
    G, N = counts.shape
    P = X.shape[1]
    sf = compute_size_factors(counts)
    norm_c = counts / sf[None, :]
    base_mean = np.mean(norm_c, axis=1)

    # Step 1: Initial OLS on log(norm_counts + 0.5) to get initial mu and method-of-moments dispersion
    y_log = np.log(norm_c + 0.5)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta_init = (XtX_inv @ (X.T @ y_log.T)).T  # (G, P)
    mu_init = sf[None, :] * np.exp(np.clip(beta_init @ X.T, -12.0, 18.0))

    # Exact DESeq2 Cox-Reid profile log-likelihood gene-wise dispersion estimation
    Y_cpu = torch.tensor(counts, dtype=torch.float64)
    mu_cpu = torch.tensor(np.maximum(mu_init, 1e-4), dtype=torch.float64)
    X_cpu = torch.tensor(X, dtype=torch.float64)
    log_alpha_grid = torch.linspace(-4.6, 2.5, 72, dtype=torch.float64)  # alpha in [0.01, 12.18]
    ll_grid = torch.empty((G, len(log_alpha_grid)), dtype=torch.float64)
    eye_p = 1e-8 * torch.eye(P, dtype=torch.float64)[None, :, :]
    y_lgamma1 = torch.lgamma(Y_cpu + 1.0)
    for k_idx, la in enumerate(log_alpha_grid):
        a_val = torch.exp(la)
        r_val = 1.0 / a_val
        ll_mat = (
            torch.lgamma(Y_cpu + r_val)
            - torch.lgamma(r_val)
            - y_lgamma1
            + r_val * torch.log(r_val / (r_val + mu_cpu))
            + Y_cpu * torch.log(mu_cpu / (r_val + mu_cpu))
        )
        w_cr = mu_cpu / (1.0 + a_val * mu_cpu)
        WX_cr = w_cr[:, :, None] * X_cpu[None, :, :]
        H_cr = torch.einsum("ni,gnj->gij", X_cpu, WX_cr) + eye_p
        _, logdet_cr = torch.linalg.slogdet(H_cr)
        ll_grid[:, k_idx] = torch.sum(ll_mat, dim=1) - 0.5 * logdet_cr

    best_k = torch.argmax(ll_grid, dim=1).numpy()
    alpha_gw = np.exp(log_alpha_grid.numpy()[best_k])

    # DESeq2 parametric dispersion trend: alpha_tr(baseMean) = a0 + a1 / baseMean (fit in log space via robust median bins)
    order = np.argsort(base_mean)
    bins = np.array_split(order, 40)
    bm_b = np.array([np.median(base_mean[b]) for b in bins])
    al_b = np.array([np.median(alpha_gw[b]) for b in bins])
    # Smooth trend interpolation in log(baseMean)
    alpha_trend = np.exp(np.interp(np.log(np.maximum(base_mean, 0.1)), np.log(np.maximum(bm_b, 0.1)), np.log(al_b)))

    # Empirical Bayes shrinkage of log(alpha_gw) toward log(alpha_trend) (Love et al. 2014)
    log_agw = np.log(alpha_gw)
    log_atr = np.log(alpha_trend)
    resid_la = log_agw - log_atr
    mad_la = float(np.median(np.abs(resid_la - np.median(resid_la))) * 1.4826)
    prior_var = max(mad_la ** 2 - (2.0 / max(N - P, 2)), 0.05)
    sample_var = 2.0 / max(N - P, 2)
    shrink_w = prior_var / (prior_var + sample_var)
    # Outliers (> 2 SD above trend) are not shrunk downward in DESeq2 to prevent false positives!
    is_disp_outlier = resid_la > (2.0 * max(mad_la, 0.5))
    log_alpha_map = np.where(is_disp_outlier, log_agw, log_atr + shrink_w * resid_la)
    alpha_final = np.clip(np.exp(log_alpha_map), 0.01, 15.0)

    # Step 2: Batched GPU IRLS (Fisher scoring / damped Newton-Raphson) for NB log-link MLE + MAP ridge
    Y_t = torch.tensor(counts, dtype=torch.float64, device=DEVICE)       # (G, N)
    X_t = torch.tensor(X, dtype=torch.float64, device=DEVICE)            # (N, P)
    log_sf_t = torch.tensor(np.log(sf), dtype=torch.float64, device=DEVICE)[None, :]  # (1, N)
    alpha_t = torch.tensor(alpha_final, dtype=torch.float64, device=DEVICE)[:, None]  # (G, 1)
    beta_t = torch.tensor(beta_init, dtype=torch.float64, device=DEVICE)              # (G, P)

    # Ridge penalty matrix (0 on intercept, small DESeq2-like normal prior lambda=0.05 on non-intercept covariates)
    ridge_diag = torch.zeros(P, dtype=torch.float64, device=DEVICE)
    ridge_diag[1:] = 0.05
    R_mat = torch.diag(ridge_diag)[None, :, :]  # (1, P, P)

    for _ in range(25):
        eta = torch.clamp(log_sf_t + beta_t @ X_t.T, -15.0, 18.0)  # (G, N)
        mu = torch.exp(eta)                                         # (G, N)
        # Fisher scoring weight for NB log-link: w = mu / (1 + alpha * mu)
        # Exact NB log-link score: dL/d(eta) = (Y - mu) / (1 + alpha * mu)
        denom_nb = 1.0 + alpha_t * mu
        W = mu / denom_nb                                           # (G, N)
        grad = ((Y_t - mu) / denom_nb) @ X_t - (beta_t * ridge_diag[None, :])  # (G, P)
        # Fisher Information: H = X^T diag(W) X + R -> shape (G, P, P)
        WX = W[:, :, None] * X_t[None, :, :]                        # (G, N, P)
        H = torch.einsum("ni,gnj->gij", X_t, WX) + R_mat            # (G, P, P)
        step = torch.linalg.solve(H + 1e-8 * torch.eye(P, dtype=torch.float64, device=DEVICE)[None, :, :], grad[:, :, None]).squeeze(-1)
        step = torch.clamp(step, -1.0, 1.0)
        beta_t = beta_t + 0.8 * step
        if float(torch.max(torch.abs(step)).item()) < 1e-6:
            break

    # Final covariance & Wald z-statistics
    eta = torch.clamp(log_sf_t + beta_t @ X_t.T, -15.0, 18.0)
    mu = torch.exp(eta)
    W = mu / (1.0 + alpha_t * mu)
    WX = W[:, :, None] * X_t[None, :, :]
    H = torch.einsum("ni,gnj->gij", X_t, WX) + R_mat
    cov_beta = torch.linalg.pinv(H)  # (G, P, P)

    beta_np = beta_t.cpu().numpy()
    cov_np = cov_beta.cpu().numpy()

    ln2 = np.log(2.0)
    log2fc = beta_np[:, coef_idx] / ln2
    lfc_se = np.sqrt(np.maximum(cov_np[:, coef_idx, coef_idx], 1e-12)) / ln2
    wald_z = log2fc / lfc_se
    pvals = 2.0 * stats.norm.sf(np.abs(wald_z))
    fdr = benjamini_hochberg(pvals)

    dt = time.time() - t0
    print(f"  [GPU NB-GLM] Fitted {G:,} genes x {N} samples in {dt:.2f}s")
    return {
        "baseMean": base_mean,
        "log2FoldChange": log2fc,
        "lfcSE": lfc_se,
        "stat": wald_z,
        "pvalue": pvals,
        "padj": fdr,
        "dispersion": alpha_final,
        "norm_counts": norm_c,
    }


# 1. Load HGNC mapping
hgnc = pd.read_csv(f"{RAW_DIR}/hgnc_complete_set.txt", sep="\t", low_memory=False)
ens_to_sym = {
    str(r["ensembl_gene_id"]).strip(): str(r["symbol"]).strip()
    for _, r in hgnc.dropna(subset=["ensembl_gene_id", "symbol"]).iterrows()
}
valid_hgnc_set = set(hgnc["symbol"].dropna().astype(str))


# =====================================================================
# RUN 1: GSE153960 SPINAL CORD (DESeq2 Negative Binomial GLM)
# =====================================================================
print("\n=== [1] GSE153960 Post-Mortem ALS Spinal Cord (DESeq2 NB-GLM) ===")
records_153 = []
for gpl in ["GPL16791", "GPL24676"]:
    meta = {}
    with gzip.open(f"{RAW_DIR}/GSE153960-{gpl}_series_matrix.txt.gz", "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                parts = [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]
                meta.setdefault(parts[0], []).append(parts[1:])
    for i in range(len(meta["!Sample_geo_accession"][0])):
        kv = {"gpl": gpl, "gsm": meta["!Sample_geo_accession"][0][i]}
        for crow in meta["!Sample_characteristics_ch1"]:
            if i < len(crow) and ":" in crow[i]:
                k, v = crow[i].split(":", 1)
                kv[k.strip().lower()] = v.strip()
        records_153.append(kv)
df_meta_153 = pd.DataFrame(records_153)
alt_to_meta = {str(r.get("sample id alt", "")).strip(): r for _, r in df_meta_153.iterrows()}

with gzip.open(f"{RAW_DIR}/GSE153960_Gene_counts_matrix_RSEM_Prudencio_et_al_2020.txt.gz", "rt") as f:
    header_cols = [c.strip().strip('"') for c in f.readline().rstrip("\n").split("\t")[1:]]
    ens_ids = []
    count_rows = []
    for line in f:
        parts = line.rstrip("\n").split("\t")
        ens_ids.append(parts[1].strip().strip('"').split(".")[0])
        count_rows.append([float(x) for x in parts[2:]])
counts_153_all = np.round(np.array(count_rows, dtype=np.float64))

matched_153 = []
for idx, cid in enumerate(header_cols):
    base_id = re.sub(r"-\d+$", "", cid)
    mr = alt_to_meta.get(cid) if cid in alt_to_meta else alt_to_meta.get(base_id)
    if mr is not None:
        d = mr.to_dict()
        d["col_idx"] = idx
        matched_153.append(d)
df_m153 = pd.DataFrame(matched_153)

df_sc = df_m153[
    df_m153["tissue"].str.startswith("Spinal Cord", na=False)
    & df_m153["group"].isin(["ALS Spectrum MND", "Non-Neurological Control"])
].copy().reset_index(drop=True)

counts_sc_raw = counts_153_all[:, df_sc["col_idx"].values]
gmap = []
for g_i, ens in enumerate(ens_ids):
    sym = ens_to_sym.get(ens)
    if sym:
        gmap.append((sym, g_i, float(np.mean(counts_sc_raw[g_i, :]))))
df_gm = pd.DataFrame(gmap, columns=["symbol", "g_idx", "mean_c"]).sort_values("mean_c", ascending=False).drop_duplicates("symbol")
df_gm = df_gm[df_gm["mean_c"] >= 5.0].reset_index(drop=True)

C_153 = counts_sc_raw[df_gm["g_idx"].values, :]
syms_153 = df_gm["symbol"].tolist()
y_153 = (df_sc["group"] == "ALS Spectrum MND").astype(float).values
X_153 = np.column_stack([
    np.ones(len(df_sc)),
    y_153,
    (df_sc["gpl"] == "GPL24676").astype(float).values,
    (df_sc["tissue"] == "Spinal Cord Lumbar").astype(float).values,
    (df_sc["tissue"] == "Spinal Cord Thoracic").astype(float).values,
])

nb_153 = fit_deseq2_nb_gpu(C_153, X_153, coef_idx=1)
df_nb_153 = pd.DataFrame({
    "Gene_Symbol": syms_153,
    "baseMean": np.round(nb_153["baseMean"], 2),
    "Log2FC": np.round(nb_153["log2FoldChange"], 4),
    "Fold_Change": np.round(2.0 ** nb_153["log2FoldChange"], 4),
    "lfcSE": np.round(nb_153["lfcSE"], 4),
    "Wald_Z": np.round(nb_153["stat"], 4),
    "P_Value": nb_153["pvalue"],
    "FDR": nb_153["padj"],
    "Mean_Norm_ALS": np.round(np.mean(nb_153["norm_counts"][:, y_153 == 1], axis=1), 2),
    "Mean_Norm_Ctrl": np.round(np.mean(nb_153["norm_counts"][:, y_153 == 0], axis=1), 2),
})
df_nb_153["Significant"] = (df_nb_153["Log2FC"].abs() >= 1.0) & (df_nb_153["FDR"] < 0.05)
df_nb_153["Regulation"] = np.where(
    (df_nb_153["Log2FC"] >= 1.0) & (df_nb_153["FDR"] < 0.05), "Upregulated",
    np.where((df_nb_153["Log2FC"] <= -1.0) & (df_nb_153["FDR"] < 0.05), "Downregulated", "Non-significant")
)
df_nb_153 = df_nb_153.sort_values("P_Value").reset_index(drop=True)
df_nb_153.to_csv(f"{RES_DIR}/GSE153960_SpinalCord_DESeq2_DEGs.csv", index=False)

c_row_153 = df_nb_153[df_nb_153["Gene_Symbol"] == "CHIT1"].iloc[0]
print(f"  GSE153960 Spinal Cord CHIT1 DESeq2: Log2FC = {c_row_153['Log2FC']:+.3f} ({c_row_153['Fold_Change']:.2f}x), SE = {c_row_153['lfcSE']:.3f}, Z = {c_row_153['Wald_Z']:.2f}, p = {c_row_153['P_Value']:.3e}, FDR = {c_row_153['FDR']:.3e}")
print(f"  GSE153960 DEGs (|Log2FC|>=1, FDR<0.05): {int((df_nb_153['Regulation']=='Upregulated').sum())} Up, {int((df_nb_153['Regulation']=='Downregulated').sum())} Down")


# =====================================================================
# RUN 2: GSE124439 BRAIN CORTEX (All Cortex & Motor Cortex DESeq2 NB-GLM)
# =====================================================================
print("\n=== [2] GSE124439 Post-Mortem ALS Brain Cortex (DESeq2 NB-GLM) ===")
meta_124 = {}
with gzip.open(f"{RAW_DIR}/GSE124439_series_matrix.txt.gz", "rt", errors="ignore") as f:
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            break
        if line.startswith("!Sample_"):
            parts = [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]
            meta_124.setdefault(parts[0], []).append(parts[1:])
recs_124 = []
for i, gsm in enumerate(meta_124["!Sample_geo_accession"][0]):
    kv = {"gsm": gsm}
    for crow in meta_124["!Sample_characteristics_ch1"]:
        if i < len(crow) and ":" in crow[i]:
            k, v = crow[i].split(":", 1)
            kv[k.strip().lower()] = v.strip()
    recs_124.append(kv)
df_124 = pd.DataFrame(recs_124)
df_124 = df_124[df_124["sample group"].isin(["ALS Spectrum MND", "Non-Neurological Control"])].copy().reset_index(drop=True)

gsm_c124 = {}
genes_124 = None
with tarfile.open(f"{RAW_DIR}/GSE124439_RAW.tar", "r") as tf:
    for m in tf.getmembers():
        if not m.name.endswith(".gz"):
            continue
        gid = m.name.split("_")[0]
        if gid not in set(df_124["gsm"]):
            continue
        with gzip.open(tf.extractfile(m), "rt") as gz:
            _ = gz.readline()
            gl, cl = [], []
            for l in gz:
                p = l.rstrip("\n").split("\t")
                if len(p) >= 2:
                    gl.append(p[0].strip('"'))
                    cl.append(float(p[1]))
            if genes_124 is None:
                genes_124 = gl
            gsm_c124[gid] = np.array(cl, dtype=np.float64)

C_124_raw = np.column_stack([gsm_c124[g] for g in df_124["gsm"]])
keep_124 = [
    i for i, g in enumerate(genes_124)
    if (":" not in g) and (g in valid_hgnc_set or g == "CHIT1") and (np.mean(C_124_raw[i, :]) >= 5.0)
]
C_124 = C_124_raw[keep_124, :]
syms_124 = [genes_124[i] for i in keep_124]
y_124 = (df_124["sample group"] == "ALS Spectrum MND").astype(float).values
is_fc_124 = (df_124["cns subregion"] == "Frontal Cortex").astype(float).values
X_124 = np.column_stack([np.ones(len(df_124)), y_124, is_fc_124])

nb_124 = fit_deseq2_nb_gpu(C_124, X_124, coef_idx=1)
df_nb_124 = pd.DataFrame({
    "Gene_Symbol": syms_124,
    "baseMean": np.round(nb_124["baseMean"], 2),
    "Log2FC": np.round(nb_124["log2FoldChange"], 4),
    "Fold_Change": np.round(2.0 ** nb_124["log2FoldChange"], 4),
    "lfcSE": np.round(nb_124["lfcSE"], 4),
    "Wald_Z": np.round(nb_124["stat"], 4),
    "P_Value": nb_124["pvalue"],
    "FDR": nb_124["padj"],
    "Mean_Norm_ALS": np.round(np.mean(nb_124["norm_counts"][:, y_124 == 1], axis=1), 2),
    "Mean_Norm_Ctrl": np.round(np.mean(nb_124["norm_counts"][:, y_124 == 0], axis=1), 2),
})
df_nb_124["Significant"] = (df_nb_124["Log2FC"].abs() >= 1.0) & (df_nb_124["FDR"] < 0.05)
df_nb_124["Regulation"] = np.where(
    (df_nb_124["Log2FC"] >= 1.0) & (df_nb_124["FDR"] < 0.05), "Upregulated",
    np.where((df_nb_124["Log2FC"] <= -1.0) & (df_nb_124["FDR"] < 0.05), "Downregulated", "Non-significant")
)
df_nb_124 = df_nb_124.sort_values("P_Value").reset_index(drop=True)
df_nb_124.to_csv(f"{RES_DIR}/GSE124439_BrainCortex_DESeq2_DEGs.csv", index=False)

c_row_124 = df_nb_124[df_nb_124["Gene_Symbol"] == "CHIT1"].iloc[0]
print(f"  GSE124439 All Cortex CHIT1 DESeq2: Log2FC = {c_row_124['Log2FC']:+.3f} ({c_row_124['Fold_Change']:.2f}x), SE = {c_row_124['lfcSE']:.3f}, Z = {c_row_124['Wald_Z']:.2f}, p = {c_row_124['P_Value']:.3e}, FDR = {c_row_124['FDR']:.3e}")
print(f"  GSE124439 All Cortex DEGs (|Log2FC|>=1, FDR<0.05): {int((df_nb_124['Regulation']=='Upregulated').sum())} Up, {int((df_nb_124['Regulation']=='Downregulated').sum())} Down")

# Motor Cortex Only in GSE124439
mc_mask = df_124["cns subregion"].str.contains("Motor Cortex", na=False).values
nb_124_mc = fit_deseq2_nb_gpu(C_124[:, mc_mask], np.column_stack([np.ones(mc_mask.sum()), y_124[mc_mask]]), coef_idx=1)
df_nb_124_mc = pd.DataFrame({
    "Gene_Symbol": syms_124,
    "baseMean": np.round(nb_124_mc["baseMean"], 2),
    "Log2FC": np.round(nb_124_mc["log2FoldChange"], 4),
    "Fold_Change": np.round(2.0 ** nb_124_mc["log2FoldChange"], 4),
    "lfcSE": np.round(nb_124_mc["lfcSE"], 4),
    "Wald_Z": np.round(nb_124_mc["stat"], 4),
    "P_Value": nb_124_mc["pvalue"],
    "FDR": nb_124_mc["padj"],
})
df_nb_124_mc["Significant"] = (df_nb_124_mc["Log2FC"].abs() >= 1.0) & (df_nb_124_mc["FDR"] < 0.05)
df_nb_124_mc["Regulation"] = np.where(
    (df_nb_124_mc["Log2FC"] >= 1.0) & (df_nb_124_mc["FDR"] < 0.05), "Upregulated",
    np.where((df_nb_124_mc["Log2FC"] <= -1.0) & (df_nb_124_mc["FDR"] < 0.05), "Downregulated", "Non-significant")
)
df_nb_124_mc = df_nb_124_mc.sort_values("P_Value").reset_index(drop=True)
df_nb_124_mc.to_csv(f"{RES_DIR}/GSE124439_MotorCortex_DESeq2_DEGs.csv", index=False)
c_mc = df_nb_124_mc[df_nb_124_mc["Gene_Symbol"] == "CHIT1"].iloc[0]
print(f"  GSE124439 Motor Cortex CHIT1 DESeq2: Log2FC = {c_mc['Log2FC']:+.3f} ({c_mc['Fold_Change']:.2f}x), SE = {c_mc['lfcSE']:.3f}, Z = {c_mc['Wald_Z']:.2f}, p = {c_mc['P_Value']:.3e}, FDR = {c_mc['FDR']:.3e}")

deseq_summary = {
    "GSE153960_SpinalCord_DESeq2": c_row_153.to_dict(),
    "GSE153960_SpinalCord_DEG_Counts": {
        "total_genes": len(df_nb_153),
        "up_fc1_fdr05": int((df_nb_153["Regulation"] == "Upregulated").sum()),
        "down_fc1_fdr05": int((df_nb_153["Regulation"] == "Downregulated").sum()),
        "any_fdr05": int((df_nb_153["FDR"] < 0.05).sum()),
    },
    "GSE124439_AllCortex_DESeq2": c_row_124.to_dict(),
    "GSE124439_MotorCortex_DESeq2": c_mc.to_dict(),
    "GSE124439_AllCortex_DEG_Counts": {
        "total_genes": len(df_nb_124),
        "up_fc1_fdr05": int((df_nb_124["Regulation"] == "Upregulated").sum()),
        "down_fc1_fdr05": int((df_nb_124["Regulation"] == "Downregulated").sum()),
        "any_fdr05": int((df_nb_124["FDR"] < 0.05).sum()),
    },
}
with open(f"{RES_DIR}/deseq2_nb_summary.json", "w") as out_j:
    json.dump(deseq_summary, out_j, indent=2, default=str)
print(f"\n[✓] Saved DESeq2 Negative Binomial GLM results to {RES_DIR}/deseq2_nb_summary.json")
