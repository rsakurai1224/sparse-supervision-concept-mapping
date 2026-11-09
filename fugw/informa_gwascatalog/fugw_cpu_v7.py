#!/usr/bin/env python3
# fugw_cpu_v5.py
# Compute FUGW between two feature sets + intra-graph distances.
# Now also stores vertex coordinates (for displacement/spread) in output PKL.

import time
from typing import Dict, Any

import os
import numpy as np
import torch
from fugw.mappings import FUGW
import matplotlib.pyplot as plt
import pandas as pd
import argparse
import pickle

print("[INFO] CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("[INFO] torch.cuda.device_count()=", torch.cuda.device_count())
print("[INFO] current_device=", torch.cuda.current_device() if torch.cuda.is_available() else None)
print("[INFO] device_name=", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

# -----------------------------
# Utility
# -----------------------------
def load_csv_matrix(path: str) -> np.ndarray:
    df = pd.read_csv(path, header=None)
    arr = df.values.astype(np.float32)
    return arr

#def normalize_l2(x: np.ndarray, axis=0) -> np.ndarray:
#    norm = np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8
#    return (x / norm).astype(np.float32, copy=False)

def format_rho(rho):
    if float(rho).is_integer():
        return f"{int(rho)}"
    else:
        return f"{rho:.1f}"

def plot_structural_vs_mass(
    C: np.ndarray,
    M: np.ndarray,
    node_labels: list[str] | None = None,
    highlight_indices: list[int] | None = None,
    log_scale: bool = True,
    title: str = "Node-wise structural distortion vs mass mismatch",
    out_dir: str = None,
):
    """
    Visualize node-wise structural contribution (C_i) versus mass mismatch (M_i).
    """
    C = np.asarray(C, dtype=float)
    M = np.asarray(M, dtype=float)

    assert C.shape == M.shape
    n = C.shape[0]
    
    if node_labels is None:
        node_labels = [str(i) for i in range(n)]

    # Transform for logarithmic visualization
    if log_scale:
        C_min = C.min()
        M_min = M.min()

        C_shift = C - C_min + 1e-8 if C_min <= 0 else C
        M_shift = M - M_min + 1e-8 if M_min <= 0 else M

        x = np.log1p(C_shift)
        y = np.log1p(M_shift)
        xlabel = "log1p(structural contribution (shifted))"
        ylabel = "log1p(mass mismatch (shifted))"
    else:
        x = C
        y = M
        xlabel = "structural contribution"
        ylabel = "mass mismatch"

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(x, y, alpha=0.7)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    # Annotate selected nodes
    if highlight_indices is not None and len(highlight_indices) > 0:
        for idx in highlight_indices:
            if 0 <= idx < n:
                ax.annotate(
                    node_labels[idx],
                    (x[idx], y[idx]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=8,
                )

    ax.margins(0.05)
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    if out_dir is not None:
        plt.savefig(out_dir)

    return fig, ax


def pairwise_distances_torch(X: torch.Tensor) -> torch.Tensor:
    """
    X: (n, d) -> pairwise L2 distance matrix (n, n)
    """
    # ||x_i||^2
    x2 = (X ** 2).sum(dim=1, keepdim=True)   # (n, 1)
    # ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i·x_j
    dist2 = x2 + x2.T - 2 * (X @ X.T)
    dist2 = torch.clamp(dist2, min=0.0)
    return torch.sqrt(dist2 + 1e-8)


def node_structural_contributions_source(pi, source_geom, target_geom) -> np.ndarray:
    """
    Decompose the FUGW/GW geometric term into node-wise structural contributions C_i.
    """
    P = np.asarray(pi, dtype=float)  # (n1, n2)
    D1 = np.asarray(source_geom, dtype=float)   # (n1, n1)
    D2 = np.asarray(target_geom, dtype=float)   # (n2, n2)

    n1, n2 = P.shape
    assert D1.shape == (n1, n1)
    assert D2.shape == (n2, n2)

    # Row/column transported mass
    row_mass_source = P.sum(axis=1)   # (n1,)
    col_mass_target = P.sum(axis=0)   # (n2,)

    # --- Term1_i = Σ_j D1_ij^2 * row_mass_source[i] * row_mass_source[j]
    D1_sq = D1 ** 2
    tmp1 = D1_sq @ row_mass_source          # (n1,) : Σ_j D1_ij^2 row_mass_source[j]
    term1 = row_mass_source * tmp1          # (n1,)

    # --- Term2_i = Σ_{k,l} D2_kl^2 * pi_ik * Σ_j pi_jl
    D2_sq = D2 ** 2
    tmp2 = D2_sq @ col_mass_target          # (n2,) : Σ_l D2_kl^2 col_mass_target[l]
    term2 = P @ tmp2                        # (n1,) : Σ_k pi_ik tmp2[k]

    # --- Term3_i = 2 Σ_{j,k,l} D1_ij D2_kl pi_ik pi_jl
    C = P @ D2                              # (n1, n2), D2 対称を仮定
    M = D1 @ C                              # (n1, n2)
    term3 = 2.0 * np.sum(P * M, axis=1)     # (n1,)

    C_source = term1 + term2 - term3        # (n1,)

    return C_source

def node_mass_mismatch_kl(pi, weights=None, rho=1.0, eps=1e-12) -> np.ndarray:
    """
    Compute node-wise mass mismatch M_i based on KL divergence.
    """
    u = pi.sum(axis=1).astype(float)
    n = u.shape[0]

    if weights is None:
        w = np.ones(n, dtype=float) / n
    else:
        w = np.asarray(weights, dtype=float)
        w = w / (w.sum() + eps)

    u = np.clip(u, eps, None)
    w = np.clip(w, eps, None)

    kl_i = u * (np.log(u) - np.log(w)) - u + w
    return rho * kl_i

def estimate_memory_for_fugw(n1: int, n2: int, dtype: torch.dtype = torch.float32) -> float:
    """
    Roughly estimate memory usage [GB] for core FUGW tensors:
      - source_geom (n1, n1)
      - target_geom (n2, n2)
      - pi (n1, n2)

    Actual runtime memory is typically ~1.5–2× higher.
    """
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    total_elems = n1 * n1 + n2 * n2 + n1 * n2
    total_bytes = total_elems * bytes_per_elem
    total_gb = total_bytes / (1024 ** 3)
    return float(total_gb)


# -----------------------------
# Main FUGW computation
# -----------------------------
def compute_fugw_from_embeddings_fugw(
    feat_file_1: str,
    feat_file_2: str,
    graph_file_1: str,
    graph_file_2: str,
    alpha: float,
    rho: float,
    eps: float,
    solver: str = "sinkhorn",
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    max_estimated_mem_gb: float = 40.0,
    save_vertex_coords: bool = True,
    coord_space: str = "unit_l2",  # "unit_l2" or "raw"
    norm: bool = True,
) -> Dict[str, Any]:

    device = str(device)

    X1_np = load_csv_matrix(feat_file_1)
    X2_np = load_csv_matrix(feat_file_2)
    n1, d1 = X1_np.shape
    n2, d2 = X2_np.shape
    if d1 != d2:
        raise ValueError(f"Feature dims mismatch: X1={X1_np.shape}, X2={X2_np.shape}")

    est_mem_gb = estimate_memory_for_fugw(n1, n2, dtype=dtype)
    print(f"[INFO] Estimated core tensor memory ≈ {est_mem_gb:.2f} GB (dtype={dtype})")

    if device.startswith("cuda") and est_mem_gb > max_estimated_mem_gb:
        print(
            f"[WARN] device='{device}' was requested, but "
            f"estimated memory {est_mem_gb:.2f} GB exceeds the allowed "
            f"limit ({max_estimated_mem_gb:.2f} GB). "
            "Automatically switching to CPU execution."
        )
        device = "cpu"
    
    axis = 0
    if norm:
        X1_den = np.linalg.norm(X1_np, axis=axis, keepdims=True) + 1e-8
        X2_den = np.linalg.norm(X2_np, axis=axis, keepdims=True) + 1e-8
        X1_np_use = X1_np / X1_den
        X2_np_use = X2_np / X2_den
    else:
        X1_np_use = X1_np
        X2_np_use = X2_np

    if save_vertex_coords:
        if coord_space == "raw":
            X1_coord_np = X1_np.copy()
            X2_coord_np = X2_np.copy()
        elif coord_space == "unit_l2":
            X1_coord_np = (X1_np / (np.linalg.norm(X1_np, axis=axis, keepdims=True) + 1e-8))
            X2_coord_np = (X2_np / (np.linalg.norm(X2_np, axis=axis, keepdims=True) + 1e-8))
        else:
            raise ValueError(f"Unknown coord_space: {coord_space}")
    else:
        X1_coord_np = None
        X2_coord_np = None

    D1_np = load_csv_matrix(graph_file_1)
    D2_np = load_csv_matrix(graph_file_2)

    if D1_np.shape != (n1, n1):
        raise ValueError(f"D1 shape mismatch: expected {(n1, n1)}, got {D1_np.shape}")
    if D2_np.shape != (n2, n2):
        raise ValueError(f"D2 shape mismatch: expected {(n2, n2)}, got {D2_np.shape}")

    if not np.isfinite(D1_np).all():
        raise ValueError("D1 contains non-finite values")
    if not np.isfinite(D2_np).all():
        raise ValueError("D2 contains non-finite values")
    if D1_np.max() <= 0:
        raise ValueError(f"D1.max() must be > 0, got {D1_np.max()}")
    if D2_np.max() <= 0:
        raise ValueError(f"D2.max() must be > 0, got {D2_np.max()}")

    print("[INFO] min of D1:", D1_np.min(), "max of D1:", D1_np.max())
    print("[INFO] min of D2:", D2_np.min(), "max of D2:", D2_np.max())

    if norm:
        D1_np_use = D1_np / (D1_np.max() + 1e-8)
        D2_np_use = D2_np / (D2_np.max() + 1e-8)
    else:
        D1_np_use = D1_np
        D2_np_use = D2_np

    X1_torch = torch.from_numpy(X1_np_use).to(device=device, dtype=dtype)
    X2_torch = torch.from_numpy(X2_np_use).to(device=device, dtype=dtype)
    D1_torch = torch.from_numpy(D1_np_use).to(device=device, dtype=dtype)
    D2_torch = torch.from_numpy(D2_np_use).to(device=device, dtype=dtype)

    print("[DEBUG] X1", tuple(X1_torch.shape), "X2", tuple(X2_torch.shape),
          "D1", tuple(D1_torch.shape), "D2", tuple(D2_torch.shape))

    X1_torch = X1_torch.transpose(0, 1)
    X2_torch = X2_torch.transpose(0, 1)

    mapping = FUGW(alpha=alpha, rho=rho, eps=eps)

    t0 = time.time()
    _ = mapping.fit(
        X1_torch, X2_torch, D1_torch, D2_torch,
        solver=solver,
        verbose=True,
        device=device,
    )
    elapsed = time.time() - t0

    if device == 'cpu':
        pi = mapping.pi.numpy()
    else:
        pi = mapping.pi.detach().cpu().numpy()  # shape (n1, n2)


    # loss decomposition
    loss_dict = mapping.loss
    def last(key):
        vals = loss_dict.get(key, None)
        if vals is None or len(vals) == 0:
            return None
        return float(vals[-1])

    loss_wass   = last("wasserstein")
    loss_gw     = last("gromov_wasserstein")
    loss_marg1  = last("marginal_constraint_dim1")
    loss_marg2  = last("marginal_constraint_dim2")
    loss_reg    = last("regularization")
    loss_total  = last("total")

    # --- node contribution C_i ---
    C_source_raw = node_structural_contributions_source(
        pi, D1_np_use, D2_np_use,
    )
    
    if loss_gw is not None and np.isfinite(loss_gw):
        s = loss_gw / (C_source_raw.sum() + 1e-12)
        C_source = C_source_raw * s
    else:
        C_source = C_source_raw

    # --- mass mismatch M_i（source / target）by node ---
    rho_src = rho if np.isscalar(rho) else rho[0]
    rho_tgt = rho if np.isscalar(rho) else rho[-1]

    M_source = node_mass_mismatch_kl(pi, weights=None, rho=rho_src)
    M_target = node_mass_mismatch_kl(pi.T, weights=None, rho=rho_tgt)

    results = {
        "elapsed_sec": elapsed,
        "loss_total": loss_total,
        "loss_wass": loss_wass,
        "loss_gw": loss_gw,
        "loss_reg": loss_reg,
        "loss_marg1": loss_marg1,
        "loss_marg2": loss_marg2,
        "pi": pi,
        "mapping_hparams": {
            "alpha": alpha,
            "rho": rho,
            "eps": eps,
            "device": device,
            "dtype": str(dtype),
        },
        "vertex_coords": {
            "space": coord_space,
            "source": X1_coord_np,
            "target": X2_coord_np,
        },
        "C_source": C_source,
        "M_source": M_source,
        "M_target": M_target,
        "mapping": mapping,
    }

    return results


# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-ff1", "--feat_file_1", required=True)
    parser.add_argument("-ff2", "--feat_file_2", required=True)
    parser.add_argument("-fg1", "--graph_file_1", required=True)
    parser.add_argument("-fg2", "--graph_file_2", required=True)
    parser.add_argument("-a", "--alpha", type=float, required=True)
    parser.add_argument("-r", "--rho", type=float, required=True)
    parser.add_argument("-e", "--eps", type=float, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument('--trait_name_dir', type=str, required=True)

    args = parser.parse_args()
    source_name = os.path.basename(args.feat_file_1).replace(".csv", "")
    print("[INFO] source name:", source_name)
    target_name = os.path.basename(args.feat_file_2).replace(".csv", "")
    print("[INFO] target name:", target_name)

    os.makedirs(args.output_dir, exist_ok=True)
    base_name = (
        f"alpha{args.alpha:.2f}_rho{format_rho(args.rho)}_eps{args.eps:.0e}"
    )
    print("[INFO] base directory: ", base_name)
    out_dir = os.path.join(args.output_dir, base_name)
    os.makedirs(out_dir, exist_ok=True)

    results = compute_fugw_from_embeddings_fugw(
        feat_file_1=args.feat_file_1,
        feat_file_2=args.feat_file_2,
        graph_file_1=args.graph_file_1,
        graph_file_2=args.graph_file_2,
        alpha=args.alpha,
        rho=args.rho,
        eps=args.eps,
        device=args.device,
    )
    if np.isnan(results['loss_total']):
        print("[ERROR] losses are NaN.")
        return -1
    
    print("======= hyperparameters =======")
    print(f"alpha:                         {results['mapping_hparams']['alpha']}")
    print(f"eps:                           {results['mapping_hparams']['eps']}")
    print(f"rho:                           {results['mapping_hparams']['rho']}")
    print("=== FUGW loss decomposition ===")
    print(f"Wasserstein (features):        {results['loss_wass']}")
    print(f"Gromov–Wasserstein (geometry): {results['loss_gw']}")
    print(f"Marginal constraint dim1:      {results['loss_marg1']}")
    print(f"Marginal constraint dim2:      {results['loss_marg2']}")
    print(f"Regularization (entropy):      {results['loss_reg']}")
    print(f"Total:                         {results['loss_total']}")
    #print(f"Node-wise structual cotribution C_i:{results['C_source']}")
    #print(f"mass mismatch M_i src:         {results['M_source']}")
    #print(f"mass mismatch M_i tgt:         {results['M_target']}")
    #print(f"mapping object:                {results['mapping']}")
    print(f"pi shape:                      {results['pi'].shape}")
    print(f"total mass (sum of pi):        {results['pi'].sum()}")

    out_path = os.path.join(
        out_dir,
        f"{source_name}_to_{target_name}.pkl"
    )

    with open(out_path, "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[OK] Saved: {out_path}")

    C_source = results["C_source"]   #  (n1,)
    M_source = results["M_source"]   #  (n1,)

    ## highlight top k
    #scores = C_source + M_source
    topk_c = np.argsort(C_source)[-10:] # top k
    topk_m = np.argsort(M_source)[-10:] # top k
    topk = np.concatenate((topk_c, topk_m))
    
    node_labels = pd.read_csv(args.trait_name_dir, header=None, sep='\t').iloc[:,1].to_list()

    title = base_name + "\nSource[" + source_name + "] -> Target[" + target_name + "]"
    fig_file = source_name + '_to_' + target_name + "_distortion_vs_mismatch_source_nodes.png"
    fig_path = os.path.join(out_dir, fig_file)
    _, _ = plot_structural_vs_mass(
        C_source,
        M_source,
        node_labels=[n[:10] for n in node_labels],
        highlight_indices=topk.tolist(),
        log_scale=True,
        title=title,
        out_dir=fig_path,
    )
    return 0

if __name__ == "__main__":
    main()
