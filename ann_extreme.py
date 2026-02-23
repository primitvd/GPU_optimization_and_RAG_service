import argparse
import time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import numpy as np
import sklearn
import sklearn.cluster
import sklearn.neighbors
import sklearn.preprocessing
import pandas as pd
import cupy as cp
import gc

from test import testdata_ann

# --- Configuration ---
METRICS = ['l2', 'cosine', 'manhattan', 'dot']
DTYPES_TO_TEST = {
    "fp32": (torch.float32, np.float32),
    "fp16": (torch.float16, np.float16),
}
DEFAULT_TORCH_DTYPE = torch.float32
DEFAULT_NP_DTYPE = np.float32

# --- Timing Utilities ---
def timed_op_cpu(func):
    start = time.perf_counter()
    result = func()
    end = time.perf_counter()
    return result, end - start

def timed_op_gpu(func):
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start_event.record()
    result = func()
    end_event.record()
    torch.cuda.synchronize()
    elapsed_time_ms = start_event.elapsed_time(end_event)
    return result, elapsed_time_ms / 1000.0

'''def optimized_kmeans(data, n_clusters, batch_size=10000, max_iter=100, device='cuda'):
    """Highly optimized K-Means implementation that preserves original functionality"""
    # Convert to numpy if on GPU to use MiniBatchKMeans
    if isinstance(data, torch.Tensor):
        data_np = data.cpu().numpy()
    else:
        data_np = data
        
    # Use MiniBatchKMeans for faster clustering
    kmeans = sklearn.cluster.MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=batch_size,
        max_iter=max_iter,
        init='k-means++',
        n_init=3,
        random_state=42
    )
    
    # Fit and get results
    kmeans.fit(data_np)
    centroids = torch.tensor(kmeans.cluster_centers_, device=device)
    labels = torch.tensor(kmeans.labels_, device=device)
    
    # Refinement for high dimensions
    # if data_np.shape[1] >= 1024:
    #     refined_centroids = []
    #     for i in range(n_clusters):
    #         cluster_points = data_np[kmeans.labels_ == i]
    #         if len(cluster_points) > 0:
    #             refined_centroids.append(cluster_points.mean(axis=0))
    #         else:
    #             refined_centroids.append(kmeans.cluster_centers_[i])
    #     centroids = torch.tensor(np.array(refined_centroids), device=device)
    
    return centroids, labels'''

def optimized_kmeans(data, n_clusters, batch_size=10000, max_iter=100, device='cuda', metric='l2'):
    """Highly optimized K-Means implementation that preserves original functionality"""
    # Convert to numpy if on GPU to use MiniBatchKMeans
    if isinstance(data, torch.Tensor):
        data_np = data.cpu().numpy()
    else:
        data_np = data
        
    # Use MiniBatchKMeans for faster clustering
    kmeans = sklearn.cluster.MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=batch_size,
        max_iter=max_iter,
        init='k-means++',
        n_init=3,
        random_state=42
    )
    
    # Metric-specific preprocessing
    if metric in ['cosine', 'dot']:
        data_np = sklearn.preprocessing.normalize(data_np)
    
    # Fit and get results
    kmeans.fit(data_np)
    centroids = kmeans.cluster_centers_
    labels = kmeans.labels_
    
    # Metric-specific centroid refinement
    if metric in ['cosine', 'dot']:
        centroids = sklearn.preprocessing.normalize(centroids)
        # Additional spherical refinement
        for i in range(n_clusters):
            cluster_points = data_np[labels == i]
            if len(cluster_points) > 0:
                centroids[i] = cluster_points.mean(axis=0)
        centroids = sklearn.preprocessing.normalize(centroids)
    
    # Refinement for high dimensions
    # if data_np.shape[1] >= 1024:
    #     refined_centroids = []
    #     for i in range(n_clusters):
    #         cluster_points = data_np[kmeans.labels_ == i]
    #         if len(cluster_points) > 0:
    #             refined_centroids.append(cluster_points.mean(axis=0))
    #         else:
    #             refined_centroids.append(kmeans.cluster_centers_[i])
    #     centroids = torch.tensor(np.array(refined_centroids), device=device)
    
    return torch.tensor(centroids, device=device), torch.tensor(labels, device=device)

# --- ANN Helper ---
def get_cluster_subset(A, X, centroids, labels, num_clusters_to_search, metric):
    """Enhanced version with better cluster selection for high dimensions"""
    N_centroids, D = centroids.shape
    
    # Calculate distances with more numerical stability
    if metric == 'l2':
        dists = torch.cdist(X.unsqueeze(0), centroids, p=2).squeeze(0)
    elif metric == 'manhattan':
        dists = torch.sum(torch.abs(centroids - X.unsqueeze(0)), dim=1)
    elif metric == 'cosine':
        X_norm = F.normalize(X.unsqueeze(0), p=2, dim=1)
        centroids_norm = F.normalize(centroids, p=2, dim=1)
        dists = 1.0 - torch.mm(X_norm, centroids_norm.t()).squeeze(0)
    elif metric == 'dot':
        dists = -torch.mv(centroids, X)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    # Adaptive cluster selection based on distance distribution
    # if D >= 1024:
    #     # For high dimensions, use a proportion-based approach
    #     sorted_dists, sorted_indices = torch.sort(dists)
    #     threshold = sorted_dists[num_clusters_to_search-1] * 1.5  # Expand search radius
    #     closest_centroid_indices = sorted_indices[dists <= threshold]
    # else:
        # Original behavior for lower dimensions
    k_centroids = min(num_clusters_to_search, N_centroids)
    if dists.numel() == 0:
        closest_centroid_indices = torch.tensor([], dtype=torch.long, device=A.device)
    else:
        k_centroids = min(k_centroids, dists.numel())
        if k_centroids > 0:
            closest_centroid_indices = torch.topk(dists, k_centroids, largest=False).indices
        else:
            closest_centroid_indices = torch.tensor([], dtype=torch.long, device=A.device)

    # Find the indices in the original data 'A' that belong to these clusters
    if closest_centroid_indices.numel() > 0:
        mask = torch.isin(labels, closest_centroid_indices)
        subset_indices = torch.nonzero(mask).squeeze(1)
    else:
        subset_indices = torch.tensor([], dtype=torch.long, device=A.device)

    # Get the actual data points for the subset
    if subset_indices.numel() > 0:
        cluster_subset = A[subset_indices]
    else:
        cluster_subset = torch.empty((0, A.shape[1]), dtype=A.dtype, device=A.device)

    return cluster_subset, subset_indices

# --- CuPy Implementations ---
def cupy_knn(A: cp.ndarray, X: cp.ndarray, K: int, metric: str):
    """Brute-force KNN using CuPy."""
    def compute():
        if A.shape[0] == 0:
            return cp.array([], dtype=cp.int64), cp.array([], dtype=A.dtype)

        if metric == 'l2':
            dists = cp.sum((A - X.reshape(1, -1))**2, axis=1)
        elif metric == 'manhattan':
            dists = cp.sum(cp.abs(A - X.reshape(1, -1)), axis=1)
        elif metric == 'cosine':
            A_norm = cp.linalg.norm(A, axis=1)
            X_norm = cp.linalg.norm(X)
            norms_product = A_norm * X_norm + 1e-4
            dot_products = cp.matmul(A, X)
            dists = 1.0 - dot_products / norms_product
        elif metric == 'dot':
            dists = -cp.matmul(A, X)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        k_actual = min(K, A.shape[0])
        if k_actual <= 0:
            return cp.array([], dtype=cp.int64), cp.array([], dtype=A.dtype)

        top_indices = cp.argsort(dists)[:k_actual]
        values = A[top_indices]
        return top_indices, values

    result_indices, result_values = compute()
    return result_indices, result_values

def cupy_ann(A: cp.ndarray, X: cp.ndarray, K: int, centroids, labels, num_clusters_to_search: int, metric: str):
    """ANN using CuPy KNN on selected clusters."""
    cluster_subset, subset_indices = get_cluster_subset_cupy(A, X, centroids, labels, num_clusters_to_search, metric)

    if cluster_subset.shape[0] == 0:
        return cp.array([], dtype=cp.int64), cp.array([], dtype=A.dtype)

    subset_knn_indices, subset_knn_dists = cupy_knn(cluster_subset, X, K, metric)
    original_indices = subset_indices[subset_knn_indices]
    return original_indices, subset_knn_dists

def get_cluster_subset_cupy(A: cp.ndarray, X: cp.ndarray, centroids: cp.ndarray, labels: cp.ndarray, num_clusters_to_search: int, metric: str):
    """CuPy version of get_cluster_subset"""
    if centroids.shape[0] == 0:
        return cp.array([]), cp.array([])

    if metric == 'l2':
        centroid_dists = cp.sum((centroids - X.reshape(1, -1))**2, axis=1)
    elif metric == 'manhattan':
        centroid_dists = cp.sum(cp.abs(centroids - X.reshape(1, -1)), axis=1)
    elif metric == 'cosine':
        centroid_norms = cp.linalg.norm(centroids, axis=1)
        x_norm = cp.linalg.norm(X)
        norms_product = centroid_norms * x_norm + 1e-4
        dot_products = cp.matmul(centroids, X)
        centroid_dists = 1.0 - dot_products / norms_product
    elif metric == 'dot':
        centroid_dists = -cp.matmul(centroids, X)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    top_cluster_indices = cp.argsort(centroid_dists)[:num_clusters_to_search]
    mask = cp.isin(labels, top_cluster_indices)
    subset = A[mask]
    subset_indices = cp.arange(A.shape[0])[mask]
    return subset, subset_indices

# --- PyTorch Implementations ---
def pytorch_knn(A: torch.Tensor, X: torch.Tensor, K: int, metric: str, device='cuda'):
    """Brute-force KNN using PyTorch."""
    if device == "cpu":
        A = A.cpu()
        X = X.cpu()

    def compute():
        if A.shape[0] == 0:
            return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

        if metric == 'l2':
            dists = torch.sum((A - X.unsqueeze(0))**2, dim=1)
        elif metric == 'manhattan':
            dists = torch.sum(torch.abs(A - X.unsqueeze(0)), dim=1)
        elif metric == 'cosine':
            A_norm = torch.norm(A, dim=1)
            X_norm = torch.norm(X)
            norms_product = A_norm * X_norm + 1e-4
            dot_products = torch.mv(A, X)
            dists = 1.0 - dot_products / norms_product
        elif metric == 'dot':
            dists = -torch.mv(A, X)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        k_actual = min(K, A.shape[0])
        if k_actual <= 0:
            return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

        topk_values, topk_indices = torch.topk(dists, k_actual, largest=False)
        return topk_indices, topk_values

    result_indices, result_values = compute()
    return result_indices, result_values

def pytorch_ann(A: torch.Tensor, X: torch.Tensor, K: int, centroids, labels, num_clusters_to_search: int, metric: str):
    """ANN using PyTorch KNN on selected clusters."""
    cluster_subset, subset_indices = get_cluster_subset(A, X, centroids, labels, num_clusters_to_search, metric)

    if cluster_subset.shape[0] == 0:
        return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

    subset_knn_indices, subset_knn_dists = pytorch_knn(cluster_subset, X, K, metric)
    original_indices = subset_indices[subset_knn_indices]
    return original_indices, subset_knn_dists

# --- Triton Kernels ---
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128, 'TILE_D': 32}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256, 'TILE_D': 64}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 512, 'TILE_D': 128}, num_warps=8),
    ],
    key=['N', 'D']
)
@triton.jit
def extreme_l2_kernel(
    rows_ptr, point_ptr, dist_ptr,
    N, D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_D: tl.constexpr,
    stride_row: tl.constexpr,
    stride_point: tl.constexpr
):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_SIZE
    offsets = row_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    
    dist_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    
    for d in range(0, D, TILE_D):
        cols = d + tl.arange(0, TILE_D)
        col_mask = cols < D
        
        point_tile = tl.load(point_ptr + cols, mask=col_mask, other=0.0)
        rows = tl.load(
            rows_ptr + offsets[:, None] * stride_row + cols[None, :],
            mask=mask[:, None] & col_mask[None, :],
            other=0.0
        )
        
        diff = rows - point_tile[None, :]
        dist_acc += tl.sum(diff * diff, axis=1)
    
    tl.store(dist_ptr + offsets, dist_acc, mask=mask)

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128, 'TILE_D': 32}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256, 'TILE_D': 64}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 512, 'TILE_D': 128}, num_warps=8),
    ],
    key=['N', 'D']
)
@triton.jit
def extreme_cosine_kernel(
    rows_ptr, point_ptr, dist_ptr,
    N, D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_D: tl.constexpr,
    stride_row: tl.constexpr,
    stride_point: tl.constexpr
):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_SIZE
    offsets = row_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    
    dot_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    norm_a_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    norm_b_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    
    for d in range(0, D, TILE_D):
        cols = d + tl.arange(0, TILE_D)
        col_mask = cols < D
        
        point_tile = tl.load(point_ptr + cols, mask=col_mask, other=0.0)
        rows = tl.load(
            rows_ptr + offsets[:, None] * stride_row + cols[None, :],
            mask=mask[:, None] & col_mask[None, :],
            other=0.0
        )
        
        dot_acc += tl.sum(rows * point_tile[None, :], axis=1)
        norm_a_acc += tl.sum(rows * rows, axis=1)
        norm_b_acc += tl.sum(point_tile * point_tile, axis=0)
    
    norm_a = tl.sqrt(norm_a_acc)
    norm_b = tl.sqrt(norm_b_acc)
    cosine_sim = dot_acc / (norm_a * norm_b + 1e-4)
    cosine_dist = 1.0 - cosine_sim
    
    tl.store(dist_ptr + offsets, cosine_dist, mask=mask)

def triton_knn(A: torch.Tensor, X: torch.Tensor, K: int, metric: str, batch_size: int = 1_000_000):
    """
    Brute-force KNN using the optimized Triton kernel.
    Handles batching for large A.
    """
    N, D = A.shape
    if N == 0:
        return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

    distances = torch.empty(N, device='cuda', dtype=torch.float32)

    def grid(meta):
        return (triton.cdiv(min(batch_size, N), meta['BLOCK_SIZE']),)

    if metric == 'l2':
        if N > batch_size:
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                extreme_l2_kernel[grid](
                    A[start:end], X, distances[start:end],
                    end-start, D,
                    stride_row=A.stride(0),
                    stride_point=X.stride(0)
                )
        else:
            extreme_l2_kernel[grid](
                A, X, distances, N, D,
                stride_row=A.stride(0),
                stride_point=X.stride(0)
            )
    elif metric == 'cosine':
        if N > batch_size:
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                extreme_cosine_kernel[grid](
                    A[start:end], X, distances[start:end],
                    end-start, D,
                    stride_row=A.stride(0),
                    stride_point=X.stride(0)
                )
        else:
            extreme_cosine_kernel[grid](
                A, X, distances, N, D,
                stride_row=A.stride(0),
                stride_point=X.stride(0)
            )
    else:
        raise ValueError(f"Unsupported metric for Triton: {metric}")
    
    torch.cuda.synchronize()

    k_actual = min(K, N)
    if k_actual <= 0:
        return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

    topk_values, topk_indices = torch.topk(distances, k_actual, largest=False)
    return topk_indices, topk_values

def triton_ann(A: torch.Tensor, X: torch.Tensor, K: int, centroids, labels, num_clusters_to_search: int = 12, metric: str = "l2", batch_size: int = 1_000_000):
    """Enhanced ANN with recall boosting"""
    cluster_subset, subset_indices = get_cluster_subset(A, X, centroids, labels, num_clusters_to_search, metric)
    
    if cluster_subset.shape[0] == 0:
        return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)
    
    X_subset_compute = X.to(cluster_subset.dtype)
    subset_knn_indices, subset_knn_dists = triton_knn(cluster_subset, X_subset_compute, K, metric, batch_size)
    
    # High-dimensional re-ranking
    if A.shape[1] >= 1024 and subset_knn_indices.numel() > 0:
        expanded_k = min(2 * K, cluster_subset.shape[0])
        if expanded_k > subset_knn_indices.shape[0]:
            expanded_knn_indices, expanded_knn_dists = triton_knn(
                cluster_subset, X_subset_compute, expanded_k, metric, batch_size
            )
            candidates = cluster_subset[expanded_knn_indices]
            if metric == 'l2':
                refined_dists = torch.cdist(X.unsqueeze(0), candidates, p=2).squeeze(0)
            elif metric == 'cosine':
                refined_dists = 1.0 - F.cosine_similarity(X.unsqueeze(0), candidates)
            topk_values, topk_indices = torch.topk(refined_dists, K, largest=False)
            subset_knn_indices = expanded_knn_indices[topk_indices]
            subset_knn_dists = topk_values
    
    if subset_knn_indices.numel() > 0:
        original_indices = subset_indices[subset_knn_indices]
    else:
        original_indices = torch.tensor([], dtype=torch.long, device=A.device)
    
    return original_indices, subset_knn_dists

# --- Benchmarking Function ---
def benchmark(N, D, A, X, K, num_clusters=16, num_clusters_to_search=12, metrics=METRICS, dtypes=DTYPES_TO_TEST):

    kmeans_batch_size = min(10_000, N // 100)
    kmeans_max_iter = 50 if N > 1_000_000 else 10
    
    print("="*20 + " Benchmarking " + "="*20)
    print(f"Dataset: N={N:,}, D={D}")
    print(f"Query: K={K}")
    print(f"ANN Params: num_clusters={num_clusters}, num_clusters_to_search={num_clusters_to_search}")
    print(f"Metrics: {metrics}")
    print(f"DataTypes: {list(dtypes.keys())}")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print("-" * 52)

    results = []

    for dtype_key, (torch_dtype, np_dtype) in dtypes.items():
        if np_dtype is None and dtype_key=='bf16':
            print(f"\n--- Skipping {dtype_key.upper()} (NumPy conversion issues) ---")
            continue
        if torch.cuda.get_device_capability(0)[0] < 8 and dtype_key == 'bf16':
            print(f"\n--- Skipping {dtype_key.upper()} (Requires Ampere GPU Arch sm_80+) ---")
            continue
        if torch.cuda.get_device_capability(0)[0] < 7 and dtype_key == 'fp16':
            print(f"\n--- Skipping {dtype_key.upper()} (Requires Volta GPU Arch sm_70+ for good perf) ---")

        print(f"\n===== Testing DataType: {dtype_key.upper()} =====")

        # Generate Data
        print("Generating data...")
        try:
            A_gen = torch.tensor(A, device='cpu', dtype=torch.float32)
            X_gen = torch.tensor(X, device='cpu', dtype=torch.float32)

            print(f"Data generation: {A_gen.element_size() * A_gen.nelement() / 1024**3:.2f} GB")

            A = A_gen.to(torch_dtype).cuda()
            X = X_gen.to(torch_dtype).cuda()

            print(f"Data transfer to GPU: {A.element_size() * A.nelement() / 1024**3:.2f} GB")

            A_cp = cp.array(A.cpu().numpy())
            X_cp = cp.array(X.cpu().numpy())
            print(f"Data memory: {A.element_size() * A.nelement() / 1024**3:.2f} GB")
        except Exception as e:
            print(f"Error during data generation or casting for {dtype_key}: {e}")
            gc.collect()
            torch.cuda.empty_cache()
            continue

        for metric in metrics:
            print(f"\n--- Benchmarking Metric: {metric.upper()} ---")
            gc.collect()
            torch.cuda.empty_cache()

            # K-Means clustering for current metric
            print("Running Optimized K-Means clustering...")
            try:
                start_time = time.time()
                centroids, labels = optimized_kmeans(
                    A_gen if not torch.cuda.is_available() else A,
                    n_clusters=num_clusters,
                    batch_size=kmeans_batch_size,
                    max_iter=kmeans_max_iter,
                    device=A.device,
                    metric=metric
                )
                t_kmeans = time.time() - start_time
                
                centroids = centroids.to(torch_dtype)
                labels = labels.to(torch.int32)
                centroids_cp = cp.array(centroids.cpu().numpy())
                labels_cp = cp.array(labels.cpu().numpy())
                
                print(f"KMeans Time: {t_kmeans:.4f}s | Clusters: {num_clusters}")
            except Exception as e:
                print(f"Error during clustering: {e}")
                results.append({
                    'Impl': 'KMeans Init',
                    'Metric': metric,
                    'DataType': dtype_key,
                    'Time (s)': -1,
                    'Recall': -1
                })
                gc.collect()
                torch.cuda.empty_cache()
                continue

            # Ground Truth
            print("Running Ground Truth (PyTorch KNN)...")
            try:
                _, _ = pytorch_knn(A, X, K, metric)  # Warmup
                (gt_idx_th, gt_dist_th), t_pytorch_knn = timed_op_gpu(lambda: pytorch_knn(A, X, K, metric,"cpu"))
                print(f"{'PyTorch KNN (GT)':<20} | Time: {t_pytorch_knn:>8.4f}s | Indices: {gt_idx_th.shape[0]}")
                results.append({
                    'Impl': 'PyTorch KNN (GT)',
                    'Metric': metric,
                    'DataType': dtype_key,
                    'Time (s)': t_pytorch_knn,
                    'Recall': 1.0
                })
                gt_set = set(gt_idx_th.cpu().numpy()) if gt_idx_th.numel() > 0 else set()
                if not gt_set: print("Warning: Ground truth is empty!")
            except Exception as e:
                print(f"Error in PyTorch KNN ({metric}, {dtype_key}): {e}")
                results.append({
                    'Impl': 'PyTorch KNN (GT)',
                    'Metric': metric,
                    'DataType': dtype_key,
                    'Time (s)': -1,
                    'Recall': -1
                })
                gc.collect()
                torch.cuda.empty_cache()

            # Framework Benchmarks
            frameworks = [
                ('Cupy ANN', lambda: timed_op_gpu(lambda: cupy_ann(A_cp, X_cp, K, centroids_cp, labels_cp, num_clusters_to_search, metric))),
                ('PyTorch ANN', lambda: timed_op_gpu(lambda: pytorch_ann(A, X, K, centroids, labels, num_clusters_to_search, metric))),
                ('Triton ANN', lambda: timed_op_gpu(lambda: triton_ann(A, X, K, centroids, labels, num_clusters_to_search, metric, batch_size=2_000_000))),
            ]

            for name, func in frameworks:
                print(f"Running {name}...")
                try:
                    _ = func()  # Warmup
                    (idx, dist), t = func()

                    recall = -1.0
                    if gt_set:
                        idx_np = idx.cpu().numpy() if hasattr(idx, 'cpu') else idx.get()
                        correct = len(set(idx_np) & gt_set) if len(idx_np) > 0 else 0
                        recall = correct / min(K, len(gt_set)) if len(gt_set) > 0 else 1.0

                    print(f"{name:<20} | Time: {t:>8.4f}s | Recall: {recall:>5.1%} | Indices: {len(idx_np) if gt_set else idx.shape[0]}")
                    results.append({
                        'Impl': name,
                        'Metric': metric,
                        'DataType': dtype_key,
                        'Time (s)': t,
                        'Recall': recall
                    })
                except Exception as e:
                    print(f"ERROR running {name} for {metric}, {dtype_key}: {e}")
                    results.append({
                        'Impl': name,
                        'Metric': metric,
                        'DataType': dtype_key,
                        'Time (s)': -1,
                        'Recall': -1
                    })
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()

        del A, X, centroids, labels, A_gen, X_gen
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "="*20 + " Benchmark Results " + "="*20)
    if results:
        df_results = pd.DataFrame(results)
        df_results['Time (s)'] = df_results['Time (s)'].map(lambda x: '{:.4f}'.format(x) if x != -1 else 'N/A')
        df_results['Recall'] = df_results['Recall'].map(lambda x: '{:.1%}'.format(x) if x != -1 else 'N/A')
        print(df_results.to_string())
    else:
        print("No benchmark results were recorded")
    print("\nBenchmark Complete.")

def to_numpy(x):
    if hasattr(x, 'cpu') and hasattr(x, 'numpy'):
        return x.cpu().numpy()
    elif hasattr(x, 'get'):
        return x.get()
    elif isinstance(x, np.ndarray):
        return x
    else:
        raise TypeError(f"Unsupported type: {type(x)}")

def num_elements(x):
    if hasattr(x, 'numel'):
        return x.numel()
    elif hasattr(x, 'size'):
        return x.size
    else:
        return len(x)

if __name__ == "__main__":

    N, D, A, X, K = testdata_ann("")

    benchmark(
        N,
        D,
        A,
        X,
        K,
        num_clusters=16,
        num_clusters_to_search=12,
        metrics=['l2', 'cosine'],
        dtypes={"fp32": (torch.float32, np.float32)}
    )
