import time
import numpy as np
import sklearn
from sklearn.metrics import silhouette_score
import torch
import triton
import triton.language as tl
import cupy as cp

from test import testdata_kmeans


def kmeans_plusplus_init(X, K, random_state=42):
    np.random.seed(random_state)
    
    # Convert input to numpy array efficiently
    if isinstance(X, np.ndarray):
        X_np = X
    elif isinstance(X, torch.Tensor):
        X_np = X.cpu().numpy()
    elif cp and isinstance(X, cp.ndarray):
        X_np = cp.asnumpy(X)
    else:
        raise ValueError("Unsupported input type")
    
    N, D = X_np.shape
    centroids = np.empty((K, D), dtype=X_np.dtype)
    
    # Precompute squared norms of data points
    x_sq_norms = np.einsum('ij,ij->i', X_np, X_np)
    
    # First centroid: random point
    first_idx = np.random.randint(N)
    centroids[0] = X_np[first_idx]
    
    # Initialize distances
    dist_sq = np.full(N, np.inf, dtype=X_np.dtype)
    
    for k in range(1, K):
        # Compute squared distances to last centroid
        last_centroid = centroids[k-1]
        centroid_sq_norm = np.dot(last_centroid, last_centroid)
        dist_sq_last = x_sq_norms + centroid_sq_norm - 2 * X_np.dot(last_centroid)
        
        # Update minimum distances (with numerical stability)
        np.minimum(dist_sq, dist_sq_last, out=dist_sq)
        
        # Calculate probabilities with numerical safety
        probs = np.maximum(dist_sq, 0)  # Ensure non-negative
        probs_sum = probs.sum()
        
        # Handle case where all probabilities are zero (unlikely but possible)
        if probs_sum <= 0:
            # Fall back to uniform probabilities
            probs = np.ones(N) / N
        else:
            probs = probs / probs_sum
        
        # Select next centroid
        next_centroid_idx = np.random.choice(N, p=probs)
        centroids[k] = X_np[next_centroid_idx]
    
    return torch.tensor(centroids, dtype=torch.float32)

@triton.jit
def kmeans_kernel(
    x_ptr,          # Pointer to data matrix (N x D)
    centroids_ptr,  # Pointer to centroids (K x D)
    labels_ptr,     # Pointer to output labels (N,)
    n,              # Number of data points
    k,              # Number of clusters
    d,              # Original dimension
    d_padded: tl.constexpr, # Padded dimension (power of 2)
    BLOCK_SIZE: tl.constexpr,  # Must be power of 2
):
    pid = tl.program_id(axis=0)
    num_pid = tl.num_programs(axis=0)
    num_blocks = tl.cdiv(n, BLOCK_SIZE)
    
    for block_idx in range(pid, num_blocks, num_pid):
        offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n
        
        # Load data with padding handling
        x = tl.zeros((BLOCK_SIZE, d_padded), dtype=tl.float32)
        for dim in range(d):
            val = tl.load(x_ptr + offsets * d + dim, mask=mask)
            x = tl.where(tl.arange(0, d_padded)[None, :] == dim, val[:, None], x)
        
        min_dist = tl.full((BLOCK_SIZE,), float('inf'), dtype=tl.float32)
        min_label = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
        
        for ki in range(k):
            # Load centroid with padding handling
            centroid = tl.zeros((d_padded,), dtype=tl.float32)
            for dim in range(d):
                val = tl.load(centroids_ptr + ki * d + dim)
                centroid = tl.where(tl.arange(0, d_padded) == dim, val, centroid)
            
            diff = x - centroid[None, :]
            dist = tl.sum(diff * diff, axis=1)
            
            closer = dist < min_dist
            min_dist = tl.where(closer, dist, min_dist)
            min_label = tl.where(closer, ki, min_label)
        
        tl.store(labels_ptr + offsets, min_label, mask=mask)

def triton_kmeans(X, K, N, D, max_iters=500, tol=1e-2):
    device = "cuda"
    
    # Calculate next power of 2 for dimension
    d_padded = 1
    while d_padded < D:
        d_padded *= 2
    
    # Initialize centroids
    start_time = time.time()
    centroids = kmeans_plusplus_init(X, K).to(device)

    
    # Prepare input tensor
    if isinstance(X, np.ndarray):
        X_torch = torch.tensor(X, dtype=torch.float32, device=device)
    elif isinstance(X, cp.ndarray):
        X_torch = torch.tensor(cp.asnumpy(X), dtype=torch.float32, device=device)
    else:
        X_torch = X.to(device)
    
    # Ensure tensors are contiguous and have correct shapes
    X_torch = X_torch.contiguous()
    centroids = centroids.contiguous()
    
    # Allocate output
    labels = torch.empty(N, dtype=torch.int64, device=device)
    new_centroids = torch.empty_like(centroids)
    counts = torch.zeros(K, dtype=torch.int64, device=device)
    sums = torch.zeros((K, D), dtype=torch.float32, device=device)  # Note: using original D here
    
    BLOCK_SIZE = 128  # Must be power of 2
    
    for _ in range(max_iters):
        # Launch kernel
        grid = lambda meta: (triton.cdiv(N, meta['BLOCK_SIZE']),)
        kmeans_kernel[grid](
            X_torch, centroids, labels, N, K, D, d_padded,
            BLOCK_SIZE=BLOCK_SIZE
        )
        
        # Reset accumulators
        sums.zero_()
        counts.zero_()
        
        # Update centroids - ensure we're using the correct dimension (D)
        # Create expanded labels with correct dimension
        expanded_labels = labels.view(-1, 1).expand(-1, D)
        
        # Verify shapes match
        assert X_torch.shape == (N, D)
        assert expanded_labels.shape == (N, D)
        assert sums.shape == (K, D)
        
        # Perform scatter add
        sums.scatter_add_(0, expanded_labels, X_torch)
        counts.scatter_add_(0, labels, torch.ones(N, dtype=torch.int64, device=device))
        
        # Compute new centroids
        valid = counts > 0
        new_centroids[valid] = sums[valid] / counts[valid, None]
        new_centroids[~valid] = centroids[~valid]
        
        # Check convergence
        max_diff = torch.max(torch.abs(centroids - new_centroids))
        if max_diff < tol:
            break
        # print(max_diff)

        # if torch.allclose(centroids, new_centroids, atol=1e-03):
        #     break
            
        centroids.copy_(new_centroids)
    

    end_time = time.time()
    return labels, centroids, end_time - start_time

def pytorch_kmeans(X, K, N, D, max_iters=500):
    BATCH_SIZE = 1_000_000
    device = "cuda"

    X = torch.tensor(X, dtype=torch.float32).cuda()

    start_time = time.time()
    centroids_init = kmeans_plusplus_init(X_np, K)

    centroids = centroids_init.cuda()
    new_centroids = torch.full((K, D), -1, dtype=torch.float32).cuda()
    cluster_sums = torch.zeros(K, D, device=device)
    labels = torch.full((N,), -1, dtype=torch.int32).cuda()
    cluster_count = torch.zeros((K,), dtype=torch.float32).cuda()

    for _ in range(max_iters):
        for start in range(0, N, BATCH_SIZE):
            end = min(start + BATCH_SIZE, N)
            batch = X[start:end].cuda()
            distances = torch.cdist(batch, centroids)
            assignments = torch.argmin(distances, dim=1)
            labels[start:end] = assignments

            counts = torch.bincount(assignments, minlength=K)
            cluster_count += counts
            cluster_sums.scatter_add_(0, assignments.view(-1, 1).expand(-1, D), batch)
        
        new_centroids = cluster_sums / cluster_count.clamp(min=1).view(K, 1)


        # delta_centroids = torch.sqrt(torch.sum((centroids - new_centroids)**2, dim=1))
        max_diff = torch.max(torch.abs(centroids - new_centroids))
        # max_diff = torch.max(delta_centroids)
        
        # print(max_diff)
        if max_diff < 1e-2:
            break
        centroids = new_centroids.clone()
        
        cluster_sums.zero_()
        cluster_count.zero_()

        torch.cuda.empty_cache()

    end_time = time.time()
    return labels, centroids, end_time-start_time


def cupy_kmeans(X, K, max_iters=500, tol=1e-2):
    start_time = time.time()
    
    # Convert input to CuPy array if needed
    if isinstance(X, np.ndarray):
        X_cp = cp.asarray(X)
    elif isinstance(X, torch.Tensor):
        X_cp = cp.asarray(X.cpu().numpy())
    else:
        X_cp = X
    
    N, D = X_cp.shape
    
    # k-means++ initialization
    centroids = cp.empty((K, D), dtype=X_cp.dtype)
    centroids[0] = X_cp[cp.random.randint(N)]
    
    dist_sq_min = cp.full(N, cp.inf, dtype=X_cp.dtype)
    for k in range(1, K):
        dist_sq_last = cp.sum((X_cp - centroids[k-1])**2, axis=1)
        dist_sq_min = cp.minimum(dist_sq_min, dist_sq_last)
        probs = dist_sq_min / dist_sq_min.sum()
        
        # Workaround for CuPy's random.choice limitation
        if isinstance(probs, cp.ndarray):
            probs_np = cp.asnumpy(probs)
            next_centroid_idx = np.random.choice(N, p=probs_np)
            centroids[k] = X_cp[next_centroid_idx]
        else:
            next_centroid_idx = np.random.choice(N, p=probs)
            centroids[k] = X_cp[next_centroid_idx]
    
    labels = cp.empty(N, dtype=cp.int32)
    
    for _ in range(max_iters):
        # Compute distances and assign labels
        distances = cp.zeros((N, K))
        for k in range(K):
            distances[:, k] = cp.sum((X_cp - centroids[k])**2, axis=1)
        labels = cp.argmin(distances, axis=1)
        
        # Compute new centroids
        new_centroids = cp.zeros_like(centroids)
        counts = cp.zeros(K, dtype=cp.int32)
        
        for k in range(K):
            mask = (labels == k)
            if mask.any():
                new_centroids[k] = X_cp[mask].mean(axis=0)
                counts[k] = mask.sum()
        
        # Handle empty clusters
        empty_clusters = (counts == 0)
        if empty_clusters.any():
            new_centroids[empty_clusters] = centroids[empty_clusters]
        
        # Check convergence
        max_diff = cp.max(cp.abs(centroids - new_centroids))
        if max_diff < tol:
            break
            
        centroids = new_centroids
    
    end_time = time.time()
    return cp.asnumpy(labels), cp.asnumpy(centroids), end_time - start_time

if __name__ == '__main__':
    torch.manual_seed(42)
    np.random.seed(42)
    print("Start generating data...")
    N, D, X_np, K = testdata_kmeans("")
    print(f"Generated data: N={N}, D={D}, K={K}")

    # Scikit-learn baseline
    print("\nRunning Scikit-learn KMeans...")
    start_time = time.time()
    kmeans_skl = sklearn.cluster.KMeans(
        n_clusters=K, random_state=42, 
        init='k-means++', n_init=1, 
        max_iter=500, tol=1e-4
    )
    kmeans_skl.fit(X_np)
    cpu_time = time.time() - start_time
    print(f"Scikit-learn KMeans took {cpu_time:.6f} seconds.")
    
    # Triton implementation
    print("\nRunning Triton KMeans...")
    labels_triton, centroids_triton, triton_time = triton_kmeans(X_np, K, N, D)
    print(f"Triton KMeans took {triton_time:.6f} seconds.")
    print(f"Speedup: {cpu_time / triton_time:.2f}x")
    
    # PyTorch implementation
    print("\nRunning PyTorch KMeans...")
    labels_pytorch, centroids_pytorch, pytorch_time = pytorch_kmeans(X_np, K, N, D)
    print(f"PyTorch KMeans took {pytorch_time:.6f} seconds.")
    print(f"Speedup: {cpu_time / pytorch_time:.2f}x")

    # CuPy implementation
    # print("\nRunning CuPy KMeans...")
    # labels_cupy, centroids_cupy, cupy_time = cupy_kmeans(X_np, K)
    # print(f"CuPy KMeans took {cupy_time:.6f} seconds.")
    # print(f"Speedup: {cpu_time / cupy_time:.2f}x")
    
    # Verify results
    def calculate_inertia(X, centroids, labels):
        return np.sum((X - centroids[labels])**2)
    
    skl_inertia = kmeans_skl.inertia_
    triton_inertia = calculate_inertia(X_np, centroids_triton.cpu().numpy(), labels_triton.cpu().numpy())
    pytorch_inertia = calculate_inertia(X_np, centroids_pytorch.cpu().numpy(), labels_pytorch.cpu().numpy())
    # cupy_inertia = calculate_inertia(X_np, centroids_cupy, labels_cupy)
    
    print("\nInertia values:")
    print(f"Scikit-learn: {skl_inertia:.4f}")
    print(f"Triton: {triton_inertia:.4f}")
    print(f"PyTorch: {pytorch_inertia:.4f}")
    # print(f"CuPy: {cupy_inertia:.4f}")