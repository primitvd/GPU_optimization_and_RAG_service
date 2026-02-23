import time
import torch
import triton
import triton.language as tl
import numpy as np
import sklearn
import sklearn.cluster
import sklearn.neighbors
import pandas as pd
import cupy as cp
import gc # Garbage collector for memory management

from test import testdata_knn

# --- Configuration ---
METRICS = ['l2', 'cosine', 'manhattan', 'dot']
# DTYPES_TO_TEST = [np.float32, np.float16] # Add np.float16
DTYPES_TO_TEST = {
    "fp32": (torch.float32, np.float32),
    "fp16": (torch.float16, np.float16),
    # "bf16": (torch.bfloat16, None) # bf16 numpy support is tricky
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
    # Ensure inputs are on GPU before starting timer if func expects them
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize() # Ensure previous work is done
    start_event.record()
    result = func()
    end_event.record()
    torch.cuda.synchronize() # Wait for the func to finish
    elapsed_time_ms = start_event.elapsed_time(end_event)
    return result, elapsed_time_ms / 1000.0 # Return time in seconds


# --- CuPy Implementations ---

def cupy_knn(A: cp.ndarray, X: cp.ndarray, K: int, metric: str):
    """Brute-force KNN using CuPy."""
    def compute():
        if A.shape[0] == 0: # Handle empty A
            return cp.array([], dtype=cp.int64), cp.array([], dtype=A.dtype)

        if metric == 'l2':
            dists = cp.sum((A - X.reshape(1, -1))**2, axis=1)
        elif metric == 'manhattan':
            dists = cp.sum(cp.abs(A - X.reshape(1, -1)), axis=1)
        elif metric == 'cosine':
            # Batched cosine distance
            A_norm = cp.linalg.norm(A, axis=1)
            X_norm = cp.linalg.norm(X)
            norms_product = A_norm * X_norm + 1e-2 # Epsilon for stability
            dot_products = cp.matmul(A, X)
            dists = 1.0 - dot_products / norms_product
        elif metric == 'dot':
            dists = -cp.matmul(A, X) # Negative dot product for minimization
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        # Handle cases where K > number of points in A
        k_actual = min(K, A.shape[0])
        if k_actual <= 0:
             return cp.array([], dtype=cp.int64), cp.array([], dtype=A.dtype)

        # topk_values, topk_indices = cp.topk(dists, k_actual, largest=False)
        # return topk_indices, topk_values
        top_indices = cp.argsort(dists)[:k_actual]
        values = A[top_indices]
        return top_indices, values

    # Time the GPU computation
    result_indices, result_values = compute()
    # Use timed_op_gpu for accuracy, but compute() itself contains the core logic
    # The timing wrappers are used *outside* these core functions in the benchmark
    return result_indices, result_values


# --- PyTorch Implementations ---

def pytorch_knn(A: torch.Tensor, X: torch.Tensor, K: int, metric: str):
    """Brute-force KNN using PyTorch."""
    def compute():
        if A.shape[0] == 0: # Handle empty A
            return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

        if metric == 'l2':
            dists = torch.sum((A - X.unsqueeze(0))**2, dim=1)
        elif metric == 'manhattan':
            dists = torch.sum(torch.abs(A - X.unsqueeze(0)), dim=1)
        elif metric == 'cosine':
            # Batched cosine distance
            A_norm = torch.norm(A, dim=1)
            X_norm = torch.norm(X)
            norms_product = A_norm * X_norm + 1e-2 # Epsilon for stability
            dot_products = torch.mv(A, X)
            dists = 1.0 - dot_products / norms_product
        elif metric == 'dot':
            dists = -torch.mv(A, X) # Negative dot product for minimization
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        # Handle cases where K > number of points in A
        k_actual = min(K, A.shape[0])
        if k_actual <= 0:
             return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

        topk_values, topk_indices = torch.topk(dists, k_actual, largest=False)
        return topk_indices, topk_values

    # Time the GPU computation
    result_indices, result_values = compute()
    # Use timed_op_gpu for accuracy, but compute() itself contains the core logic
    # The timing wrappers are used *outside* these core functions in the benchmark
    return result_indices, result_values


def pytorch_knn_cpu(A: torch.Tensor, X: torch.Tensor, K: int, metric: str):
    """Brute-force KNN using PyTorch (CPU version)."""
    A = A.cpu()
    X = X.cpu()
    def compute():
        if A.shape[0] == 0:
            return torch.tensor([], dtype=torch.long), torch.tensor([], dtype=A.dtype)

        if metric == 'l2':
            dists = torch.sum((A - X.unsqueeze(0))**2, dim=1)
        elif metric == 'manhattan':
            dists = torch.sum(torch.abs(A - X.unsqueeze(0)), dim=1)
        elif metric == 'cosine':
            A_norm = torch.norm(A, dim=1)
            X_norm = torch.norm(X)
            norms_product = A_norm * X_norm + 1e-2
            dot_products = torch.mv(A, X)
            dists = 1.0 - dot_products / norms_product
        elif metric == 'dot':
            dists = -torch.mv(A, X)
        else:
            raise ValueError(f"Unsupported metric: {metric}")

        k_actual = min(K, A.shape[0])
        if k_actual <= 0:
            return torch.tensor([], dtype=torch.long), torch.tensor([], dtype=A.dtype)

        topk_values, topk_indices = torch.topk(dists, k_actual, largest=False)
        return topk_indices, topk_values

    # Time the CPU computation
    result_indices, result_values = compute()
    return result_indices, result_values



# --- Triton Kernels ---
@triton.autotune(
    configs=[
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
    # norm_b = tl.sum(tl.load(point_ptr + tl.arange(0, D)) * tl.arange(0, D), axis=0)
    
    for d in range(0, D, TILE_D):
        cols = d + tl.arange(0, TILE_D)
        col_mask = cols < D
        
        point_tile = tl.load(point_ptr + cols, mask=col_mask, other=0.0)
        rows = tl.load(
            rows_ptr + offsets[:, None] * stride_row + cols[None, :],
            mask=mask[:, None] & col_mask[None, :],
            other=0.0
        )
        
        dot_acc += tl.suERMINOLOGYm(rows * point_tile[None, :], axis=1)
        norm_a_acc += tl.sum(rows * rows, axis=1)
        norm_b_acc += tl.sum(point_tile * point_tile, axis=0)
    
    # Compute cosine distance: 1 - (dot / (norm_a * norm_b + eps))
    norm_a = tl.sqrt(norm_a_acc)
    norm_b = tl.sqrt(norm_b_acc)
    cosine_sim = dot_acc / (norm_a * tl.sqrt(norm_b) + 1e-2)
    cosine_dist = 1.0 - cosine_sim
    
    tl.store(dist_ptr + offsets, cosine_dist, mask=mask)

@triton.autotune(
    configs=[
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
    
    # Initialize accumulator
    dist_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    
    # Process in tiles for cache optimization
    for d in range(0, D, TILE_D):
        cols = d + tl.arange(0, TILE_D)
        col_mask = cols < D
        
        # Load point tile
        point_tile = tl.load(
            point_ptr + cols,
            mask=col_mask,
            other=0.0
        )
        
        # Load rows tile
        rows = tl.load(
            rows_ptr + offsets[:, None] * stride_row + cols[None, :],
            mask=mask[:, None] & col_mask[None, :],
            other=0.0
        )
        
        # Compute partial distances
        diff = rows - point_tile[None, :]  # Broadcast point_tile to match rows shape
        dist_acc += tl.sum(diff * diff, axis=1)
    
    # Store final distances
    tl.store(dist_ptr + offsets, dist_acc, mask=mask)

def triton_knn(A: torch.Tensor, X: torch.Tensor, K: int, metric: str = 'l2', batch_size: int = 1_000_000):
    """
    Brute-force KNN using the optimized Triton kernel.
    Handles batching for large A.
    """
    N, D = A.shape
    if N == 0: # Handle empty A
        return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

    # Output tensor for distances
    distances = torch.empty(N, device='cuda', dtype=torch.float32) # Accumulate in fp32

    # Ensure contiguous tensors for optimal memory access in kernel
    # A_contig = A.contiguous()
    # X_contig = X.contiguous()

    # Select metric type constant for the kernel

    def grid(meta):
        return (triton.cdiv(min(batch_size, N), meta['BLOCK_SIZE']),)

    if metric == 'l2':
        METRIC_TYPE = 1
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
        METRIC_TYPE = 2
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
    elif metric == 'manhattan':
        METRIC_TYPE = 3
    elif metric == 'dot':
        METRIC_TYPE = 4
    else:
        raise ValueError(f"Unsupported metric: {metric}")
    
    
    torch.cuda.synchronize() # Ensure kernel finishes before topk

    # Perform Top-K on the computed distances
    k_actual = min(K, N)
    if k_actual <= 0:
         return torch.tensor([], dtype=torch.long, device=A.device), torch.tensor([], dtype=A.dtype, device=A.device)

    topk_values, topk_indices = torch.topk(distances, k_actual, largest=False)

    # Cast distances back to original dtype if needed (optional)
    # topk_values = topk_values.to(A.dtype)

    return topk_indices, topk_values


# --- Benchmarking Function ---

def benchmark(N, D, A, X, K, metrics=METRICS, dtypes=DTYPES_TO_TEST):
    print("="*20 + " Benchmarking " + "="*20)
    print(f"Dataset: N={N:,}, D={D}")
    print(f"Query: K={K}")
    print(f"Metrics: {metrics}")
    print(f"DataTypes: {list(dtypes.keys())}")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print("-" * 52)

    results = []

    for dtype_key, (torch_dtype, np_dtype) in dtypes.items():
        if np_dtype is None and dtype_key=='bf16': # Skip bf16 if numpy equivalent is hard
             print(f"\n--- Skipping {dtype_key.upper()} (NumPy conversion issues) ---")
             continue
        if torch.cuda.get_device_capability(0)[0] < 8 and dtype_key == 'bf16':
             print(f"\n--- Skipping {dtype_key.upper()} (Requires Ampere GPU Arch sm_80+) ---")
             continue
        if torch.cuda.get_device_capability(0)[0] < 7 and dtype_key == 'fp16':
             print(f"\n--- Skipping {dtype_key.upper()} (Requires Volta GPU Arch sm_70+ for good perf) ---")
             # continue # Allow running, but performance might be poor

        print(f"\n===== Testing DataType: {dtype_key.upper()} =====")

        # Generate Data
        print("Generating data...")
        try:
            # Use float32 for generation and clustering, then cast
            A_gen = torch.tensor(A, device='cpu', dtype=torch.float32)
            X_gen = torch.tensor(X, device='cpu', dtype=torch.float32)

            A = A_gen.to(torch_dtype).cuda()
            X = X_gen.to(torch_dtype).cuda()

            A_cp = cp.array(A)
            X_cp = cp.array(X)

            # A_np = A_gen.numpy().astype(np_dtype) if np_dtype else None # CPU data for sklearn/CPU Faiss
            # X_np = X_gen.numpy().astype(np_dtype) if np_dtype else None # CPU data for sklearn/CPU Faiss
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

            # --- Ground Truth (GPU Brute Force) ---
            print("Running Ground Truth (PyTorch KNN)...")
            #  try:
            # Warmup
            _, _ = pytorch_knn_cpu(A_gen, X, K, metric)
            # Timed run
            (gt_idx_th, gt_dist_th), t_pytorch_knn = timed_op_gpu(lambda: pytorch_knn_cpu(A_gen, X_gen, K, metric))
            print(f"{'PyTorch KNN (GT)':<20} | Time: {t_pytorch_knn:>8.4f}s | Indices: {gt_idx_th.shape[0]}")
            results.append({'Impl': 'PyTorch KNN (GT)', 'Metric': metric, 'DataType': dtype_key, 'Time (s)': t_pytorch_knn, 'Recall': 1.0})

            # Convert ground truth to CPU set for recall calculation
            gt_set = set(gt_idx_th.cpu().numpy()) if gt_idx_th.numel() > 0 else set()
            if not gt_set: print("Warning: Ground truth is empty!")

            #  except Exception as e:
            #      print(f"Error in PyTorch KNN ({metric}, {dtype_key}): {e}")
            #      gt_set = set() # Cannot compute recall
            #      results.append({'Impl': 'PyTorch KNN (GT)', 'Metric': metric, 'DataType': dtype_key, 'Time (s)': -1, 'Recall': -1})
            #      gc.collect()
            #      torch.cuda.empty_cache()


             # --- Framework Benchmarks ---
            frameworks = [
                # ('Sklearn KNN (CPU)', lambda: timed_op_cpu(lambda: sklearn_knn(A_np, X_np, K, metric))), # CPU
                ('Cupy KNN', lambda: timed_op_gpu(lambda: cupy_knn(A_cp, X_cp, K, metric))), # CPU ANN
                ('PyTorch KNN', lambda: timed_op_gpu(lambda: pytorch_knn(A, X, K, metric))), # GPU ANN
                ('Triton KNN', lambda: timed_op_gpu(lambda: triton_knn(A, X, K, metric, batch_size=2_000_000))), # GPU ANN
                ]


            for name, func in frameworks:
                print(f"Running {name}...")
                try:
                    # Warmup (if GPU)
                    if 'CPU' not in name:
                        _ = func()
                    # Timed run
                    (idx, dist), t = func()

                    # Validate Recall (if ground truth exists)
                    recall = -1.0
                    # if gt_set:
                    #     correct = len(set(idx.cpu().numpy()) & gt_set) if idx.numel() > 0 else 0
                    #     recall = correct / min(K, len(gt_set)) if len(gt_set)>0 else 1.0

                    if gt_set:
                        idx_np = to_numpy(idx)
                        correct = len(set(idx_np) & gt_set) if num_elements(idx) > 0 else 0
                        recall = correct / min(K, len(gt_set)) if len(gt_set) > 0 else 1.0


                    print(f"{name:<20} | Time: {t:>8.4f}s | Recall: {recall:>5.1%} | Indices: {idx.shape[0]}")
                    results.append({'Impl': name, 'Metric': metric, 'DataType': dtype_key, 'Time (s)': t, 'Recall': recall})

                except Exception as e:
                      print(f"ERROR running {name} for {metric}, {dtype_key}: {e}")
                      results.append({'Impl': name, 'Metric': metric, 'DataType': dtype_key, 'Time (s)': -1, 'Recall': -1})
                finally:
                      # Clean up GPU memory aggressively
                    #   del idx, dist
                      gc.collect()
                      torch.cuda.empty_cache()

        # Clean up large tensors after each dtype iteration
        del A, X, A_gen, X_gen
        # if A_np is not None: del A_np
        # if X_np is not None: del X_np
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "="*20 + " Benchmark Results " + "="*20)
    df_results = pd.DataFrame(results)
    
    # Format table nicely
    df_results['Time (s)'] = df_results['Time (s)'].map('{:.4f}'.format)
    df_results['Recall'] = df_results['Recall'].map('{:.1%}'.format)

    print(df_results.to_string())
    # with open('output.txt', 'a') as file:
    #     file.write(f"Parameters: N={N:,}, D={D}\n")
    #     file.write(df_results.to_string())
    #     file.write("\n\n")

    print("\nBenchmark Complete.")


def to_numpy(x):
    if hasattr(x, 'cpu') and hasattr(x, 'numpy'):  # PyTorch
        return x.cpu().numpy()
    elif hasattr(x, 'get'):  # CuPy
        return x.get()
    elif isinstance(x, np.ndarray):  # Already NumPy
        return x
    else:
        raise TypeError(f"Unsupported type: {type(x)}")

def num_elements(x):
    if hasattr(x, 'numel'):  # PyTorch
        return x.numel()
    elif hasattr(x, 'size'):  # CuPy/NumPy
        return x.size
    else:
        return len(x)


if __name__ == "__main__":
    # Adjust parameters as needed
    N, D, A, X, K = testdata_knn("")
    benchmark(
        N,       # Number of data points
        D,
        A,
        X,             # Dimension
        K,             # Number of neighbors to find
        metrics=['l2', 'cosine'], # Limit metrics for faster testing
        dtypes = {"fp32": (torch.float32, np.float32)} # Limit dtypes for faster testing
    )