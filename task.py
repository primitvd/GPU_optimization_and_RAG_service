import sklearn
import torch
import cupy as cp
import triton
import numpy as np
import time
import json

from test import testdata_kmeans, testdata_knn, testdata_ann

from cosine import distance_cosine_atomic
from l2_squared import distance_l2_atomic
from dot_product import distance_dot_atomic
from l1 import distance_manhattan_atomic
from knn_extreme import triton_knn
from ann_extreme import optimized_kmeans, triton_ann
from kmeans_extreme import triton_kmeans
# ------------------------------------------------------------------------------------------------
# Your Task 1.1 code here
# ------------------------------------------------------------------------------------------------

# You can create any kernel here
# def distance_kernel(X, Y, D):
#     pass


# X and Y are torch tensors
def distance_cosine(X, Y):
    result_atomic = distance_cosine_atomic(X, Y)
    print(result_atomic)

def distance_l2(X, Y):
    result_atomic, _, _ = distance_l2_atomic(X, Y)
    print(result_atomic)

def distance_dot(X, Y):
    result_atomic = distance_dot_atomic(X, Y)
    print(result_atomic)

def distance_manhattan(X, Y):
    result_atomic,_,_ = distance_manhattan_atomic(X, Y)
    print(result_atomic)

# ------------------------------------------------------------------------------------------------

def our_knn(N, D, A, X, K):

    start_timer = time.time()
    A = torch.tensor(A, device="cuda", dtype=torch.float32)
    X = torch.tensor(X, device="cuda", dtype=torch.float32)

    indices, values = triton_knn(A, X, K)
    print(start_timer-time.time())
    return indices

def our_kmeans(N, D, A, K):

    indices, values, _ = triton_kmeans(A, K, N, D)
    return indices
    pass

def our_ann(N, D, A, X, K):
    

    kmeans_batch_size = min(10_000, N // 100)
    kmeans_max_iter = 50 if N > 1_000_000 else 10

    start_time = time.time()
    

    A = torch.tensor(A, device="cuda", dtype=torch.float32)
    X = torch.tensor(X, device="cuda", dtype=torch.float32)

    centroids, labels = optimized_kmeans(
        A,
        n_clusters=16,
        batch_size=kmeans_batch_size,
        max_iter=kmeans_max_iter,
        device=A.device,
        metric="l2"
    )
    centroids = centroids.to(torch.float32)
    labels = labels.to(torch.int32)

    indices, values = triton_ann(A, X, K, centroids, labels)
    print(time.time() - start_time)
    return indices

    pass



def test_kmeans():
    N, D, A, K = testdata_kmeans("")
    kmeans_result = our_kmeans(N, D, A, K)
    print(kmeans_result)

def test_knn():
    N, D, A, X, K = testdata_knn("")
    knn_result = our_knn(N, D, A, X, K)
    print(knn_result)
    
def test_ann():
    N, D, A, X, K = testdata_ann("")
    ann_result = our_ann(N, D, A, X, K)
    print(ann_result)
    

if __name__ == "__main__":
    test_knn()
    # X = torch.randn(100000, device='cuda', dtype=torch.float32)
    # Y = torch.randn(100000, device='cuda', dtype=torch.float32)
    
    # distance_cosine(X, Y)
    # distance_l2(X, Y)
    # distance_dot(X, Y)
    # distance_manhattan(X, Y)

