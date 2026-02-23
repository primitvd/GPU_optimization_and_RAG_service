# Task 1

## Part 1: KNN

### Part 1.1: Distance Functions
#### Overview
This directory contains optimized implementations of various distance metrics (L2, Cosine, Dot Product, Manhattan) using different computation frameworks (Triton, PyTorch, CuPy).

#### Files:
1. `l2_squared.py` - Squared Euclidean distance implementations
2. `cosine.py` - Cosine distance implementations  
3. `dot_product.py` - Dot product distance implementations
4. `l1.py` - Manhattan distance implementations

#### Key Features:
- Atomic and hierarchical reduction implementations in Triton
- CPU (NumPy), GPU (CuPy), and PyTorch baselines
- Automatic performance benchmarking
- Support for very large vectors through chunked processing

#### Usage:
Each file can be run directly to benchmark performance:
```bash
python l2_squared.py
python cosine.py
python dot_product.py
python l1.py
```

#### Usage Notes

The dimensions for the vectors are hardcoded in l1.py and l2_squared.py. To change it modify the size variable in thosoe files.

#### Implementation Notes:
- Triton kernels are optimized for large vectors
- Supports both atomic-add and multi-level reduction approaches for cupy and pytorch
- Includes numerical stability checks
- Benchmarks compare against cpu references

---

### Part 1.2: Top-K with GPU

#### Overview
`knn_extreme.py` contains highly optimized k-nearest neighbors implementations using multiple frameworks.

#### Key Features:
- Triton-optimized brute-force KNN
- Supports metrics: L2, Cosine, Manhattan, Dot Product
- Batch processing for large datasets
- Automatic dtype selection (fp32/fp16)
- Comprehensive benchmarking

#### Usage:
```python
from knn_extreme import triton_knn

# Example usage
indices, distances = triton_knn(A, X, K=100, metric='l2')
```

#### Benchmarking:
Run comprehensive benchmarks:
```bash
python knn_extreme.py
```

#### Performance Notes:
- Triton implementation is faster than PyTorch for large datasets
- Supports batch processing to handle GPU memory limits
- Auto-tuned kernel configurations for different input sizes

---

### README for K-Means Implementation

#### Overview
`kmeans_extreme.py` contains GPU-accelerated K-Means clustering implementations.

#### Key Features:
- Triton-optimized K-Means
- k-means++ initialization
- Supports large datasets through batch processing
- Comparison with sklearn, PyTorch, and CuPy implementations

#### Usage:
```python
from kmeans_extreme import triton_kmeans

# Run clustering
labels, centroids, time = triton_kmeans(X, K=256, N=1_000_000, D=128)
```

#### Benchmarking:
```bash
python kmeans_extreme.py
```

#### Performance Notes:
- Typically 2-3x faster than sklearn for large datasets
- Handles high-dimensional data efficiently
- Includes convergence checks and handling

---

### README for ANN Implementation

#### Overview
`ann_extreme.py` implements Approximate Nearest Neighbors search using cluster-based pruning.

#### Key Features:
- Combines K-Means clustering with KNN
- Multiple backend options (Triton, PyTorch, CuPy)
- Supports L2 and Cosine metrics
- Recall boosting for high dimensions
- Comprehensive benchmarking

#### Usage:
```python
from ann_extreme import triton_ann

# First perform clustering
centroids, labels = optimized_kmeans(A, n_clusters=16)

# Then run ANN search
indices, distances = triton_ann(A, X, K=10, centroids=centroids, labels=labels)
```

#### Benchmarking:
```bash
python ann_extreme.py
```

#### Performance Notes:
- Faster than exact KNN for large datasets
- Configurable number of clusters to search (default number of clusters guarantee 70%)
- Automatic dtype and batch size management

---

### README for Main Task Implementation

#### Overview
`task.py` provides the main interface for distance computations and algorithms.

#### Key Functions:
1. Distance Metrics:
   - `distance_l2()` - Squared Euclidean distance
   - `distance_cosine()` - Cosine distance
   - `distance_dot()` - Dot product distance
   - `distance_manhattan()` - Manhattan distance

2. Algorithms:
   - `our_knn()` - K-Nearest Neighbors
   - `our_kmeans()` - K-Means clustering  
   - `our_ann()` - Approximate Nearest Neighbors

#### Usage:
```python
from task import distance_l2, our_knn

# Compute distances
distance = distance_l2(X, Y)

# Run KNN
indices = our_knn(N, D, A, X, K)
```

#### Testing:
Run test cases:
```bash
python task.py
```

---

### General Project README

#### GPU-Accelerated Similarity Search

This project provides highly optimized implementations of:
- Distance metrics (L2, Cosine, Dot, Manhattan)
- K-Nearest Neighbors (KNN)
- K-Means Clustering  
- Approximate Nearest Neighbors (ANN)

#### Key Features:
- Triton-optimized GPU kernels
- Multi-GPU and large dataset support
- Comprehensive benchmarking
- Python API with PyTorch compatibility

#### Requirements:
- NVIDIA RTX A600 GPU with CUDA
###################################################################
- Linux
- Python 3.8+
- PyTorch, Triton, CuPy, Numpy, sklearn

#### Installation:
<!-- ```bash
pip install -r requirements.txt
``` -->

#### Performance:
- Faster than CPU implementations
- Could be scaled to billions of vectors with minor tweaking in code determining input
- Automatic memory management


#Task 2

# RAG Service
This project implements a Retrieval-Augmented Generation (RAG) service with optimizations for handling concurrent requests and improving system performance. The implementation is part of the Machine Learning Systems (MLS) course task focused on model serving systems.

## Overview
The RAG system retrieves relevant documents based on a query embedding and uses a language model to generate responses incorporating the retrieved context. This implementation focuses on optimizing the serving infrastructure through request queues, batch processing, and load balancing.

This project implements a Retrieval-Augmented Generation (RAG) service with a load balancer (optional) to distribute requests across multiple backend servers. The system includes:

- Multiple RAG server instances
- A load balancer to distribute requests
- Performance testing scripts
- Different implementation approaches (baseline, request queue, and batched processing)

## Components

### 1. Core RAG Implementations
- `serving_rag_baseline.py`: Basic synchronous RAG implementation.
- `serving_rag_request_queue.py`: RAG with request queue processing.
- `serving_rag_batch.py`: RAG with batched request processing.

### 2. Load Balancing (Optional)
- `load_balancer.py`: Round-robin load balancer with health checking.
- `rag_server.py`: Configurable RAG server implementation

### 3. Testing and Measurement
- `test_script.py`: Comprehensive test script with multiple concurrency levels.
- `test_script_LB.py`: Test script optimized for load balancer testing

## Setup Instructions

1. Install dependencies:
```bash
pip install fastapi uvicorn httpx transformers torch numpy matplotlib requests
```

2. Running the Basic Service - start a single RAG server:
```bash
python serving_rag_baseline.py
```

3. Running with Request Queue - start a RAG server with queue optimization:
```bash
python serving_rag_request_queue.py
```

4. Running with Batch Processing - start a RAG server with batch processing:
```bash
python serving_rag_batch.py
```


5. Running with Load Balancer (Optional)
- Start the load balancer:
```bash
python load_balancer.py
```

- Then start multiple RAG servers on different ports:
```bash
python rag_server.py --port 8001
python rag_server.py --port 8002
python rag_server.py --port 8003
```

## Performance Testing
### Testing Basic Performance:
- Test the basic implemenation:
```bash
python test_script.py --url http://localhost:8000 --requests 50 --concurrency "1,5,10,20,50" --output "baseline_results"
```

### Testing Optimized Implementations:
- Test the request queue implementation:
```bash
python test_script.py --url http://localhost:8000 --requests 50 --concurrency "1,5,10,20,50" --output "queue_results" --optimized
```

- Test the BatchQueue implementation:
```bash
python test_script.py --url http://localhost:8000 --requests 50 --concurrency "1,5,10,20,50" --output "queue_results" --optimized
```

### Load Balancer Testing:
```bash
python test_script_LB.py --url http://localhost:8000 --requests 100 --concurrency "1,5,10,20" --output "lb_results"
```

## Test Parameters:
`--url`: Service endpoint URL
`--requests`: Total number of requests to send
`--concurrency`: Comma-separated list of concurrency levels to test
`--timeout`: Request timeout in seconds (default: 60)
`--optimized`: Flag to indicate testing optimized implementation
`--output`: Base name for output files (JSON and PNG



## Recommended Test Scenarios:

### For Baseline Implementation
```bash
# Basic load test
python test_script.py --url http://localhost:8000 --requests 20 --concurrency "1,2,5"

# Scaling test
python test_script.py --url http://localhost:8000 --requests 40 --concurrency "1,5,10,20,40,80" --output "baseline_scaling"
```

### For Baseline Implementation
```bash
# Medium load test
python test_script.py --url http://localhost:8000 --requests 50 --concurrency "5,10,20" --timeout 90 --optimized --output "queue_medium_load"

# High concurrency test
python test_script.py --url http://localhost:8000 --requests 30 --concurrency "10,25,50,100" --timeout 120 --optimized --output "queue_high_concurrency"
```

### For Baseline Implementation
```bash
# Heavy load test
python test_script.py --url http://localhost:8000 --requests 100 --concurrency "20,50,100" --timeout 180 --optimized --output "batch_heavy_load"

# Batch size impact test
python test_script.py --url http://localhost:8000 --requests 50 --concurrency "8,16,32" --timeout 120 --optimized --output "batch_size_impact"
```


## Key Features

- **Batched Processing**: Processes requests in batches for efficiency
- **Health Checking**: Load balancer monitors server health
- **Persistent Results**: Results are saved to JSON files
- **Performance Metrics**: Test scripts measure throughput, latency, and success rates
- **Visualization**: Generates performance graphs

## Configuration Options

### Load Balancer
- Configure server URLs in `rag_servers` dictionary
- Health check interval (default: 10 seconds)

### RAG Servers
- Batch size (`MAX_BATCH_SIZE`)
- Maximum waiting time (`MAX_WAITING_TIME`)
- Server port (`--port` argument)

### Testing
- Number of requests (`--requests`)
- Concurrency levels (`--concurrency`)
- Timeout settings (`--timeout`)

## Performance Considerations

- The system is designed to handle concurrent requests efficiently
- Batching improves throughput by processing multiple requests together
- The load balancer helps distribute load across multiple servers
- Test scripts help identify optimal concurrency levels

## Monitoring

- Load balancer health endpoint: `GET /health`
- Individual server health endpoints: `GET /health`
- Results are saved to PNG and JSON files for analysis

## Notes

- The system uses simple in-memory documents for demonstration
- For production use, consider:
  - More sophisticated document storage
  - Proper error handling and logging
  - Security measures
  - Scaling considerations
