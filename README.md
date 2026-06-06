# ternary-tensor-parallel

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Tensor parallelism for ternary models — split single layers across devices with column/row partitioning, all-gather, and reduce-scatter communication primitives.

## Overview

Tensor parallelism partitions individual weight matrices across multiple devices. Unlike pipeline parallelism (which splits layers), tensor parallelism splits *within* a layer — enabling parallelism even for models too large to fit on a single device.

`ternary-tensor-parallel` provides CPU-side simulation of:

- **Column-parallel partitioning** — split weight matrix along the output dimension
- **Row-parallel partitioning** — split weight matrix along the input dimension
- **All-gather** — reconstruct full matrices from distributed chunks
- **Reduce-scatter** — distribute partial results across devices
- **Parallel matmul** — column-parallel and row-parallel matrix-vector multiplication

All operations work with ternary weights {-1, 0, +1} and are pure Rust with zero dependencies.

## Installation

```toml
[dependencies]
ternary-tensor-parallel = { git = "https://github.com/SuperInstance/ternary-tensor-parallel" }
```

## Quick Start

```rust
use ternary_tensor_parallel::*;

// Create a 3×4 ternary weight matrix
let weight = TernaryMatrix::new(
    3, 4,
    vec![1, 0, -1, 1,  0, 1, 0, -1,  -1, -1, 1, 0],
);

// Column-parallel split across 2 devices
let chunks = column_parallel(&weight, 2);
assert_eq!(chunks.len(), 2);
assert_eq!(chunks[0].cols, 2);  // first device gets cols 0-1
assert_eq!(chunks[1].cols, 2);  // second device gets cols 2-3

// Reconstruct with all-gather
let reconstructed = all_gather_sim(&chunks);
assert_eq!(reconstructed, weight);
```

## Column Parallelism

Split along the **column (output) dimension**. Each device computes a partial result using its column chunk and the corresponding input chunk. The partial results are summed to get the full output.

```
Original:          Column-parallel (2 devices):
[1  0 -1  1]      Device 0: [1  0]    Device 1: [-1  1]
[0  1  0 -1]  →   Device 0: [0  1]    Device 1: [ 0 -1]
[-1 -1 1  0]      Device 0: [-1 -1]   Device 1: [ 1  0]
```

```rust
let chunks = column_parallel(&weight, 2);
let input: Vec<i64> = vec![2, 3, 1, 4];

// Each device computes partial result
let p0 = column_parallel_matvec(&chunks[0], &input[0..2]);
let p1 = column_parallel_matvec(&chunks[1], &input[2..4]);

// Sum partial results
let full: Vec<i64> = p0.iter().zip(p1.iter()).map(|(a, b)| a + b).collect();
assert_eq!(full, weight.matvec(&input));
```

## Row Parallelism

Split along the **row dimension**. Each device computes independent output rows. Results are simply concatenated (no reduction needed).

```
Original:          Row-parallel (3 devices):
[1  0 -1  1]      Device 0: [1  0 -1  1]
[0  1  0 -1]  →   Device 1: [0  1  0 -1]
[-1 -1 1  0]      Device 2: [-1 -1 1  0]
```

```rust
let chunks = row_parallel(&weight, 3);
let result = row_parallel_matvec_reduce(&chunks, &input);
assert_eq!(result, weight.matvec(&input));
```

## Communication Primitives

### All-Gather

Reconstruct a full matrix from distributed column chunks:

```rust
let chunks = column_parallel(&weight, world_size);
let full = all_gather_sim(&chunks);
assert_eq!(full, weight);
```

### Reduce-Scatter

Distribute a result vector across devices:

```rust
let result: Vec<i64> = vec![10, 20, 30, 40, 50, 60];
let scattered = reduce_scatter_sim(&result, 3);
// Device 0: [10, 20], Device 1: [30, 40], Device 2: [50, 60]
```

## API Reference

### `TernaryMatrix`

A 2D weight matrix stored in row-major order.

| Method | Description |
|--------|-------------|
| `new(rows, cols, data)` | Create from flat data (validated) |
| `zeros(rows, cols)` | Create zero matrix |
| `get(r, c)` / `set(r, c, val)` | Element access |
| `row(r)` | Get row as a slice |
| `matvec(vec)` | Matrix-vector multiplication |

### `TensorParallelConfig`

Configuration for a single device in the tensor-parallel group.

| Method | Description |
|--------|-------------|
| `new(world_size, rank)` | Create config with validation |
| `all_ranks(world_size)` | Generate configs for all ranks |

### Functions

| Function | Description |
|----------|-------------|
| `column_parallel(weight, world_size)` | Split weight by columns |
| `row_parallel(weight, world_size)` | Split weight by rows |
| `all_gather_sim(chunks)` | Reconstruct from column chunks |
| `reduce_scatter_sim(result, world_size)` | Distribute result vector |
| `column_parallel_matvec(chunk, input)` | Partial matmul for column-parallel |
| `row_parallel_matvec_reduce(chunks, input)` | Combined matmul for row-parallel |

## Design Notes

- **Ternary weights**: All values validated to be {-1, 0, +1}
- **Even and uneven splits**: Handles cases where dimensions aren't evenly divisible by `world_size` (last chunk may be smaller)
- **Integer arithmetic**: Matrix-vector multiplication uses `i64` to avoid floating-point issues
- **Zero dependencies**: Pure Rust, no external crates
- **CPU simulation**: No actual multi-device communication — designed for testing, research, and prototyping

## Use Cases

- Prototyping tensor-parallel layouts before deploying to multi-GPU hardware
- Verifying that column/row splits reconstruct correctly
- Testing communication pattern implementations
- Educational tool for understanding tensor parallelism

## License

MIT
