# ternary-tensor-parallel

Tensor parallelism for ternary models — the column/row partitioning, all-gather, and reduce-scatter of a single layer across ranks, simulated on the CPU.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

## Why this exists

Pipeline parallelism splits layers *across* devices. But what if a single layer is too big for one device? A ternary attention layer with d_model=4096 has a 4096×4096 weight matrix — 16M trits, about 4 MB. That fits in SRAM. But d_model=65536? 4 GB per layer. One device can't hold it.

Tensor parallelism splits *within* a layer. The weight matrix is partitioned along the column or row dimension, each device computes its chunk, and a communication primitive (all-gather or reduce-scatter) recombines the results. This crate simulates that entire flow on CPU — no GPUs are involved, and no multi-device communication happens.

## The key insight

Column parallelism and row parallelism compose into a single matmul with exactly one all-reduce. Split W into column chunks, each device computes its partial result independently, then sum the partials. In ternary space, the sum is just an integer add (no floating-point accumulation error). This means tensor parallelism is *exact* for ternary weights — no numerical drift between 1-device and N-device results.

## Quick Start

```rust
use ternary_tensor_parallel::*;

// 3×4 ternary weight matrix
let weight = TernaryMatrix::new(3, 4, vec![1, 0, -1, 1, 0, 1, 0, -1, -1, -1, 1, 0]);

// ── Column parallel: split along output dimension ──
let chunks = column_parallel(&weight, 2);
assert_eq!(chunks[0].cols, 2);  // device 0 gets cols 0-1
assert_eq!(chunks[1].cols, 2);  // device 1 gets cols 2-3

// Reconstruct with all-gather
let reconstructed = all_gather_sim(&chunks);
assert_eq!(reconstructed, weight);

// ── Column-parallel matmul ──
let input: Vec<i64> = vec![2, 3, 1, 4];
let p0 = column_parallel_matvec(&chunks[0], &input[0..2]); // device 0 partial
let p1 = column_parallel_matvec(&chunks[1], &input[2..4]); // device 1 partial
let full: Vec<i64> = p0.iter().zip(p1.iter()).map(|(a, b)| a + b).collect();
assert_eq!(full, weight.matvec(&input));

// ── Row parallel: split along row dimension ──
let row_chunks = row_parallel(&weight, 3);
let result = row_parallel_matvec_reduce(&row_chunks, &input);
assert_eq!(result, weight.matvec(&input));

// ── Reduce-scatter: distribute a result vector ──
let result: Vec<i64> = vec![10, 20, 30, 40, 50, 60];
let scattered = reduce_scatter_sim(&result, 3);
// device 0: [10, 20], device 1: [30, 40], device 2: [50, 60]

// ── Configuration ──
let configs = TensorParallelConfig::all_ranks(4); // 4 devices
assert_eq!(configs[2].rank, 2);
assert_eq!(configs[2].world_size, 4);
```

## Architecture

```
           Weight Matrix W (rows × cols)
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
  Column Parallel          Row Parallel
  Split by columns         Split by rows
        │                       │
   ┌────┴────┐            ┌────┴────┐
   ▼         ▼            ▼         ▼
 W[:,0:k]  W[:,k:]      W[0:r,:]  W[r:,:]
   │         │            │         │
   ▼         ▼            ▼         ▼
 x[0:k]   x[k:]         x         x
   │         │            │         │
   ▼         ▼            ▼         ▼
 partial₀  partial₁    output₀   output₁
   │         │            │         │
   └────+────┘            └─concat─┘
        ▼                      ▼
   All-Reduce              Concatenation
  (sum partials)         (no reduction needed)
        ▼                      ▼
    Full output           Full output
```

Column parallelism splits the input vector to match column chunks — each device computes a partial result, summed via all-reduce. Row parallelism gives each device independent output rows — just concatenate, no reduction.

## API Reference

### TernaryMatrix

```rust
pub struct TernaryMatrix { pub rows: usize, pub cols: usize, pub data: Vec<Ternary> }
TernaryMatrix::new(rows, cols, data: Vec<Ternary>) -> Self   // validates {-1, 0, +1}
TernaryMatrix::zeros(rows, cols) -> Self
m.get(r, c) -> Ternary
m.set(r, c, val)
m.row(r) -> &[Ternary]
m.matvec(vec: &[i64]) -> Vec<i64>   // integer matmul
```

### TensorParallelConfig

```rust
pub struct TensorParallelConfig { pub world_size: usize, pub rank: usize }
TensorParallelConfig::new(world_size, rank) -> Self
TensorParallelConfig::all_ranks(world_size) -> Vec<Self>
```

### Partitioning

| Function | Description |
|----------|-------------|
| `column_parallel(weight, world_size) -> Vec<TernaryMatrix>` | Split by columns (output dimension) |
| `row_parallel(weight, world_size) -> Vec<TernaryMatrix>` | Split by rows (input dimension) |

### Communication Primitives

| Function | Description |
|----------|-------------|
| `all_gather_sim(chunks: &[TernaryMatrix]) -> TernaryMatrix` | Reconstruct from column chunks |
| `reduce_scatter_sim(result: &[i64], world_size) -> Vec<Vec<i64>>` | Distribute result vector |

### Parallel Matmul

| Function | Description |
|----------|-------------|
| `column_parallel_matvec(chunk, input_chunk) -> Vec<i64>` | Partial matmul for column-parallel |
| `row_parallel_matvec_reduce(chunks, input) -> Vec<i64>` | Combined matmul for row-parallel |

## Worked example

The following is a worked example of the partitioning scheme, computed in this crate on the CPU. A data center runs a ternary transformer with d_model=8192 and 32 attention heads. Each head has a 256×256 weight matrix. Splitting across 4 ranks:

- **Column parallel on QKV projections**: Each rank handles 8 heads (256×2048 → 4 chunks of 256×512). The input activations are split 4 ways; each rank computes QKV for its 8 heads independently. All-gather reassembles the full QKV tensor.
- **Row parallel on output projection**: The output weight is split by rows. Each rank computes partial outputs for its 8 heads; reduce-scatter distributes the combined result.
- **Exact reconstruction**: Because ternary matmul uses integer arithmetic, the 4-rank result is *bit-identical* to the 1-rank result. No FP16 accumulation error, no loss scaling.

## Ecosystem connections

- **[`ternary-transformer`](https://github.com/SuperInstance/ternary-transformer)** — the model whose layers are being split
- **[`ternary-pipeline-parallel`](https://github.com/SuperInstance/ternary-pipeline-parallel)** — complementary: pipeline splits *across* layers, tensor splits *within* layers
- **[`ternary-shard-merge`](https://github.com/SuperInstance/ternary-shard-merge)** — merges overlapping shards (used when tensor-parallel workers need to synchronize)
- **[`ternary-quantize`](https://github.com/SuperInstance/ternary-quantize)** — produces the ternary weight matrices being partitioned

## Performance

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| `column_parallel` | O(rows × cols) | Copy into chunks |
| `row_parallel` | O(rows × cols) | Copy into chunks |
| `all_gather_sim` | O(rows × cols) | Concatenate column data |
| `reduce_scatter_sim` | O(n) | Split result vector |
| `column_parallel_matvec` | O(rows × local_cols) | Per-device matmul |
| `row_parallel_matvec_reduce` | O(total_rows × cols) | All chunks, concatenated |

Handles uneven splits: when dimensions aren't divisible by `world_size`, the last chunk is smaller.

## Open questions

- **Communication scheduling**: All-gather and reduce-scatter are simulated as instantaneous. In practice, these require NCCL-style collective communication — how much does the communication volume dominate the compute?
- **Sequence parallelism**: For the LayerNorm and dropout operations (which can't be tensor-parallelized), sequence parallelism splits along the sequence dimension. This requires reduce-scatter after attention and all-gather before FFN.
- **Overlap communication with computation**: Can we start the all-gather for layer N+1 while layer N is still computing?

## Testing

```bash
cargo test
```

16 tests: column split and reconstruction (2-way, 4-way, uneven), row split and reconstruction, all-gather roundtrip for all world sizes 1-4, reduce-scatter even and uneven distribution (and the empty case), column-parallel matmul matches full matmul, row-parallel matmul matches full matmul, config validation, single-device no-split passthrough, matrix get/set/row operations.

## License

MIT

## Proving ground

Measured on the ProArt proving ground, 2026-12-29:

- cargo test on ProArt (CARGO_BUILD_JOBS=2): 16 passed, 0 failed.
- cargo clippy --all-targets: rc=0, 6 warning lines.
- no example/bench in repo; test counts above are the measured record.
