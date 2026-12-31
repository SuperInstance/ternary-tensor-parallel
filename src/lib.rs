//! # ternary-tensor-parallel
//!
//! Tensor parallelism for ternary models — the partitioning of a single layer
//! across ranks.
//!
//! In tensor parallelism, individual weight matrices are partitioned across
//! ranks. Column parallelism splits along the output dimension; row
//! parallelism splits along the input dimension. Communication primitives
//! (`all_gather`, `reduce_scatter`) recombine or distribute results.
//!
//! This is a CPU-side simulation with no actual multi-device communication:
//! the "ranks" are slices of one in-process matrix, and the collectives are
//! plain array operations.

/// A ternary weight value: -1, 0, or +1.
pub type Ternary = i8;

/// Configuration for tensor parallelism.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorParallelConfig {
    /// Number of devices (tensor parallel degree).
    pub world_size: usize,
    /// Device rank (0-based).
    pub rank: usize,
}

impl TensorParallelConfig {
    pub fn new(world_size: usize, rank: usize) -> Self {
        assert!(world_size > 0, "world_size must be > 0");
        assert!(rank < world_size, "rank ({rank}) must be < world_size ({world_size})");
        Self { world_size, rank }
    }

    /// Generate configs for all ranks.
    pub fn all_ranks(world_size: usize) -> Vec<Self> {
        (0..world_size).map(|rank| Self::new(world_size, rank)).collect()
    }
}

/// A 2D weight matrix of ternary values stored in row-major order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TernaryMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Ternary>,
}

impl TernaryMatrix {
    /// Create a new matrix. Data length must equal rows × cols.
    pub fn new(rows: usize, cols: usize, data: Vec<Ternary>) -> Self {
        assert_eq!(data.len(), rows * cols, "Data length must be rows × cols");
        for &v in &data {
            assert!(v == -1 || v == 0 || v == 1, "Invalid ternary value: {v}");
        }
        Self { rows, cols, data }
    }

    /// Create a zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0; rows * cols] }
    }

    /// Get element at (r, c).
    pub fn get(&self, r: usize, c: usize) -> Ternary {
        self.data[r * self.cols + c]
    }

    /// Set element at (r, c).
    pub fn set(&mut self, r: usize, c: usize, val: Ternary) {
        self.data[r * self.cols + c] = val;
    }

    /// Get row as a slice.
    pub fn row(&self, r: usize) -> &[Ternary] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Matrix-vector multiplication with ternary weights and integer inputs.
    pub fn matvec(&self, vec: &[i64]) -> Vec<i64> {
        assert_eq!(vec.len(), self.cols);
        let mut result = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut sum = 0i64;
            for c in 0..self.cols {
                sum += self.get(r, c) as i64 * vec[c];
            }
            result.push(sum);
        }
        result
    }
}

/// Column-parallel split: divide the weight matrix into `world_size` chunks
/// along the column dimension.
///
/// Each device gets `ceil(cols / world_size)` columns (the last chunk may be
/// smaller). The input vector is similarly split.
///
/// Returns chunks in rank order.
pub fn column_parallel(weight: &TernaryMatrix, world_size: usize) -> Vec<TernaryMatrix> {
    assert!(world_size > 0, "world_size must be > 0");
    assert!(
        world_size <= weight.cols,
        "world_size ({world_size}) > cols ({})",
        weight.cols
    );

    let chunk_size = (weight.cols + world_size - 1) / world_size;
    let mut chunks = Vec::with_capacity(world_size);

    for rank in 0..world_size {
        let col_start = rank * chunk_size;
        let col_end = (col_start + chunk_size).min(weight.cols);
        let local_cols = col_end - col_start;

        let mut data = Vec::with_capacity(weight.rows * local_cols);
        for r in 0..weight.rows {
            for c in col_start..col_end {
                data.push(weight.get(r, c));
            }
        }
        chunks.push(TernaryMatrix::new(weight.rows, local_cols, data));
    }

    chunks
}

/// Row-parallel split: divide the weight matrix into `world_size` chunks
/// along the row dimension.
///
/// Each device gets `ceil(rows / world_size)` rows (the last chunk may be
/// smaller).
///
/// Returns chunks in rank order.
pub fn row_parallel(weight: &TernaryMatrix, world_size: usize) -> Vec<TernaryMatrix> {
    assert!(world_size > 0, "world_size must be > 0");
    assert!(
        world_size <= weight.rows,
        "world_size ({world_size}) > rows ({})",
        weight.rows
    );

    let chunk_size = (weight.rows + world_size - 1) / world_size;
    let mut chunks = Vec::with_capacity(world_size);

    for rank in 0..world_size {
        let row_start = rank * chunk_size;
        let row_end = (row_start + chunk_size).min(weight.rows);
        let local_rows = row_end - row_start;

        let mut data = Vec::with_capacity(local_rows * weight.cols);
        for r in row_start..row_end {
            for c in 0..weight.cols {
                data.push(weight.get(r, c));
            }
        }
        chunks.push(TernaryMatrix::new(local_rows, weight.cols, data));
    }

    chunks
}

/// Simulate all-gather: concatenate column-parallel chunks to reconstruct
/// the full output.
///
/// Given chunks from `column_parallel`, this concatenates the column data
/// for each row to reconstruct the original matrix.
pub fn all_gather_sim(chunks: &[TernaryMatrix]) -> TernaryMatrix {
    assert!(!chunks.is_empty(), "Cannot all-gather empty chunks");

    let rows = chunks[0].rows;
    for chunk in chunks {
        assert_eq!(chunk.rows, rows, "All chunks must have same row count");
    }

    let total_cols: usize = chunks.iter().map(|c| c.cols).sum();

    let mut data = Vec::with_capacity(rows * total_cols);
    for r in 0..rows {
        for chunk in chunks {
            let row_start = r * chunk.cols;
            let row_end = row_start + chunk.cols;
            data.extend_from_slice(&chunk.data[row_start..row_end]);
        }
    }

    TernaryMatrix::new(rows, total_cols, data)
}

/// Simulate reduce-scatter: distribute partial result vectors across devices.
///
/// Given a full result vector and `world_size`, splits the vector into
/// `world_size` equal chunks (last may be smaller). Each device would receive
/// one chunk after a reduce-scatter operation.
pub fn reduce_scatter_sim(result: &[i64], world_size: usize) -> Vec<Vec<i64>> {
    assert!(world_size > 0);
    if result.is_empty() {
        return vec![Vec::new(); world_size];
    }

    let chunk_size = (result.len() + world_size - 1) / world_size;
    let mut chunks = Vec::with_capacity(world_size);

    for rank in 0..world_size {
        let start = rank * chunk_size;
        let end = (start + chunk_size).min(result.len());
        chunks.push(result[start..end].to_vec());
    }

    chunks
}

/// Compute partial matrix-vector product for column-parallel (device operates
/// on its column chunk with the corresponding input chunk).
pub fn column_parallel_matvec(weight_chunk: &TernaryMatrix, input_chunk: &[i64]) -> Vec<i64> {
    assert_eq!(input_chunk.len(), weight_chunk.cols);
    weight_chunk.matvec(input_chunk)
}

/// Compute partial matrix-vector product for row-parallel and sum
/// (simulates all-reduce across row devices).
pub fn row_parallel_matvec_reduce(weight_chunks: &[TernaryMatrix], input: &[i64]) -> Vec<i64> {
    if weight_chunks.is_empty() {
        return Vec::new();
    }

    let cols = weight_chunks[0].cols;
    assert_eq!(input.len(), cols);
    let output_rows: usize = weight_chunks.iter().map(|c| c.rows).sum();

    let mut result = vec![0i64; output_rows];
    let mut offset = 0;
    for chunk in weight_chunks {
        let partial = chunk.matvec(input);
        for (i, v) in partial.iter().enumerate() {
            result[offset + i] += *v;
        }
        offset += chunk.rows;
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_matrix() -> TernaryMatrix {
        // 3×4 matrix:
        // [ 1,  0, -1,  1]
        // [ 0,  1,  0, -1]
        // [-1, -1,  1,  0]
        TernaryMatrix::new(
            3,
            4,
            vec![1, 0, -1, 1, 0, 1, 0, -1, -1, -1, 1, 0],
        )
    }

    #[test]
    fn test_column_split_reconstructs() {
        let m = sample_matrix();
        let chunks = column_parallel(&m, 2);
        assert_eq!(chunks.len(), 2);

        // First chunk: cols 0-1, second: cols 2-3
        assert_eq!(chunks[0].cols, 2);
        assert_eq!(chunks[1].cols, 2);

        let reconstructed = all_gather_sim(&chunks);
        assert_eq!(reconstructed, m);
    }

    #[test]
    fn test_column_split_4_way() {
        let m = sample_matrix(); // 3×4
        let chunks = column_parallel(&m, 4);
        assert_eq!(chunks.len(), 4);
        // Each gets 1 column
        assert_eq!(chunks[0].cols, 1);
        assert_eq!(chunks[3].cols, 1);

        let reconstructed = all_gather_sim(&chunks);
        assert_eq!(reconstructed, m);
    }

    #[test]
    fn test_column_split_uneven() {
        // 3×5 matrix
        let m = TernaryMatrix::new(2, 5, vec![1, 0, -1, 1, 0, -1, 1, 0, 0, 1]);
        let chunks = column_parallel(&m, 3);
        assert_eq!(chunks.len(), 3);

        // chunk_size = ceil(5/3) = 2
        assert_eq!(chunks[0].cols, 2); // cols 0-1
        assert_eq!(chunks[1].cols, 2); // cols 2-3
        assert_eq!(chunks[2].cols, 1); // col 4

        let reconstructed = all_gather_sim(&chunks);
        assert_eq!(reconstructed, m);
    }

    #[test]
    fn test_row_split_reconstructs() {
        let m = sample_matrix(); // 3×4
        let chunks = row_parallel(&m, 3);
        assert_eq!(chunks.len(), 3);

        assert_eq!(chunks[0].rows, 1); // row 0
        assert_eq!(chunks[1].rows, 1); // row 1
        assert_eq!(chunks[2].rows, 1); // row 2

        // Reconstruct by concatenating rows
        let mut data = Vec::new();
        for chunk in &chunks {
            data.extend_from_slice(&chunk.data);
        }
        let reconstructed = TernaryMatrix::new(3, 4, data);
        assert_eq!(reconstructed, m);
    }

    #[test]
    fn test_row_split_uneven() {
        // 5×2 matrix
        let m = TernaryMatrix::new(5, 2, vec![1, 0, -1, 1, 0, 0, 1, -1, -1, 1]);
        let chunks = row_parallel(&m, 3);
        assert_eq!(chunks.len(), 3);

        // chunk_size = ceil(5/3) = 2
        assert_eq!(chunks[0].rows, 2); // rows 0-1
        assert_eq!(chunks[1].rows, 2); // rows 2-3
        assert_eq!(chunks[2].rows, 1); // row 4

        let mut data = Vec::new();
        for chunk in &chunks {
            data.extend_from_slice(&chunk.data);
        }
        let reconstructed = TernaryMatrix::new(5, 2, data);
        assert_eq!(reconstructed, m);
    }

    #[test]
    fn test_all_gather_matches_original() {
        let m = sample_matrix();
        for world_size in 1..=4 {
            let chunks = column_parallel(&m, world_size);
            let gathered = all_gather_sim(&chunks);
            assert_eq!(gathered, m, "Failed for world_size={world_size}");
        }
    }

    #[test]
    fn test_reduce_scatter_distributes_evenly() {
        let result: Vec<i64> = vec![10, 20, 30, 40, 50, 60];
        let chunks = reduce_scatter_sim(&result, 3);

        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], vec![10, 20]);
        assert_eq!(chunks[1], vec![30, 40]);
        assert_eq!(chunks[2], vec![50, 60]);

        // All chunks combined should equal original
        let flat: Vec<i64> = chunks.iter().flatten().copied().collect();
        assert_eq!(flat, result);
    }

    #[test]
    fn test_reduce_scatter_uneven() {
        let result: Vec<i64> = vec![1, 2, 3, 4, 5];
        let chunks = reduce_scatter_sim(&result, 2);

        // chunk_size = ceil(5/2) = 3
        assert_eq!(chunks[0], vec![1, 2, 3]);
        assert_eq!(chunks[1], vec![4, 5]);
    }

    #[test]
    fn test_reduce_scatter_empty() {
        let chunks = reduce_scatter_sim(&[], 3);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.is_empty()));
    }

    #[test]
    fn test_column_parallel_matvec() {
        let m = sample_matrix();
        let input: Vec<i64> = vec![2, 3, 1, 4];
        let full_result = m.matvec(&input);

        // Column parallel with 2 devices
        let chunks = column_parallel(&m, 2);
        let p0 = column_parallel_matvec(&chunks[0], &input[0..2]);
        let p1 = column_parallel_matvec(&chunks[1], &input[2..4]);

        // Each partial gives a contribution; sum them
        assert_eq!(p0.len(), 3);
        assert_eq!(p1.len(), 3);
        let combined: Vec<i64> = p0.iter().zip(p1.iter()).map(|(a, b)| a + b).collect();
        assert_eq!(combined, full_result);
    }

    #[test]
    fn test_row_parallel_matvec() {
        // For row parallel, each chunk has different rows but same cols
        let m = sample_matrix();
        let input: Vec<i64> = vec![2, 3, 1, 4];
        let full_result = m.matvec(&input);

        let chunks = row_parallel(&m, 3);
        let combined = row_parallel_matvec_reduce(&chunks, &input);
        assert_eq!(combined, full_result);
    }

    #[test]
    fn test_config_all_ranks() {
        let configs = TensorParallelConfig::all_ranks(4);
        assert_eq!(configs.len(), 4);
        for (i, c) in configs.iter().enumerate() {
            assert_eq!(c.rank, i);
            assert_eq!(c.world_size, 4);
        }
    }

    #[test]
    fn test_config_invalid_rank() {
        let result = std::panic::catch_unwind(|| TensorParallelConfig::new(4, 4));
        assert!(result.is_err());
    }

    #[test]
    fn test_single_device_no_split() {
        let m = sample_matrix();
        let chunks = column_parallel(&m, 1);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], m);
    }

    #[test]
    fn test_matrix_get_set() {
        let mut m = TernaryMatrix::zeros(2, 3);
        assert_eq!(m.get(0, 0), 0);
        m.set(0, 0, 1);
        assert_eq!(m.get(0, 0), 1);
        m.set(1, 2, -1);
        assert_eq!(m.get(1, 2), -1);
    }

    #[test]
    fn test_matrix_row() {
        let m = sample_matrix();
        assert_eq!(m.row(0), &[1, 0, -1, 1]);
        assert_eq!(m.row(2), &[-1, -1, 1, 0]);
    }
}
