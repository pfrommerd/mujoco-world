//! Storage for the constraint Jacobian (`efc_J`, nefc x nv).
//!
//! MuJoCo stores the Jacobian densely or in compressed rows depending on
//! `opt.jacobian` (`auto` picks sparse from 60 DOFs). Sparse storage keeps
//! every entry whose bits are nonzero, so `-0.0` survives and the dense view
//! reconstructs the exact rows. Consumers that need whole rows use the dense
//! view, which sparse storage materializes on first use after a change.

use std::borrow::Cow;
use std::cell::OnceCell;

#[derive(Clone, Default)]
pub(crate) struct ConstraintJacobian {
    width: usize,
    sparse: bool,
    /// Dense rows, row-major (dense mode only).
    dense: Vec<f64>,
    /// Row `i` has entries `row_start[i]..row_start[i + 1]` (sparse mode).
    row_start: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
    /// Dense view of sparse rows, built on demand.
    view: OnceCell<Vec<f64>>,
}

impl ConstraintJacobian {
    /// Drop all rows and select the storage for `width` columns.
    pub(crate) fn reset(&mut self, width: usize, sparse: bool) {
        self.width = width;
        self.sparse = sparse;
        self.clear();
    }

    pub(crate) fn clear(&mut self) {
        self.dense.clear();
        self.row_start.clear();
        self.row_start.push(0);
        self.columns.clear();
        self.values.clear();
        self.view.take();
    }

    pub(crate) fn is_sparse(&self) -> bool {
        self.sparse
    }

    pub(crate) fn rows(&self) -> usize {
        if self.sparse {
            self.row_start.len().saturating_sub(1)
        } else if self.width == 0 {
            0
        } else {
            self.dense.len() / self.width
        }
    }

    pub(crate) fn push(&mut self, row: &[f64]) {
        debug_assert_eq!(row.len(), self.width);
        self.view.take();
        if !self.sparse {
            self.dense.extend_from_slice(row);
            return;
        }
        if self.row_start.is_empty() {
            self.row_start.push(0);
        }
        push_nonzero_entries(row, &mut self.columns, &mut self.values);
        self.row_start.push(self.columns.len());
    }

    /// `push` for a row whose entries outside the ascending `columns` are all
    /// `+0.` (sparse storage then reads only those columns).
    pub(crate) fn push_columns(&mut self, row: &[f64], columns: &[usize]) {
        if !self.sparse {
            return self.push(row);
        }
        debug_assert!(
            row.iter()
                .enumerate()
                .all(|(column, value)| value.to_bits() == 0
                    || columns.binary_search(&column).is_ok())
        );
        self.view.take();
        if self.row_start.is_empty() {
            self.row_start.push(0);
        }
        for &column in columns {
            let value = row[column];
            if value.to_bits() != 0 {
                self.columns.push(column);
                self.values.push(value);
            }
        }
        self.row_start.push(self.columns.len());
    }

    pub(crate) fn truncate(&mut self, rows: usize) {
        if rows >= self.rows() {
            return;
        }
        self.view.take();
        if self.sparse {
            let end = self.row_start[rows];
            self.row_start.truncate(rows + 1);
            self.columns.truncate(end);
            self.values.truncate(end);
        } else {
            self.dense.truncate(rows * self.width);
        }
    }

    /// All rows, row-major, `rows() * width` values.
    pub(crate) fn dense(&self) -> &[f64] {
        if !self.sparse {
            return &self.dense;
        }
        self.view.get_or_init(|| {
            let mut dense = vec![0.; self.rows() * self.width];
            for row in 0..self.rows() {
                let target = &mut dense[row * self.width..(row + 1) * self.width];
                let (columns, values) = self.sparse_row(row);
                for (&column, &value) in columns.iter().zip(values) {
                    target[column] = value;
                }
            }
            dense
        })
    }

    pub(crate) fn row(&self, row: usize) -> &[f64] {
        &self.dense()[row * self.width..(row + 1) * self.width]
    }

    /// `count` whole rows from `start`, row-major, without materializing the
    /// rest of a sparse Jacobian.
    pub(crate) fn rows_slice(&self, start: usize, count: usize) -> Cow<'_, [f64]> {
        if !self.sparse {
            return Cow::Borrowed(&self.dense[start * self.width..(start + count) * self.width]);
        }
        if let Some(view) = self.view.get() {
            return Cow::Borrowed(&view[start * self.width..(start + count) * self.width]);
        }
        let mut rows = vec![0.; count * self.width];
        for offset in 0..count {
            let target = &mut rows[offset * self.width..(offset + 1) * self.width];
            let (columns, values) = self.sparse_row(start + offset);
            for (&column, &value) in columns.iter().zip(values) {
                target[column] = value;
            }
        }
        Cow::Owned(rows)
    }

    /// `sum(J[row, c] * vector[c])` over the ascending `columns`, as a
    /// sequential `Iterator::sum`. Unstored entries contribute `0. * x`.
    pub(crate) fn dot_columns(&self, row: usize, columns: &[usize], vector: &[f64]) -> f64 {
        if !self.sparse {
            let values = &self.dense[row * self.width..(row + 1) * self.width];
            return columns
                .iter()
                .map(|&column| values[column] * vector[column])
                .sum();
        }
        let (stored, values) = self.sparse_row(row);
        let mut entry = 0;
        columns
            .iter()
            .map(|&column| {
                while entry < stored.len() && stored[entry] < column {
                    entry += 1;
                }
                let value = if entry < stored.len() && stored[entry] == column {
                    values[entry]
                } else {
                    0.
                };
                value * vector[column]
            })
            .sum()
    }

    /// `mju_dotSparse` of the row over the ascending `columns`, matching
    /// `mujoco_sparse_dot` on the dense row.
    pub(crate) fn sparse_dot(&self, row: usize, columns: &[usize], vector: &[f64]) -> f64 {
        if !self.sparse {
            let values = &self.dense[row * self.width..(row + 1) * self.width];
            return super::mujoco_sparse_dot(columns.iter().copied(), values, vector);
        }
        let (stored, values) = self.sparse_row(row);
        let mut entry = 0;
        super::mujoco_sparse_dot_pairs(columns.iter().map(|&column| {
            while entry < stored.len() && stored[entry] < column {
                entry += 1;
            }
            let value = if entry < stored.len() && stored[entry] == column {
                values[entry]
            } else {
                0.
            };
            (value, vector[column])
        }))
    }

    /// Stored entries of a sparse row, ascending by column.
    pub(crate) fn sparse_row(&self, row: usize) -> (&[usize], &[f64]) {
        debug_assert!(self.sparse);
        let range = self.row_start[row]..self.row_start[row + 1];
        (&self.columns[range.clone()], &self.values[range])
    }

    /// Columns whose value is nonzero (`!= 0.`), ascending.
    pub(crate) fn push_nonzero_columns(&self, row: usize, out: &mut Vec<usize>) {
        if self.sparse {
            let (columns, values) = self.sparse_row(row);
            out.extend(
                columns
                    .iter()
                    .zip(values)
                    .filter(|&(_, &value)| value != 0.)
                    .map(|(&column, _)| column),
            );
        } else {
            super::push_nonzero_columns(&self.dense[row * self.width..(row + 1) * self.width], out);
        }
    }

    /// Number of entries in `row` that compare nonzero.
    pub(crate) fn nonzero_count(&self, row: usize) -> usize {
        if self.sparse {
            self.sparse_row(row)
                .1
                .iter()
                .filter(|&&value| value != 0.)
                .count()
        } else {
            self.dense[row * self.width..(row + 1) * self.width]
                .iter()
                .filter(|&&value| value != 0.)
                .count()
        }
    }

    /// Values of `row` at the ascending `columns`, appended to `out`.
    pub(crate) fn gather(&self, row: usize, columns: &[usize], out: &mut Vec<f64>) {
        if !self.sparse {
            let values = &self.dense[row * self.width..(row + 1) * self.width];
            out.extend(columns.iter().map(|&column| values[column]));
            return;
        }
        let (stored, values) = self.sparse_row(row);
        let mut entry = 0;
        for &column in columns {
            while entry < stored.len() && stored[entry] < column {
                entry += 1;
            }
            out.push(if entry < stored.len() && stored[entry] == column {
                values[entry]
            } else {
                0.
            });
        }
    }

    /// Visit every entry that may be nonzero, ascending by column. Dense
    /// rows visit all columns; sparse rows only the stored ones. Exact-zero
    /// entries may be skipped, so callers must not depend on them.
    pub(crate) fn for_each_stored(&self, row: usize, mut visit: impl FnMut(usize, f64)) {
        if self.sparse {
            let (columns, values) = self.sparse_row(row);
            for (&column, &value) in columns.iter().zip(values) {
                visit(column, value);
            }
        } else {
            for (column, &value) in self.dense[row * self.width..(row + 1) * self.width]
                .iter()
                .enumerate()
            {
                visit(column, value);
            }
        }
    }
}

/// Append entries whose bits are nonzero, skipping all-zero blocks with a
/// vectorizable check.
fn push_nonzero_entries(row: &[f64], columns: &mut Vec<usize>, values: &mut Vec<f64>) {
    const BLOCK: usize = 8;
    let mut blocks = row.chunks_exact(BLOCK);
    let mut offset = 0;
    for block in &mut blocks {
        if block.iter().fold(0u64, |any, value| any | value.to_bits()) != 0 {
            for (j, &value) in block.iter().enumerate() {
                if value.to_bits() != 0 {
                    columns.push(offset + j);
                    values.push(value);
                }
            }
        }
        offset += BLOCK;
    }
    for (j, &value) in blocks.remainder().iter().enumerate() {
        if value.to_bits() != 0 {
            columns.push(offset + j);
            values.push(value);
        }
    }
}
