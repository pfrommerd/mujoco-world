use nalgebra::DMatrix;

/// A row profile for Cholesky of a physical or effective inertia matrix.
/// Elimination can fill gaps inside a row, but cannot add entries before the
/// row's first nonzero. The factor itself stays in the simulation's scratch
/// matrix, which is also used to assemble dense constraint subproblems.
#[derive(Default)]
pub(super) struct InertiaFactor {
    first: Vec<usize>,
    below: Vec<Vec<usize>>,
    inverse_diagonal: Vec<f64>,
    row_values: Vec<f64>,
    physical_diagonal: bool,
    reverse_ldlt: bool,
    newton: bool,
    newton_dense: bool,
    pub(super) newton_cols: Vec<Vec<usize>>,
    newton_values: Vec<Vec<f64>>,
    newton_transpose: Vec<Vec<usize>>,
    newton_supernodes: Vec<usize>,
}

// mju_cholUpdate. A rank loss during a downdate requires a fresh factorization.
pub(super) fn update_dense(factor: &mut DMatrix<f64>, x: &mut [f64], plus: bool) -> bool {
    for k in 0..x.len() {
        if x[k] == 0. {
            continue;
        }
        let diagonal = factor[(k, k)];
        let square = x[k] * x[k];
        let pivot = diagonal * diagonal + if plus { square } else { -square };
        if !(pivot >= 1e-15) {
            return false;
        }
        let root = pivot.sqrt();
        let c = root / diagonal;
        let inverse = 1. / c;
        let s = x[k] / diagonal;
        let signed = if plus { s } else { -s };
        factor[(k, k)] = root;
        for i in k + 1..x.len() {
            let value = (factor[(i, k)] + signed * x[i]) * inverse;
            factor[(i, k)] = value;
            x[i] = c * x[i] - s * value;
        }
    }
    true
}

impl InertiaFactor {
    #[cfg(test)]
    pub(super) fn newton_factor_value(&self, row: usize, column: usize) -> Option<f64> {
        let index = self.newton_cols.get(row)?.binary_search(&column).ok()?;
        self.newton_values.get(row)?.get(index).copied()
    }

    #[cfg(test)]
    pub(super) fn newton_factor_layout(&self) -> (&[Vec<usize>], &[usize]) {
        (&self.newton_cols, &self.newton_supernodes)
    }

    /// Apply MuJoCo's sparse Cholesky rank-one update or downdate to the
    /// current Newton factor. `values` is a sparse vector in `columns` order.
    pub(super) fn update_newton_rank_one(
        &mut self,
        values: &[f64],
        columns: &[usize],
        add: bool,
    ) -> Result<(), String> {
        if !self.newton || self.newton_dense {
            return Err("Newton sparse factor is not initialized".into());
        }
        if values.len() != columns.len()
            || columns.windows(2).any(|pair| pair[0] >= pair[1])
            || columns
                .last()
                .is_some_and(|&column| column >= self.newton_cols.len())
        {
            return Err("invalid sparse Newton update vector".into());
        }
        if columns.is_empty() {
            return Ok(());
        }

        let n = self.newton_cols.len();
        let mut dense = vec![0.; n];
        let mut min_row = columns[0];
        let start = *columns.last().unwrap();
        dense[min_row..=start].fill(0.);
        for (&column, &value) in columns.iter().zip(values) {
            dense[column] = value;
        }

        let mut row = start;
        loop {
            let x_row = dense[row];
            if x_row != 0. {
                let row_columns = &self.newton_cols[row];
                let diagonal_index = row_columns
                    .binary_search(&row)
                    .map_err(|_| "Newton factor row has no diagonal")?;
                let diagonal = self.newton_values[row][diagonal_index];
                let mut squared = diagonal * diagonal;
                if add {
                    squared += x_row * x_row;
                } else {
                    squared -= x_row * x_row;
                }
                if !(squared >= 1e-15) {
                    return Err("Newton rank-one downdate is rank deficient".into());
                }
                let updated_diagonal = squared.sqrt();
                self.newton_values[row][diagonal_index] = updated_diagonal;
                if diagonal_index > 0 {
                    min_row = min_row.min(row_columns[0]);
                    let cosine = diagonal / updated_diagonal;
                    let sine = -x_row / updated_diagonal;
                    let signed_sine = if add { -sine } else { sine };
                    for index in 0..diagonal_index {
                        let column = row_columns[index];
                        let dense_value = dense[column];
                        let factor_value = self.newton_values[row][index];
                        self.newton_values[row][index] =
                            cosine * factor_value + signed_sine * dense_value;
                        dense[column] = sine * factor_value + cosine * dense_value;
                    }
                }
            }
            if row == min_row {
                break;
            }
            row -= 1;
        }
        Ok(())
    }

    pub(super) fn factor(&mut self, matrix: &mut DMatrix<f64>) -> Result<(), String> {
        self.factor_prefix(matrix, matrix.nrows())
    }

    /// `factor` for a matrix whose lower-triangle nonzeros all lie in
    /// `pattern` (ascending columns per row).
    pub(super) fn factor_with_pattern(
        &mut self,
        matrix: &mut DMatrix<f64>,
        pattern: Option<&[Vec<usize>]>,
    ) -> Result<(), String> {
        self.factor_prefix_with_pattern(matrix, matrix.nrows(), pattern)
    }

    /// Fall back to MuJoCo's reverse LDL elimination when the ordinary
    /// profile factorization encounters a small pivot. Preserve the original
    /// inertia for callers and report the first clamped DOF in reverse order.
    pub(super) fn factor_mass(
        &mut self,
        matrix: &mut DMatrix<f64>,
        mass: &DMatrix<f64>,
        physical: bool,
    ) -> Result<Option<usize>, String> {
        self.factor_mass_with_pattern(matrix, mass, physical, None)
    }

    pub(super) fn factor_mass_with_pattern(
        &mut self,
        matrix: &mut DMatrix<f64>,
        mass: &DMatrix<f64>,
        physical: bool,
        pattern: Option<&[Vec<usize>]>,
    ) -> Result<Option<usize>, String> {
        let n = mass.nrows();
        let result = self.factor_prefix_with_pattern(matrix, n, pattern);
        if physical && result.is_ok() {
            self.physical_diagonal = true;
        }
        if result.is_ok() {
            return Ok(None);
        }
        if mass.iter().any(|x| !x.is_finite()) {
            return Err("Non-finite MuJoCo inertia matrix".into());
        }
        matrix.copy_from(mass);
        let mut clamped = None;
        for k in (0..n).rev() {
            if matrix[(k, k)] < 1e-15 {
                clamped.get_or_insert(k);
                matrix[(k, k)] = 1e-15;
            }
            let inv = matrix[(k, k)].recip();
            self.inverse_diagonal[k] = inv;
            for i in (0..k).rev() {
                let multiplier = matrix[(k, i)] * inv;
                if multiplier != 0. {
                    for j in 0..=i {
                        let change = multiplier * matrix[(k, j)];
                        matrix[(i, j)] -= change;
                    }
                }
            }
            for j in 0..k {
                matrix[(k, j)] *= inv;
            }
        }
        self.reverse_ldlt = true;
        Ok(clamped)
    }

    fn solve_reverse_transpose(factor: &DMatrix<f64>, vector: &mut [f64]) {
        for i in (0..vector.len()).rev() {
            for j in 0..i {
                vector[j] -= factor[(i, j)] * vector[i];
            }
        }
    }

    #[cfg(test)]
    pub(super) fn factor_physical(
        &mut self,
        matrix: &mut DMatrix<f64>,
        size: usize,
    ) -> Result<(), String> {
        self.factor_prefix(matrix, size)?;
        self.physical_diagonal = true;
        Ok(())
    }

    pub(super) fn factor_prefix(
        &mut self,
        matrix: &mut DMatrix<f64>,
        size: usize,
    ) -> Result<(), String> {
        self.factor_prefix_with_pattern(matrix, size, None)
    }

    fn factor_prefix_with_pattern(
        &mut self,
        matrix: &mut DMatrix<f64>,
        size: usize,
        pattern: Option<&[Vec<usize>]>,
    ) -> Result<(), String> {
        self.reverse_ldlt = false;
        self.physical_diagonal = false;
        self.newton = false;
        self.newton_dense = false;
        self.first.clear();
        self.first.extend(0..size);
        self.below.resize_with(size, Vec::new);
        self.inverse_diagonal.resize(size, 0.);
        self.row_values.resize(size, 0.);
        for rows in &mut self.below {
            rows.clear();
        }
        // The matrix is column-major. Discover the profile in storage order,
        // reading each column as a contiguous slice.
        if let Some(pattern) = pattern.filter(|pattern| pattern.len() >= size) {
            // Same first nonzero column per row, read from the known support.
            for row in 0..size {
                if let Some(&column) = pattern[row]
                    .iter()
                    .take_while(|&&column| column < row)
                    .find(|&&column| matrix[(row, column)] != 0.)
                {
                    self.first[row] = column;
                }
            }
        } else {
            let stride = matrix.nrows();
            let storage = matrix.as_slice();
            for column in 0..size {
                let values = &storage[column * stride..column * stride + size];
                for row in column + 1..size {
                    if self.first[row] == row && values[row] != 0. {
                        self.first[row] = column;
                    }
                }
            }
        }
        for row in 0..size {
            let first = self.first[row];
            for column in first..row {
                self.row_values[column] = matrix[(row, column)];
            }
            for column in first..row {
                let value = self.row_values[column] / matrix[(column, column)];
                matrix[(row, column)] = value;
                if value != 0. {
                    // Apply this pivot to the nonzeros of the earlier rows.
                    // Each entry receives the same updates in pivot order.
                    for &later in &self.below[column] {
                        self.row_values[later] -= value * matrix[(later, column)];
                    }
                    self.below[column].push(row);
                }
            }
            let mut pivot = matrix[(row, row)];
            for k in first..row {
                let value = matrix[(row, k)];
                pivot -= value * value;
            }
            if !pivot.is_finite() || pivot <= 1e-15 {
                return Err("MuJoCo inertia matrix is singular".into());
            }
            self.inverse_diagonal[row] = pivot.recip();
            matrix[(row, row)] = pivot.sqrt();
        }
        Ok(())
    }

    /// Factor an inertia matrix in MuJoCo's reverse-order sparse LDL form.
    /// The dense backing matrix retains the same row values while zero entries
    /// stand in for absent entries in MuJoCo's sparse row pattern.

    /// Build MuJoCo's natural-order sparse Cholesky pattern and factor a
    /// Newton Hessian in reverse order. The symbolic walk follows
    /// `mju_cholFactorSymbolic`; numeric updates use the same descendant order.
    pub(super) fn factor_newton(
        &mut self,
        matrix: &mut DMatrix<f64>,
        size: usize,
    ) -> Result<(), String> {
        self.factor_newton_with_pattern(matrix, size, None)
    }

    pub(super) fn factor_newton_with_pattern(
        &mut self,
        matrix: &mut DMatrix<f64>,
        size: usize,
        structural_lower_rows: Option<&[Vec<usize>]>,
    ) -> Result<(), String> {
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_HESSIAN_MATRIX").is_some() {
            for row in 0..size {
                let values = (0..size)
                    .map(|column| {
                        if row >= column {
                            matrix[(row, column)]
                        } else {
                            matrix[(column, row)]
                        }
                    })
                    .collect::<Vec<_>>();
                eprintln!("PARITY_RUST_NEWTON_HESSIAN\t{size}\t{row}\t{values:?}");
            }
        }
        #[cfg(test)]
        let original = std::env::var_os("MUJOCO_PARITY_TRACE_HESSIAN_FACTOR")
            .is_some()
            .then(|| matrix.clone());
        self.newton = true;
        self.newton_dense = false;
        self.reverse_ldlt = false;
        self.physical_diagonal = false;
        // Most constraint islands are a single DOF. The general symbolic pass
        // then yields one row with one column and a lone supernode, and the
        // numeric pass reduces to the diagonal check below. Skip building the
        // general structures; the factor is identical.
        #[cfg(test)]
        let single = original.is_none()
            && std::env::var_os("MUJOCO_PARITY_TRACE_HESSIAN_PATTERN").is_none()
            && std::env::var_os("MUJOCO_PARITY_COMPARE_HESSIAN_FFI").is_none();
        #[cfg(not(test))]
        let single = true;
        if single && size == 1 {
            let mut diagonal = matrix[(0, 0)];
            if !diagonal.is_finite() {
                return Err("MuJoCo Newton Hessian is singular".into());
            }
            if diagonal < 1e-15 {
                diagonal = 1e-15;
            }
            let reset = |rows: &mut Vec<Vec<usize>>| {
                rows.truncate(1);
                rows.resize_with(1, Vec::new);
                rows[0].clear();
                rows[0].push(0);
            };
            reset(&mut self.newton_cols);
            reset(&mut self.newton_transpose);
            self.newton_values.truncate(1);
            self.newton_values.resize_with(1, Vec::new);
            self.newton_values[0].clear();
            self.newton_values[0].push(diagonal.sqrt());
            self.newton_supernodes.clear();
            self.newton_supernodes.push(1);
            return Ok(());
        }
        // The symbolic elimination walk consumes the upper triangle, while
        // numeric factor initialization consumes the lower triangle. Keep
        // these separate: combining them makes the no-fill test inspect a
        // symmetric row and can select a different initialization path than
        // MuJoCo's sparse lower-triangle rows.
        // Preserve structural zeros needed by later rank updates even when
        // the effective mass introduces additional couplings (e.g. tendons).
        let mut hessian_upper_rows = vec![Vec::new(); size];
        let mut hessian_lower_rows = vec![Vec::new(); size];
        for row in 0..size {
            let columns = &mut hessian_lower_rows[row];
            if let Some(pattern) = structural_lower_rows {
                columns.extend_from_slice(&pattern[row]);
            }
            columns.extend((0..row).filter(|&column| matrix[(row, column)] != 0.));
            columns.push(row);
            columns.sort_unstable();
            columns.dedup();
            for &column in columns.iter() {
                if column < row {
                    hessian_upper_rows[column].push(row);
                }
            }
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_HESSIAN_PATTERN").is_some() {
            for (row, columns) in hessian_lower_rows.iter().enumerate() {
                eprintln!("PARITY_RUST_HESSIAN_PATTERN\t{row}\t{columns:?}");
            }
        }

        let mut parent = vec![None; size];
        let mut flag = vec![usize::MAX; size];
        let mut lower_cols = vec![Vec::new(); size];
        let mut transpose = vec![Vec::new(); size];
        let mut merges = vec![false; size];
        #[cfg(all(test, feature = "native-bindings"))]
        let mut merge_details = vec![(false, false, false, 0, 0); size];
        for row in (0..size).rev() {
            parent[row] = None;
            flag[row] = row;
            lower_cols[row].push(row);
            transpose[row].push(row);
            let mut overlap = 0;
            for &column in &hessian_upper_rows[row] {
                let mut node = column;
                while flag[node] != row {
                    overlap += usize::from(row + 1 < size && flag[node] == row + 1);
                    flag[node] = row;
                    lower_cols[node].push(row);
                    transpose[row].push(node);
                    if let Some(next) = parent[node] {
                        node = next;
                    } else {
                        parent[node] = Some(row);
                        break;
                    }
                }
            }
            if row + 1 < size {
                let parent_matches = parent[row + 1] == Some(row);
                let lower_matches = lower_cols[row].len() + 1 == lower_cols[row + 1].len();
                let transpose_matches = transpose[row].len() == transpose[row + 1].len() + 1;
                let overlap_matches = overlap == transpose[row + 1].len();
                #[cfg(all(test, feature = "native-bindings"))]
                {
                    merge_details[row + 1] = (
                        parent_matches,
                        lower_matches,
                        transpose_matches,
                        overlap,
                        transpose[row + 1].len(),
                    );
                }
                merges[row + 1] =
                    parent_matches && lower_matches && transpose_matches && overlap_matches;
            }
        }
        for columns in &mut lower_cols {
            columns.sort_unstable();
        }
        #[cfg(test)]
        if std::env::var_os("MUJOCO_PARITY_TRACE_HESSIAN_PATTERN").is_some() {
            for (row, descendants) in transpose.iter().enumerate() {
                let entries = descendants
                    .iter()
                    .map(|&descendant| {
                        let index = lower_cols[descendant]
                            .binary_search(&row)
                            .expect("transpose entry must map to its lower-factor row");
                        format!("{descendant}:{index}")
                    })
                    .collect::<Vec<_>>();
                eprintln!("PARITY_RUST_LT_PATTERN\t{row}\t{entries:?}");
            }
        }
        let candidates = (0..size)
            .map(|row| {
                1 + usize::from(merges[row])
                    + usize::from(merges[row] && row > 0 && merges[row - 1])
            })
            .collect::<Vec<_>>();
        let supernodes = (0..size)
            .map(|row| {
                (1..=candidates[row])
                    .rev()
                    .find(|&width| {
                        (1..width).all(|offset| {
                            let lower = &lower_cols[row - offset];
                            lower.len() <= lower_cols[row].len()
                                && lower.as_slice() == &lower_cols[row][..lower.len()]
                        })
                    })
                    .unwrap_or(1)
            })
            .collect::<Vec<_>>();

        let mut values = lower_cols
            .iter()
            .map(|columns| vec![0.; columns.len()])
            .collect::<Vec<_>>();

        // Factor in reverse order, applying each validated supernode as one
        // diagonal block. Prefix validation above is required because the
        // block update relies on matching column positions in adjacent rows.
        let mut row = size;
        while row > 0 {
            let last_row = row - 1;
            let width = reverse_factor_supernode_width(
                last_row,
                supernodes[last_row],
                &lower_cols,
                &transpose,
                &hessian_lower_rows,
            );
            factor_supernode(
                last_row,
                width,
                &lower_cols,
                &transpose,
                &hessian_lower_rows,
                matrix,
                &mut values,
            )?;
            row -= width;
        }

        #[cfg(test)]
        if let Some(original) = original {
            println!("PARITY_DETAIL_HESSIAN_SUPERNODES\t{supernodes:?}");
            let mut maximum = (0., 0, 0, 0., 0.);
            for i in 0..size {
                for j in 0..size {
                    let (start, end) = (i.max(j), size);
                    let mut reconstructed = 0.;
                    for k in start..end {
                        let Some(i_index) = lower_cols[k].binary_search(&i).ok() else {
                            continue;
                        };
                        let Some(j_index) = lower_cols[k].binary_search(&j).ok() else {
                            continue;
                        };
                        reconstructed += values[k][i_index] * values[k][j_index];
                    }
                    let expected = if i >= j {
                        original[(i, j)]
                    } else {
                        original[(j, i)]
                    };
                    let delta = (reconstructed - expected).abs();
                    if delta > maximum.0 {
                        maximum = (delta, i, j, reconstructed, expected);
                    }
                }
            }
            println!(
                "PARITY_DETAIL_HESSIAN_FACTOR_RESIDUAL\tmax {:.17e} at ({},{}) reconstructed {:.17e} original {:.17e}",
                maximum.0, maximum.1, maximum.2, maximum.3, maximum.4
            );
        }

        #[cfg(all(test, feature = "native-bindings"))]
        if std::env::var_os("MUJOCO_PARITY_COMPARE_HESSIAN_FFI").is_some() {
            if std::env::var_os("MUJOCO_TRACE_CHOL_ROW80").is_some() {
                eprintln!(
                    "TRACE_RUST_CHOL_SUPERNODES\t{:?}",
                    (77..size)
                        .map(|row| (row, supernodes[row]))
                        .collect::<Vec<_>>()
                );
            }
            let hessian = matrix.view((0, 0), (size, size)).into_owned();
            native_ffi_tests::trace_factor_difference(
                &hessian,
                &lower_cols,
                &hessian_lower_rows,
                &values,
                &supernodes,
                &transpose,
                &merge_details,
            );
        }

        self.newton_cols = lower_cols;
        self.newton_values = values;
        self.newton_transpose = transpose;
        self.newton_supernodes = supernodes;
        Ok(())
    }

    pub(super) fn forward(&self, factor: &DMatrix<f64>, vector: &mut [f64]) {
        if self.reverse_ldlt {
            Self::solve_reverse_transpose(factor, vector);
            for (value, inv) in vector.iter_mut().zip(&self.inverse_diagonal) {
                *value *= inv.sqrt();
            }
            return;
        }
        for (i, &first) in self.first.iter().enumerate() {
            let correction = (first..i).map(|j| factor[(i, j)] * vector[j]).sum::<f64>();
            vector[i] = (vector[i] - correction) / factor[(i, i)];
        }
    }

    pub(super) fn factor_newton_dense(
        &mut self,
        matrix: &mut DMatrix<f64>,
        size: usize,
    ) -> Result<(), String> {
        self.newton = true;
        self.newton_dense = true;
        self.reverse_ldlt = false;
        self.physical_diagonal = false;
        self.newton_cols.clear();
        let mut dense = vec![0.; size * size];
        for row in 0..size {
            for column in 0..=row {
                dense[row * size + column] = matrix[(row, column)];
            }
        }
        for row in 0..size {
            for column in 0..=row {
                let dot = Self::chol_factor_dot(
                    &dense[row * size..row * size + column],
                    &dense[column * size..column * size + column],
                );
                let value = dense[row * size + column] - dot;
                if row == column {
                    if !value.is_finite() || value <= 1e-15 {
                        return Err("MuJoCo Newton Hessian is singular".into());
                    }
                    dense[row * size + column] = value.sqrt();
                } else {
                    let inverse = 1. / dense[column * size + column];
                    dense[row * size + column] = value * inverse;
                }
            }
        }
        for row in 0..size {
            for column in 0..=row {
                matrix[(row, column)] = dense[row * size + column];
            }
        }
        Ok(())
    }

    /// Reduction order used by upstream `mju_cholFactor`: short rows use a
    /// scalar accumulation, while longer rows use four independent lanes.
    fn chol_factor_dot(a: &[f64], b: &[f64]) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        if a.len() < 4 {
            let mut sum = 0.;
            for (&left, &right) in a.iter().zip(b) {
                sum += left * right;
            }
            return sum;
        }
        super::mujoco_dot(a, b)
    }

    pub(super) fn solve(&self, factor: &DMatrix<f64>, vector: &mut [f64]) {
        if self.reverse_ldlt {
            Self::solve_reverse_transpose(factor, vector);
            for i in 0..vector.len() {
                vector[i] *= self.inverse_diagonal[i];
                for j in 0..i {
                    vector[i] -= factor[(i, j)] * vector[j];
                }
            }
            return;
        }
        if self.newton {
            if self.newton_dense {
                self.solve_newton_dense(factor, vector);
            } else {
                self.solve_newton(vector);
            }
            return;
        }
        for (i, &first) in self.first.iter().enumerate() {
            if self.physical_diagonal && first == i && self.below[i].is_empty() {
                // An isolated DOF uses MuJoCo's diagonal LDL solve. Two
                // divisions by the square root can round differently.
                vector[i] *= self.inverse_diagonal[i];
            } else {
                let correction = (first..i).map(|j| factor[(i, j)] * vector[j]).sum::<f64>();
                vector[i] = (vector[i] - correction) / factor[(i, i)];
            }
        }
        for (i, rows) in self.below.iter().enumerate().rev() {
            if self.physical_diagonal && self.first[i] == i && rows.is_empty() {
                continue;
            }
            let correction = rows
                .iter()
                .map(|&j| factor[(j, i)] * vector[j])
                .sum::<f64>();
            vector[i] = (vector[i] - correction) / factor[(i, i)];
        }
    }

    fn solve_newton_dense(&self, factor: &DMatrix<f64>, vector: &mut [f64]) {
        let mut lower_row = vec![0.; vector.len()];
        for row in 0..vector.len() {
            for column in 0..row {
                lower_row[column] = factor[(row, column)];
            }
            let correction = super::mujoco_dot(&lower_row[..row], &vector[..row]);
            vector[row] = (vector[row] - correction) / factor[(row, row)];
        }
        for column in (0..vector.len()).rev() {
            vector[column] /= factor[(column, column)];
            for row in 0..column {
                vector[row] -= factor[(column, row)] * vector[column];
            }
        }
    }

    fn solve_newton(&self, vector: &mut [f64]) {
        #[cfg(all(test, feature = "native-bindings"))]
        let input = std::env::var_os("MUJOCO_PARITY_COMPARE_SOLVE_FFI")
            .is_some()
            .then(|| vector.to_vec());
        // Backward substitution through L^T. Fuse adjacent rows when their
        // column patterns form a complete 2- or 3-row supernode, matching
        // mju_cholSolveSparse's update order.
        let mut row = self.newton_cols.len();
        while row > 0 {
            let last = row - 1;
            let columns = &self.newton_cols[last];
            let values = &self.newton_values[last];
            let nnz = columns.len();
            let two_rows = last > 0
                && nnz >= 2
                && self.newton_cols[last - 1].len() == nnz - 1
                && columns[nnz - 2] == last - 1;
            let three_rows = two_rows
                && last > 1
                && nnz >= 3
                && self.newton_cols[last - 2].len() == nnz - 2
                && columns[nnz - 3] == last - 2;
            if three_rows {
                let row1 = &self.newton_values[last - 1];
                let row2 = &self.newton_values[last - 2];
                let off_diagonal = nnz - 3;
                let x0 = vector[last] / values[off_diagonal + 2];
                let x1 =
                    (vector[last - 1] - values[off_diagonal + 1] * x0) / row1[off_diagonal + 1];
                let x2 = (vector[last - 2] - values[off_diagonal] * x0 - row1[off_diagonal] * x1)
                    / row2[off_diagonal];
                vector[last] = x0;
                vector[last - 1] = x1;
                vector[last - 2] = x2;
                if x0 != 0. || x1 != 0. || x2 != 0. {
                    for index in 0..off_diagonal {
                        let column = columns[index];
                        vector[column] = vector[column]
                            - values[index] * x0
                            - row1[index] * x1
                            - row2[index] * x2;
                    }
                }
                row -= 3;
                continue;
            }
            if two_rows {
                let row1 = &self.newton_values[last - 1];
                let off_diagonal = nnz - 2;
                let x0 = vector[last] / values[off_diagonal + 1];
                let x1 = (vector[last - 1] - values[off_diagonal] * x0) / row1[off_diagonal];
                vector[last] = x0;
                vector[last - 1] = x1;
                if x0 != 0. || x1 != 0. {
                    for index in 0..off_diagonal {
                        let column = columns[index];
                        vector[column] = vector[column] - values[index] * x0 - row1[index] * x1;
                    }
                }
                row -= 2;
                continue;
            }
            if vector[last] != 0. {
                let solved = vector[last] / values[nnz - 1];
                vector[last] = solved;
                for index in 0..nnz - 1 {
                    vector[columns[index]] -= values[index] * solved;
                }
            }
            row -= 1;
        }

        // Forward substitution through L, with the same fused supernode
        // conditions used by the upstream sparse solve.
        let mut row = 0;
        while row < self.newton_cols.len() {
            let columns = &self.newton_cols[row];
            let values = &self.newton_values[row];
            let nnz = columns.len();
            let two_rows = row + 1 < self.newton_cols.len()
                && self.newton_cols[row + 1].len() == nnz + 1
                && self.newton_cols[row + 1][nnz - 1] == row;
            let three_rows = two_rows
                && row + 2 < self.newton_cols.len()
                && self.newton_cols[row + 2].len() == nnz + 2
                && self.newton_cols[row + 2][nnz - 1] == row;
            if three_rows {
                let row1 = &self.newton_values[row + 1];
                let row2 = &self.newton_values[row + 2];
                let off_diagonal = nnz - 1;
                let mut sum0 = 0.;
                let mut sum1 = 0.;
                let mut sum2 = 0.;
                for index in 0..off_diagonal {
                    let column = columns[index];
                    let value = vector[column];
                    sum0 += values[index] * value;
                    sum1 += row1[index] * value;
                    sum2 += row2[index] * value;
                }
                vector[row] = (vector[row] - sum0) / values[off_diagonal];
                vector[row + 1] = (vector[row + 1] - sum1 - row1[off_diagonal] * vector[row])
                    / row1[off_diagonal + 1];
                vector[row + 2] = (vector[row + 2]
                    - sum2
                    - row2[off_diagonal] * vector[row]
                    - row2[off_diagonal + 1] * vector[row + 1])
                    / row2[off_diagonal + 2];
                row += 3;
                continue;
            }
            if two_rows {
                let row1 = &self.newton_values[row + 1];
                let off_diagonal = nnz - 1;
                let mut sum0 = 0.;
                let mut sum1 = 0.;
                for index in 0..off_diagonal {
                    let column = columns[index];
                    let value = vector[column];
                    sum0 += values[index] * value;
                    sum1 += row1[index] * value;
                }
                vector[row] = (vector[row] - sum0) / values[off_diagonal];
                vector[row + 1] = (vector[row + 1] - sum1 - row1[off_diagonal] * vector[row])
                    / row1[off_diagonal + 1];
                row += 2;
                continue;
            }
            let last = nnz - 1;
            let mut coefficients = vec![0.; vector.len()];
            for index in 0..last {
                coefficients[columns[index]] = values[index];
            }
            let dot =
                super::mujoco_sparse_dot(columns[..last].iter().copied(), &coefficients, vector);
            vector[row] = (vector[row] - dot) / values[last];
            row += 1;
        }

        #[cfg(all(test, feature = "native-bindings"))]
        if let Some(input) = input {
            native_ffi_tests::trace_solve_difference(
                &self.newton_cols,
                &self.newton_values,
                &input,
                vector,
            );
        }
    }
}

fn reverse_factor_supernode_width(
    row: usize,
    symbolic_width: usize,
    columns: &[Vec<usize>],
    transpose: &[Vec<usize>],
    hessian_rows: &[Vec<usize>],
) -> usize {
    let row_width = columns[row].len();
    let no_fill =
        hessian_rows[row].len() >= row_width && hessian_rows[row].get(row_width - 1) == Some(&row);

    // MuJoCo factors a leaf with a complete input row directly, even when
    // symbolic analysis marked it as the top of a larger supernode. This
    // changes the next reverse-pass boundary and the update grouping below it.
    if transpose[row].len() == 1 && no_fill {
        1
    } else {
        symbolic_width
    }
}

fn factor_supernode(
    row: usize,
    size: usize,
    columns: &[Vec<usize>],
    transpose: &[Vec<usize>],
    hessian_rows: &[Vec<usize>],
    hessian: &DMatrix<f64>,
    values: &mut [Vec<f64>],
) -> Result<(), String> {
    let width = values[row].len();
    let mut dense = vec![0.; columns.len()];
    let mut used_dense = false;
    for offset in 0..size {
        let target_row = row - offset;
        let row_width = width - offset;
        let source_columns = &hessian_rows[target_row];
        let has_no_fill =
            source_columns.len() >= row_width && source_columns[row_width - 1] == target_row;
        if has_no_fill {
            for (index, &column) in columns[target_row].iter().enumerate() {
                if column <= target_row {
                    values[target_row][index] = hessian[(target_row, column)];
                }
            }
        } else if size == 1 {
            values[target_row].fill(0.);
            for &column in source_columns
                .iter()
                .take_while(|&&column| column <= target_row)
            {
                dense[column] = hessian[(target_row, column)];
            }
            used_dense = true;
        } else {
            for &column in source_columns
                .iter()
                .take_while(|&&column| column <= target_row)
            {
                dense[column] = hessian[(target_row, column)];
            }
            for (index, &column) in columns[target_row].iter().enumerate() {
                values[target_row][index] = dense[column];
                dense[column] = 0.;
            }
        }
    }
    trace_factor_row80("initialize", row, size, width, 0, false, 0, &values[row]);
    for offset in 1..size {
        trace_factor_row80(
            "initialize_target",
            row - offset,
            1,
            width - offset,
            0,
            false,
            0,
            &values[row - offset],
        );
    }

    let max_batch = if size == 3 { 3 } else { 4 };
    let mut k = 1;
    while k < transpose[row].len() {
        let first_descendant = transpose[row][k];
        let Some(first_scale_index) = columns[first_descendant].binary_search(&row).ok() else {
            k += 1;
            continue;
        };
        let num_columns = first_scale_index + 1;
        let is_suffix = columns[row][width - num_columns] == columns[first_descendant][0];
        let mut descendants = [0; 4];
        let mut scale_indices = [0; 4];
        descendants[0] = first_descendant;
        scale_indices[0] = first_scale_index;
        let mut batch_len = 1;

        // Match mju_cholFactorNumeric's bounded descendant batching. Apart
        // from reducing loop overhead, this preserves the same update grouping
        // for each target entry as the native suffix and scatter kernels.
        if is_suffix || size == 1 {
            while k + batch_len < transpose[row].len() && batch_len < max_batch {
                let next_descendant = transpose[row][k + batch_len];
                let Some(next_scale_index) = columns[next_descendant].binary_search(&row).ok()
                else {
                    break;
                };
                let next_num_columns = next_scale_index + 1;
                if next_num_columns != num_columns {
                    break;
                }
                if is_suffix {
                    if columns[next_descendant][0] != columns[first_descendant][0] {
                        break;
                    }
                } else {
                    let previous_descendant = descendants[batch_len - 1];
                    let (high, low) = if next_descendant > previous_descendant {
                        (next_descendant, previous_descendant)
                    } else {
                        (previous_descendant, next_descendant)
                    };
                    let low_nnz = columns[low].len();
                    if low_nnz >= columns[high].len()
                        || columns[high].get(low_nnz - 1) != Some(&low)
                    {
                        break;
                    }
                }
                descendants[batch_len] = next_descendant;
                scale_indices[batch_len] = next_scale_index;
                batch_len += 1;
            }
        }

        let descendants = &descendants[..batch_len];
        let scale_indices = &scale_indices[..batch_len];
        for offset in 0..size {
            for (&descendant, &scale_index) in descendants.iter().zip(scale_indices) {
                debug_assert_eq!(
                    columns[descendant][scale_index - offset],
                    row - offset,
                    "supernode descendant factor columns must be contiguous"
                );
            }
        }
        if is_suffix {
            let base = width - num_columns;
            let leading_columns = num_columns - (size - 1);
            for offset in 0..size {
                let target_row = row - offset;
                for index in 0..leading_columns {
                    let target_index = base + index;
                    let mut target = values[target_row][target_index];
                    for (descendant, &scale_index) in descendants.iter().zip(scale_indices) {
                        target -=
                            values[*descendant][scale_index - offset] * values[*descendant][index];
                    }
                    values[target_row][target_index] = target;
                }
            }
            // The supernode's final columns form a triangular tail: each is
            // present in fewer rows than the leading shared columns.
            for tail in 0..size - 1 {
                let index = leading_columns + tail;
                let target_index = base + index;
                let mut target = values[row][target_index];
                for (descendant, &scale_index) in descendants.iter().zip(scale_indices) {
                    target -= values[*descendant][scale_index] * values[*descendant][index];
                }
                values[row][target_index] = target;
                if tail == 0 && size == 3 {
                    let mut target = values[row - 1][target_index];
                    for (descendant, &scale_index) in descendants.iter().zip(scale_indices) {
                        target -= values[*descendant][scale_index - 1] * values[*descendant][index];
                    }
                    values[row - 1][target_index] = target;
                }
            }
        } else {
            used_dense = true;
            for index in 0..num_columns {
                let column = columns[first_descendant][index];
                let mut accumulator = dense[column];
                for (descendant, &scale_index) in descendants.iter().zip(scale_indices) {
                    accumulator -= values[*descendant][scale_index] * values[*descendant][index];
                }
                dense[column] = accumulator;
            }
        }
        trace_factor_row80(
            "descendant",
            row,
            size,
            width,
            batch_len,
            is_suffix,
            k,
            &values[row],
        );
        for offset in 1..size {
            trace_factor_row80(
                "descendant_target",
                row - offset,
                1,
                width - offset,
                batch_len,
                is_suffix,
                k,
                &values[row - offset],
            );
        }
        k += batch_len;
    }

    if used_dense {
        for offset in 0..size {
            let target_row = row - offset;
            if offset > 0 {
                for &descendant in transpose[row].iter().skip(1) {
                    let Some(top_scale_index) = columns[descendant].binary_search(&row).ok() else {
                        continue;
                    };
                    let num_columns = top_scale_index + 1;
                    let is_suffix = columns[row][width - num_columns] == columns[descendant][0];
                    if !is_suffix {
                        let scale = values[descendant][top_scale_index - offset];
                        for index in 0..num_columns - offset {
                            let column = columns[descendant][index];
                            dense[column] -= scale * values[descendant][index];
                        }
                    }
                }
            }
            for (index, &column) in columns[target_row].iter().enumerate() {
                values[target_row][index] += dense[column];
                dense[column] = 0.;
            }
        }
    }
    trace_factor_row80("flush", row, size, width, 0, false, 0, &values[row]);
    for offset in 1..size {
        trace_factor_row80(
            "flush_target",
            row - offset,
            1,
            width - offset,
            0,
            false,
            0,
            &values[row - offset],
        );
    }

    let off_diagonal_width = width - size;
    for offset in 0..size {
        let target_row = row - offset;
        let row_width = width - offset;
        let diagonal_index = row_width - 1;
        let mut diagonal = values[target_row][diagonal_index];
        if !diagonal.is_finite() {
            return Err("MuJoCo Newton Hessian is singular".into());
        }
        if diagonal < 1e-15 {
            diagonal = 1e-15;
            values[target_row][..diagonal_index].fill(0.);
        }
        let diagonal_root = diagonal.sqrt();
        let inverse_root = 1. / diagonal_root;
        let mut within = [0.; 3];
        for index in offset + 1..size {
            let factor_index = width - 1 - index;
            values[target_row][factor_index] *= inverse_root;
            within[index] = values[target_row][factor_index];
        }
        for index in 0..off_diagonal_width {
            let entry = values[target_row][index] * inverse_root;
            values[target_row][index] = entry;
            if offset + 1 < size {
                values[row - offset - 1][index] -= within[offset + 1] * entry;
            }
            if offset + 2 < size {
                values[row - offset - 2][index] -= within[offset + 2] * entry;
            }
        }
        for first in offset + 1..size {
            for second in first..size {
                let target = row - first;
                let factor_index = width - 1 - second;
                values[target][factor_index] -= within[first] * within[second];
            }
        }
        values[target_row][diagonal_index] = diagonal_root;
        trace_factor_row80(
            "factor_target",
            target_row,
            1,
            row_width,
            0,
            false,
            0,
            &values[target_row],
        );
        if offset == 0 {
            trace_factor_row80("factor", row, size, width, 0, false, 0, &values[row]);
        }
    }
    Ok(())
}

#[cfg(test)]
fn trace_factor_row80(
    stage: &str,
    row: usize,
    size: usize,
    width: usize,
    batch: usize,
    suffix: bool,
    k: usize,
    values: &[f64],
) {
    if !(79..=80).contains(&row) || std::env::var_os("MUJOCO_TRACE_CHOL_ROW80").is_none() {
        return;
    }
    eprintln!(
        "TRACE_RUST_CHOL\t{stage}\tr={row}\tns={size}\tnnz={width}\tbatch={batch}\tsuffix={suffix}\tk={k}\t{:?}",
        values
    );
}

#[cfg(not(test))]
#[inline(always)]
fn trace_factor_row80(
    _: &str,
    _: usize,
    _: usize,
    _: usize,
    _: usize,
    _: bool,
    _: usize,
    _: &[f64],
) {
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_factor_splits_complete_leaf_from_symbolic_supernode() {
        let columns = vec![vec![0], vec![0, 1], vec![1, 2], vec![0, 1, 2, 3]];
        let transpose = vec![vec![0, 1], vec![1, 2, 3], vec![2, 3], vec![3]];
        let hessian_rows = columns.clone();

        assert_eq!(
            reverse_factor_supernode_width(3, 3, &columns, &transpose, &hessian_rows),
            1
        );
        assert_eq!(
            reverse_factor_supernode_width(2, 2, &columns, &transpose, &hessian_rows),
            2
        );
    }

    #[test]
    fn inertia_profile_keeps_fill_and_matches_the_dense_solve() {
        let mut profile = InertiaFactor::default();
        for rows in [
            [
                5., 0., 1., 0., 0., 4., 1., 2., 1., 1., 3., 0., 0., 2., 0., 8.,
            ],
            [
                8., 0., 0., 1., 0., 3., 0., 0., 0., 0., 4., 0., 1., 0., 0., 6.,
            ],
            [
                10., 0., 0., 0., 0., 2., 0., 0., 0., 0., 3., 0., 0., 0., 0., 7.,
            ],
        ] {
            let mut actual = DMatrix::from_row_slice(4, 4, &rows);
            let mut expected = actual.clone();
            profile.factor_physical(&mut actual, 4).unwrap();
            dense_factor(&mut expected);
            assert_eq!(actual, expected);
            for i in 0..4 {
                let mut rhs = [0.; 4];
                rhs[i] = 1.;
                let mut dense = rhs;
                profile.solve(&actual, &mut rhs);
                dense_solve(&expected, &mut dense);
                for (j, (&actual, expected)) in rhs.iter().zip(dense).enumerate() {
                    if profile.first[j] == j && profile.below[j].is_empty() {
                        let expected = if i == j { rows[5 * j].recip() } else { 0. };
                        assert_eq!(actual, expected);
                    } else {
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_reverse_factor_matches_dense_solve_with_fill() {
        let rows = [
            5., 0., 1., 0., 0., 4., 1., 2., 1., 1., 3., 0., 0., 2., 0., 8.,
        ];
        let original = DMatrix::from_row_slice(4, 4, &rows);
        let mut hessian = original.clone();
        let mut factor = InertiaFactor::default();
        factor.factor_newton(&mut hessian, 4).unwrap();
        let mut actual = [1., 2., 3., 4.];
        factor.solve(&hessian, &mut actual);
        let expected = original
            .lu()
            .solve(&nalgebra::DVector::from_vec(vec![1., 2., 3., 4.]))
            .unwrap();
        for (actual, expected) in actual.into_iter().zip(expected.iter()) {
            assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        }
    }

    #[test]
    fn sparse_reverse_factor_matches_dense_solve_with_supernodes() {
        let rows = [
            6., 1., 1., 1., 1., 5., 1., 1., 1., 1., 4., 1., 1., 1., 1., 8.,
        ];
        let original = DMatrix::from_row_slice(4, 4, &rows);
        let mut hessian = original.clone();
        let mut factor = InertiaFactor::default();
        factor.factor_newton(&mut hessian, 4).unwrap();
        assert_eq!(factor.newton_supernodes[3], 3);
        let mut actual = [1., 2., 3., 4.];
        factor.solve(&hessian, &mut actual);
        let expected = original
            .lu()
            .solve(&nalgebra::DVector::from_vec(vec![1., 2., 3., 4.]))
            .unwrap();
        for (actual, expected) in actual.into_iter().zip(expected.iter()) {
            assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        }
    }

    #[test]
    fn explicit_structural_pattern_keeps_zero_hessian_couplings() {
        let mut hessian = DMatrix::from_diagonal_element(3, 3, 4.);
        let mut factor = InertiaFactor::default();
        let pattern = vec![vec![0], vec![1], vec![0, 2]];
        factor
            .factor_newton_with_pattern(&mut hessian, 3, Some(&pattern))
            .unwrap();
        assert_eq!(factor.newton_cols, pattern);
    }

    #[test]
    fn additional_mass_coupling_preserves_structural_zero_for_rank_update() {
        let mut hessian = DMatrix::from_diagonal_element(3, 3, 4.);
        hessian[(1, 0)] = 0.25;
        hessian[(0, 1)] = 0.25;
        let mut factor = InertiaFactor::default();
        factor
            .factor_newton_with_pattern(&mut hessian, 3, Some(&[vec![0], vec![1], vec![0, 2]]))
            .unwrap();
        assert_eq!(factor.newton_cols, [vec![0], vec![0, 1], vec![0, 2]]);
    }

    #[test]
    fn incomplete_structural_pattern_includes_realized_couplings() {
        let mut original = DMatrix::from_diagonal_element(2, 2, 3.);
        original[(1, 0)] = 0.25;
        original[(0, 1)] = 0.25;
        let mut expected_hessian = original.clone();
        let mut actual_hessian = original;
        let mut expected = InertiaFactor::default();
        let mut actual = InertiaFactor::default();
        expected.factor_newton(&mut expected_hessian, 2).unwrap();
        actual
            .factor_newton_with_pattern(&mut actual_hessian, 2, Some(&[vec![0], vec![1]]))
            .unwrap();
        assert_eq!(actual.newton_cols, expected.newton_cols);
        assert_eq!(actual.newton_values, expected.newton_values);
    }

    #[test]
    fn sparse_reverse_factor_handles_supernode_with_non_suffix_fill() {
        let mut original = DMatrix::identity(6, 6) * 10.;
        for (row, column) in [
            (3, 0),
            (3, 2),
            (4, 0),
            (4, 2),
            (4, 3),
            (5, 0),
            (5, 2),
            (5, 3),
            (5, 4),
        ] {
            original[(row, column)] = 1.;
            original[(column, row)] = 1.;
        }
        let mut hessian = original.clone();
        let mut factor = InertiaFactor::default();
        factor.factor_newton(&mut hessian, 6).unwrap();
        assert_eq!(factor.newton_supernodes[5], 3);
        let mut actual = [1., 2., 3., 4., 5., 6.];
        factor.solve(&hessian, &mut actual);
        let expected = original
            .lu()
            .solve(&nalgebra::DVector::from_vec(vec![1., 2., 3., 4., 5., 6.]))
            .unwrap();
        for (actual, expected) in actual.into_iter().zip(expected.iter()) {
            assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        }
    }

    fn dense_factor(matrix: &mut DMatrix<f64>) {
        for i in 0..matrix.nrows() {
            for j in 0..=i {
                let mut value = matrix[(i, j)];
                for k in 0..j {
                    value -= matrix[(i, k)] * matrix[(j, k)];
                }
                matrix[(i, j)] = if i == j {
                    value.sqrt()
                } else {
                    value / matrix[(j, j)]
                };
            }
        }
    }

    fn dense_solve(matrix: &DMatrix<f64>, vector: &mut [f64]) {
        for i in 0..vector.len() {
            let correction = (0..i).map(|k| matrix[(i, k)] * vector[k]).sum::<f64>();
            vector[i] = (vector[i] - correction) / matrix[(i, i)];
        }
        for i in (0..vector.len()).rev() {
            let correction = (i + 1..vector.len())
                .map(|k| matrix[(k, i)] * vector[k])
                .sum::<f64>();
            vector[i] = (vector[i] - correction) / matrix[(i, i)];
        }
    }
}

#[cfg(all(test, feature = "native-bindings"))]
mod native_ffi_tests {
    use super::InertiaFactor;
    use nalgebra::DMatrix;
    use std::{env, ffi::c_void, path::Path};

    type Symbolic = unsafe extern "C" fn(
        *mut i32,
        *mut i32,
        *mut i32,
        *mut i32,
        *mut i32,
        *mut i32,
        *mut i32,
        *mut i32,
        *const i32,
        *const i32,
        *const i32,
        i32,
        *mut c_void,
    ) -> i32;
    type Numeric = unsafe extern "C" fn(
        *mut f64,
        i32,
        f64,
        *const i32,
        *const i32,
        *const i32,
        *const i32,
        *const i32,
        *const i32,
        *const i32,
        *const i32,
        *const f64,
        *const i32,
        *const i32,
        *const i32,
        *mut f64,
    ) -> i32;
    type SparseSolve = unsafe extern "C" fn(
        *mut f64,
        *const f64,
        *const f64,
        i32,
        *const i32,
        *const i32,
        *const i32,
    );
    type LdSolve = unsafe extern "C" fn(
        *mut f64,
        *const f64,
        *const f64,
        i32,
        i32,
        *const i32,
        *const i32,
        *const i32,
        *const i32,
    );

    #[test]
    fn sparse_ldlt_solve_matches_upstream_kernel() {
        use crate::dynamics::reference_solve_ldlt;

        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        if !Path::new(&path).is_file() {
            return;
        }
        let library = unsafe { libloading::Library::new(path) }.unwrap();
        let solve: LdSolve = unsafe { *library.get(b"mj_solveLD\0").unwrap() };

        // A branching sparse tree exercises multiple descendant updates and
        // the row-wise sparse dot reduction in the forward substitution.
        let row_adr = [0_i32, 1, 3, 6, 8];
        let row_nnz = [1_i32, 2, 3, 2, 2];
        let columns = [0_i32, 0, 1, 0, 1, 2, 1, 3, 2, 4];
        let qld = [1.0, 0.125, 1.0, -0.25, 0.375, 1.0, 0.2, 1.0, -0.3, 1.0];
        let inverse_diagonal = [0.8, 1.25, 0.625, 1.1, 0.9];
        let row_adr_usize = [0, 1, 3, 6, 8, 10];
        let columns_usize = [0, 0, 1, 0, 1, 2, 1, 3, 2, 4];
        let mut rust = vec![
            0.75, -1.25, 2.0, 0.125, -0.5, // mixed signs
            1.0, 1.0, 1.0, 1.0, 1.0, // equal values
            1e-12, -1e12, 3e-8, 4e8, -0.25, // wide dynamic range
        ];
        let mut upstream = rust.clone();
        for rhs in rust.chunks_exact_mut(5) {
            reference_solve_ldlt(&row_adr_usize, &columns_usize, &qld, &inverse_diagonal, rhs);
        }
        unsafe {
            solve(
                upstream.as_mut_ptr(),
                qld.as_ptr(),
                inverse_diagonal.as_ptr(),
                5,
                3,
                row_nnz.as_ptr(),
                row_adr.as_ptr(),
                columns.as_ptr(),
                std::ptr::null(),
            );
        }
        for (index, (actual, expected)) in upstream.iter().zip(rust).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "LDL solve differs at {index}: upstream={actual:.17e}, Rust={expected:.17e}"
            );
        }
    }

    pub(super) fn trace_solve_difference(
        columns: &[Vec<usize>],
        values: &[Vec<f64>],
        input: &[f64],
        rust_result: &[f64],
    ) {
        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        if !Path::new(&path).is_file() {
            return;
        }
        let library = unsafe { libloading::Library::new(path) }.unwrap();
        let solve: SparseSolve = unsafe { *library.get(b"mju_cholSolveSparse\0").unwrap() };
        let n = columns.len();
        let mut rownnz = Vec::with_capacity(n);
        let mut rowadr = Vec::with_capacity(n);
        let mut colind = Vec::new();
        let mut factor = Vec::new();
        for row in 0..n {
            rowadr.push(colind.len() as i32);
            rownnz.push(columns[row].len() as i32);
            colind.extend(columns[row].iter().map(|&column| column as i32));
            factor.extend_from_slice(&values[row]);
        }
        let mut native_result = vec![0.; n];
        unsafe {
            solve(
                native_result.as_mut_ptr(),
                factor.as_ptr(),
                input.as_ptr(),
                n as i32,
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
            );
        }
        let maximum = native_result
            .iter()
            .zip(rust_result)
            .enumerate()
            .map(|(index, (&native, &rust))| (index, (native - rust).abs(), native, rust))
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .unwrap_or((0, 0., 0., 0.));
        println!(
            "PARITY_DETAIL_NATIVE_SOLVE_DIFF\tmax {:.17e} at {} native {:.17e} Rust {:.17e}",
            maximum.1, maximum.0, maximum.2, maximum.3
        );
    }

    pub(super) fn trace_factor_difference(
        hessian: &DMatrix<f64>,
        rust_columns: &[Vec<usize>],
        hessian_lower_rows: &[Vec<usize>],
        rust_values: &[Vec<f64>],
        rust_supernodes: &[usize],
        rust_transpose: &[Vec<usize>],
        merge_details: &[(bool, bool, bool, usize, usize)],
    ) {
        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        if !Path::new(&path).is_file() {
            return;
        }
        let library = unsafe { libloading::Library::new(path) }.unwrap();
        let symbolic: Symbolic = unsafe { *library.get(b"mju_cholFactorSymbolic\0").unwrap() };
        let numeric: Numeric = unsafe { *library.get(b"mju_cholFactorNumeric\0").unwrap() };
        let n = hessian.nrows();
        let mut rownnz = Vec::with_capacity(n);
        let mut rowadr = Vec::with_capacity(n);
        let mut colind = Vec::new();
        let mut h_values = Vec::new();
        for row in 0..n {
            rowadr.push(colind.len() as i32);
            for column in 0..n {
                let (lower_row, lower_column) = if row >= column {
                    (row, column)
                } else {
                    (column, row)
                };
                if hessian_lower_rows[lower_row]
                    .binary_search(&lower_column)
                    .is_ok()
                {
                    colind.push(column as i32);
                    h_values.push(hessian[(row, column)]);
                }
            }
            rownnz.push(colind.len() as i32 - rowadr[row]);
        }

        let mut l_rownnz = vec![0; n];
        let mut l_rowadr = vec![0; n];
        let mut lt_rownnz = vec![0; n];
        let mut lt_rowadr = vec![0; n];
        let count = unsafe {
            symbolic(
                std::ptr::null_mut(),
                l_rownnz.as_mut_ptr(),
                l_rowadr.as_mut_ptr(),
                std::ptr::null_mut(),
                lt_rownnz.as_mut_ptr(),
                lt_rowadr.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                n as i32,
                std::ptr::null_mut(),
            )
        };
        assert!(count > 0);
        let l_nnz = l_rownnz.iter().map(|&count| count as usize).sum::<usize>();
        let lt_nnz = lt_rownnz.iter().map(|&count| count as usize).sum::<usize>();
        let mut l_colind = vec![0; l_nnz];
        let mut lt_colind = vec![0; lt_nnz];
        let mut lt_map = vec![0; lt_nnz];
        let mut supernodes = vec![0; n];
        let filled = unsafe {
            symbolic(
                l_colind.as_mut_ptr(),
                l_rownnz.as_mut_ptr(),
                l_rowadr.as_mut_ptr(),
                lt_colind.as_mut_ptr(),
                lt_rownnz.as_mut_ptr(),
                lt_rowadr.as_mut_ptr(),
                lt_map.as_mut_ptr(),
                supernodes.as_mut_ptr(),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                n as i32,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(filled, 0);
        let mut native_values = vec![0.; l_nnz];
        let mut scratch = vec![0.; n];
        let rank = unsafe {
            numeric(
                native_values.as_mut_ptr(),
                n as i32,
                1e-15,
                l_rownnz.as_ptr(),
                l_rowadr.as_ptr(),
                l_colind.as_ptr(),
                lt_rownnz.as_ptr(),
                lt_rowadr.as_ptr(),
                lt_colind.as_ptr(),
                lt_map.as_ptr(),
                supernodes.as_ptr(),
                h_values.as_ptr(),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                scratch.as_mut_ptr(),
            )
        };
        assert_eq!(rank, n as i32);

        let mut maximum = (0., 0, 0, 0., 0.);
        let mut first_mismatch = None;
        let mut reverse_first_mismatch = None;
        let mut pattern_mismatches = 0;
        for row in 0..n {
            let start = l_rowadr[row] as usize;
            let end = start + l_rownnz[row] as usize;
            let native_columns = &l_colind[start..end];
            if native_columns.len() != rust_columns[row].len()
                || native_columns
                    .iter()
                    .zip(&rust_columns[row])
                    .any(|(&native, &rust)| native as usize != rust)
            {
                pattern_mismatches += 1;
                continue;
            }
            for (column_index, (&native, &rust)) in native_values[start..end]
                .iter()
                .zip(&rust_values[row])
                .enumerate()
            {
                let error = (native - rust).abs();
                if error != 0. && first_mismatch.is_none() {
                    first_mismatch =
                        Some((row, native_columns[column_index] as usize, native, rust));
                }
                if error != 0. {
                    reverse_first_mismatch =
                        Some((row, native_columns[column_index] as usize, native, rust));
                }
                if error > maximum.0 {
                    maximum = (
                        error,
                        row,
                        native_columns[column_index] as usize,
                        native,
                        rust,
                    );
                }
            }
        }
        let transpose_mismatches = (0..n)
            .filter(|&row| {
                let start = lt_rowadr[row] as usize;
                let end = start + lt_rownnz[row] as usize;
                lt_colind[start..end]
                    .iter()
                    .map(|&column| column as usize)
                    .ne(rust_transpose[row].iter().copied())
            })
            .collect::<Vec<_>>();
        let mut transpose_map_mismatches = Vec::new();
        for row in 0..n {
            let start = lt_rowadr[row] as usize;
            for offset in 0..lt_rownnz[row] as usize {
                let descendant = lt_colind[start + offset] as usize;
                if let Ok(local) = rust_columns[descendant].binary_search(&row) {
                    let expected = l_rowadr[descendant] as usize + local;
                    let actual = lt_map[start + offset] as usize;
                    if actual != expected {
                        transpose_map_mismatches.push((row, descendant, actual, expected));
                    }
                }
            }
        }
        let supernode_mismatch_rows = supernodes
            .iter()
            .zip(rust_supernodes)
            .enumerate()
            .filter_map(|(row, (native, rust))| {
                (*native as usize != *rust).then_some((row, *native, *rust))
            })
            .collect::<Vec<_>>();
        if env::var_os("MUJOCO_TRACE_CHOL_ROW80").is_some() {
            eprintln!(
                "TRACE_NATIVE_CHOL_SUPERNODES\t{:?}",
                (77..n)
                    .map(|row| (row, supernodes[row]))
                    .collect::<Vec<_>>()
            );
        }
        if let Some((row, _, native, rust)) = reverse_first_mismatch {
            let start = lt_rowadr[row] as usize;
            let end = start + lt_rownnz[row] as usize;
            println!(
                "PARITY_DETAIL_NATIVE_FACTOR_FIRST_ROW\trow={row}\tnative/rust={native:.17e}/{rust:.17e}\tsupernode={}\tLcols={:?}\tLTdesc={:?}",
                supernodes[row],
                &rust_columns[row],
                &lt_colind[start..end]
            );
            let descendants = &lt_colind[start + 1..end];
            let row_values = |values: &[f64], address: usize, count: usize| {
                values[address..address + count]
                    .iter()
                    .map(|value| format!("{value:.17e}"))
                    .collect::<Vec<_>>()
            };
            println!(
                "PARITY_DETAIL_NATIVE_FACTOR_ROW_VALUES\trow={row}\tnative={:?}\tRust={:?}\tdescendants={:?}",
                row_values(
                    &native_values,
                    l_rowadr[row] as usize,
                    l_rownnz[row] as usize
                ),
                rust_values[row],
                descendants
                    .iter()
                    .map(|&descendant| {
                        let descendant = descendant as usize;
                        (
                            descendant,
                            row_values(
                                &native_values,
                                l_rowadr[descendant] as usize,
                                l_rownnz[descendant] as usize,
                            ),
                            rust_values[descendant]
                                .iter()
                                .map(|value| format!("{value:.17e}"))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect::<Vec<_>>()
            );
        }
        for &(row, native, rust) in &supernode_mismatch_rows {
            if native == 2 {
                println!(
                    "PARITY_DETAIL_RUST_SUPERNODE_MERGE\trow {row}\t{:?}",
                    merge_details[row]
                );
                println!(
                    "PARITY_DETAIL_NATIVE_SUPERNODE_COLUMNS\trow {row}\tnative 2/Rust {rust}\tupper {:?}\tlower {:?}",
                    rust_columns[row],
                    rust_columns[row - 1]
                );
            }
        }
        println!(
            "PARITY_DETAIL_NATIVE_FACTOR_DIFF\tpattern_rows {pattern_mismatches}/{n}\ttranspose_rows {:?}\ttranspose_map {:?}\tsupernodes {supernode_mismatch_rows:?}\tfirst {first_mismatch:?}\treverse_first {reverse_first_mismatch:?}\tmax {:.17e} at ({},{}) native {:.17e} Rust {:.17e}",
            transpose_mismatches,
            transpose_map_mismatches,
            maximum.0,
            maximum.1,
            maximum.2,
            maximum.3,
            maximum.4
        );
        assert_eq!(
            pattern_mismatches, 0,
            "native/Rust Cholesky pattern differs"
        );
        assert!(
            transpose_mismatches.is_empty(),
            "native/Rust Cholesky transpose pattern differs: {transpose_mismatches:?}"
        );
        assert!(
            transpose_map_mismatches.is_empty(),
            "native/Rust Cholesky transpose map differs: {transpose_map_mismatches:?}"
        );
        assert!(
            supernode_mismatch_rows.is_empty(),
            "native/Rust Cholesky supernodes differ: {supernode_mismatch_rows:?}"
        );
        assert!(
            maximum.0 <= 1e-12 * maximum.3.abs().max(maximum.4.abs()).max(1.),
            "native/Rust Cholesky numeric factor exceeds tolerance: {maximum:?}"
        );
    }

    #[test]
    fn reverse_cholesky_factor_and_solve_match_upstream_ffi() {
        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        if !Path::new(&path).is_file() {
            return;
        }
        let library = unsafe { libloading::Library::new(path) }.unwrap();
        let symbolic: Symbolic = unsafe { *library.get(b"mju_cholFactorSymbolic\0").unwrap() };
        let numeric: Numeric = unsafe { *library.get(b"mju_cholFactorNumeric\0").unwrap() };
        let solve: SparseSolve = unsafe { *library.get(b"mju_cholSolveSparse\0").unwrap() };

        let dense = DMatrix::from_fn(12, 12, |row, column| {
            if row == column {
                8. + row as f64 * 0.25
            } else {
                let (low, high) = (row.min(column), row.max(column));
                (((low * 17 + high * 11 + low * high) % 19) as f64 - 9.) * 0.01
            }
        });
        compare_factor_and_solve(&dense, symbolic, numeric, solve);

        let mut sparse = DMatrix::identity(9, 9) * 12.;
        for (row, column, value) in [
            (3, 0, 0.4),
            (3, 2, -0.3),
            (4, 0, 0.2),
            (4, 2, 0.5),
            (4, 3, -0.4),
            (5, 0, -0.1),
            (5, 2, 0.6),
            (5, 3, 0.2),
            (5, 4, 0.3),
            (6, 1, 0.5),
            (7, 1, -0.4),
            (7, 6, 0.7),
            (8, 0, 0.2),
            (8, 5, -0.3),
        ] {
            sparse[(row, column)] = value;
            sparse[(column, row)] = value;
        }
        compare_factor_and_solve(&sparse, symbolic, numeric, solve);
    }

    #[test]
    fn dense_cholesky_rank_updates_match_upstream() {
        type Update = unsafe extern "C" fn(*mut f64, *mut f64, i32, i32) -> i32;
        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        let library = unsafe { libloading::Library::new(path) }.unwrap();
        let update: Update = unsafe { *library.get(b"mju_cholUpdate\0").unwrap() };
        let mut native = [1.2, 0., 0., -0.7, 2.3, 0., 0.5, 0.1, 1.8];
        let mut rust = DMatrix::from_row_slice(3, 3, &native);
        for (plus, mut x) in [
            (true, [0.4, -0.15, 0.3]),
            (true, [0., 1.5, -0.31]),
            (false, [0.4, -0.15, 0.3]),
            (false, [5., 0., 0.]),
        ] {
            let mut v = x;
            let rank = unsafe { update(native.as_mut_ptr(), v.as_mut_ptr(), 3, plus as i32) };
            assert_eq!(super::update_dense(&mut rust, &mut x, plus), rank == 3);
            if rank == 3 {
                assert_eq!(rust, DMatrix::from_row_slice(3, 3, &native));
                assert_eq!(x, v);
            }
        }
    }

    #[test]
    fn sparse_cholesky_rank_updates_match_upstream_ffi_bit_for_bit() {
        type SparseUpdate = unsafe extern "C" fn(
            *mut f64,
            *const f64,
            i32,
            i32,
            *const i32,
            *const i32,
            *const i32,
            i32,
            *const i32,
            *mut f64,
        ) -> i32;

        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        if !Path::new(&path).is_file() {
            return;
        }
        let library = unsafe { libloading::Library::new(path) }.unwrap();
        let update: SparseUpdate = unsafe { *library.get(b"mju_cholUpdateSparse\0").unwrap() };

        let size = 9;
        let row_nnz = (1..=size).map(|count| count as i32).collect::<Vec<_>>();
        let mut row_adr = Vec::with_capacity(size);
        let mut columns = Vec::with_capacity(size * (size + 1) / 2);
        let mut rust_values = Vec::with_capacity(size * (size + 1) / 2);
        for row in 0..size {
            row_adr.push(columns.len() as i32);
            for column in 0..=row {
                columns.push(column as i32);
                rust_values.push(if row == column {
                    2. + row as f64 * 0.25
                } else {
                    (((row * 13 + column * 7) % 17) as f64 - 8.) * 0.0125
                });
            }
        }
        let mut native_values = rust_values.clone();
        let mut scratch = vec![0.; size];
        let mut rust_factor = InertiaFactor {
            newton: true,
            newton_cols: (0..size).map(|row| (0..=row).collect::<Vec<_>>()).collect(),
            newton_values: (0..size)
                .map(|row| rust_values[row * (row + 1) / 2..(row + 1) * (row + 2) / 2].to_vec())
                .collect(),
            ..InertiaFactor::default()
        };

        for (update_index, (add, support, seed)) in [
            (true, vec![0, 2, 3, 7], 0.025),
            (true, vec![1, 4, 5, 8], -0.017),
            (false, vec![0, 2, 3, 7], 0.004),
        ]
        .into_iter()
        .enumerate()
        {
            let support_i32 = support
                .iter()
                .map(|&index| index as i32)
                .collect::<Vec<_>>();
            let values = support
                .iter()
                .enumerate()
                .map(|(index, &column)| seed * (column as f64 + index as f64 * 0.375 + 1.))
                .collect::<Vec<_>>();
            let rank = unsafe {
                update(
                    native_values.as_mut_ptr(),
                    values.as_ptr(),
                    size as i32,
                    i32::from(add),
                    row_nnz.as_ptr(),
                    row_adr.as_ptr(),
                    columns.as_ptr(),
                    values.len() as i32,
                    support_i32.as_ptr(),
                    scratch.as_mut_ptr(),
                )
            };
            assert_eq!(rank, size as i32);
            rust_factor
                .update_newton_rank_one(&values, &support, add)
                .unwrap();
            for row in 0..size {
                for column in 0..=row {
                    let index = row_adr[row] as usize + column;
                    let native = native_values[index];
                    let rust = rust_factor.newton_values[row][column];
                    assert_eq!(
                        rust.to_bits(),
                        native.to_bits(),
                        "sparse Cholesky update {update_index} differs at ({row}, {column}): Rust={rust:.17e}, native={native:.17e}"
                    );
                }
            }
        }
    }

    #[test]
    fn structural_zero_cholesky_matches_upstream_ffi() {
        let Some(path) = env::var_os("MUJOCO_CORE_LIBRARY") else {
            return;
        };
        if !Path::new(&path).is_file() {
            return;
        }
        let size = 9;
        let hessian = DMatrix::from_fn(size, size, |row, column| {
            if row == column {
                12. + row as f64 * 0.25
            } else {
                let (low, high) = (row.min(column), row.max(column));
                if (low + high) % 7 == 0 {
                    0.
                } else {
                    (((low * 17 + high * 11 + low * high) % 19) as f64 - 9.) * 0.01
                }
            }
        });
        let structural_rows = (0..size)
            .map(|row| (0..=row).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut factor = InertiaFactor::default();
        let mut rust_hessian = hessian.clone();
        factor
            .factor_newton_with_pattern(&mut rust_hessian, size, Some(&structural_rows))
            .unwrap();
        trace_factor_difference(
            &hessian,
            &factor.newton_cols,
            &structural_rows,
            &factor.newton_values,
            &factor.newton_supernodes,
            &factor.newton_transpose,
            &vec![(false, false, false, 0, 0); size],
        );
    }

    fn compare_factor_and_solve(
        hessian: &DMatrix<f64>,
        symbolic: Symbolic,
        numeric: Numeric,
        solve: SparseSolve,
    ) {
        let n = hessian.nrows();
        let mut rownnz = Vec::with_capacity(n);
        let mut rowadr = Vec::with_capacity(n);
        let mut colind = Vec::new();
        let mut h_values = Vec::new();
        for row in 0..n {
            rowadr.push(colind.len() as i32);
            for column in 0..n {
                if hessian[(row, column)] != 0. || row == column {
                    colind.push(column as i32);
                    h_values.push(hessian[(row, column)]);
                }
            }
            rownnz.push((colind.len() as i32) - rowadr[row]);
        }

        let mut rust_factor = InertiaFactor::default();
        let mut rust_hessian = hessian.clone();
        rust_factor.factor_newton(&mut rust_hessian, n).unwrap();

        let mut l_rownnz = vec![0; n];
        let mut l_rowadr = vec![0; n];
        let mut lt_rownnz = vec![0; n];
        let mut lt_rowadr = vec![0; n];
        let mut lt_colind = vec![0; h_values.len() * n.max(1)];
        let mut lt_map = vec![0; lt_colind.len()];
        let mut l_super = vec![0; n];
        let nnz = unsafe {
            symbolic(
                std::ptr::null_mut(),
                l_rownnz.as_mut_ptr(),
                l_rowadr.as_mut_ptr(),
                lt_colind.as_mut_ptr(),
                lt_rownnz.as_mut_ptr(),
                lt_rowadr.as_mut_ptr(),
                lt_map.as_mut_ptr(),
                l_super.as_mut_ptr(),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                n as i32,
                std::ptr::null_mut(),
            )
        };
        // The first symbolic call only counts L and LT entries. Its transpose
        // buffers are not used, so repeat with correctly sized allocations.
        assert!(nnz > 0);
        let l_nnz = l_rownnz.iter().map(|&count| count as usize).sum::<usize>();
        let lt_nnz = lt_rownnz.iter().map(|&count| count as usize).sum::<usize>();
        let mut l_colind = vec![0; l_nnz];
        lt_colind.resize(lt_nnz, 0);
        lt_map.resize(lt_nnz, 0);
        let filled = unsafe {
            symbolic(
                l_colind.as_mut_ptr(),
                l_rownnz.as_mut_ptr(),
                l_rowadr.as_mut_ptr(),
                lt_colind.as_mut_ptr(),
                lt_rownnz.as_mut_ptr(),
                lt_rowadr.as_mut_ptr(),
                lt_map.as_mut_ptr(),
                l_super.as_mut_ptr(),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                n as i32,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(filled, 0);

        let mut native_values = vec![0.; l_nnz];
        let mut scratch = vec![0.; n];
        let rank = unsafe {
            numeric(
                native_values.as_mut_ptr(),
                n as i32,
                1e-15,
                l_rownnz.as_ptr(),
                l_rowadr.as_ptr(),
                l_colind.as_ptr(),
                lt_rownnz.as_ptr(),
                lt_rowadr.as_ptr(),
                lt_colind.as_ptr(),
                lt_map.as_ptr(),
                l_super.as_ptr(),
                h_values.as_ptr(),
                rownnz.as_ptr(),
                rowadr.as_ptr(),
                colind.as_ptr(),
                scratch.as_mut_ptr(),
            )
        };
        assert_eq!(rank, n as i32);

        for row in 0..n {
            let native_columns =
                &l_colind[l_rowadr[row] as usize..(l_rowadr[row] + l_rownnz[row]) as usize];
            assert_eq!(native_columns.len(), rust_factor.newton_cols[row].len());
            for (&native, &rust) in native_columns.iter().zip(&rust_factor.newton_cols[row]) {
                assert_eq!(native as usize, rust);
            }
            let start = l_rowadr[row] as usize;
            let end = start + l_rownnz[row] as usize;
            for (index, (&native, &rust)) in native_values[start..end]
                .iter()
                .zip(&rust_factor.newton_values[row])
                .enumerate()
            {
                let error = (native - rust).abs();
                assert!(
                    error <= 1e-14 * native.abs().max(rust.abs()).max(1.),
                    "factor mismatch at row {row}, column {}, native {native:.17e}, Rust {rust:.17e}, error {error:.3e}",
                    native_columns[index]
                );
            }
        }

        let rhs = (0..n)
            .map(|index| (index as f64 - n as f64 / 2.) * 0.3)
            .collect::<Vec<_>>();
        let mut native_result = vec![0.; n];
        unsafe {
            solve(
                native_result.as_mut_ptr(),
                native_values.as_ptr(),
                rhs.as_ptr(),
                n as i32,
                l_rownnz.as_ptr(),
                l_rowadr.as_ptr(),
                l_colind.as_ptr(),
            )
        };
        let mut rust_result = rhs;
        rust_factor.solve(&rust_hessian, &mut rust_result);
        for (index, (&native, &rust)) in native_result.iter().zip(&rust_result).enumerate() {
            let error = (native - rust).abs();
            assert!(
                error <= 1e-14 * native.abs().max(rust.abs()).max(1.),
                "solve mismatch at index {index}: native {native:.17e}, Rust {rust:.17e}, error {error:.3e}"
            );
        }
    }
}

// Field-wise `clone_from` lets the Newton solver copy a factor every
// iteration while reusing the destination's allocations.
impl Clone for InertiaFactor {
    fn clone(&self) -> Self {
        Self {
            first: self.first.clone(),
            below: self.below.clone(),
            inverse_diagonal: self.inverse_diagonal.clone(),
            row_values: self.row_values.clone(),
            physical_diagonal: self.physical_diagonal,
            reverse_ldlt: self.reverse_ldlt,
            newton: self.newton,
            newton_dense: self.newton_dense,
            newton_cols: self.newton_cols.clone(),
            newton_values: self.newton_values.clone(),
            newton_transpose: self.newton_transpose.clone(),
            newton_supernodes: self.newton_supernodes.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.first.clone_from(&source.first);
        self.below.clone_from(&source.below);
        self.inverse_diagonal.clone_from(&source.inverse_diagonal);
        self.row_values.clone_from(&source.row_values);
        self.physical_diagonal = source.physical_diagonal;
        self.reverse_ldlt = source.reverse_ldlt;
        self.newton = source.newton;
        self.newton_dense = source.newton_dense;
        self.newton_cols.clone_from(&source.newton_cols);
        self.newton_values.clone_from(&source.newton_values);
        self.newton_transpose.clone_from(&source.newton_transpose);
        self.newton_supernodes.clone_from(&source.newton_supernodes);
    }
}
