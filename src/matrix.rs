use rand::RngExt;

#[derive(Debug, PartialEq, Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    matrix: Vec<f32>,
}

#[derive(Debug, PartialEq)]
pub enum MatrixError {
    ShapeMismatch {
        expected: usize,
        got: usize,
    },
    IndexOutOfBounds {
        row: usize,
        col: usize,
        rows: usize,
        cols: usize,
    },
    MultiplicationRuleError {
        left: (usize, usize),
        right: (usize, usize),
    },
    ShapeMismatchElementwise {
        left: (usize, usize),
        right: (usize, usize),
    },
}

impl Matrix {
    pub fn new(row: usize, col: usize) -> Self {
        Matrix {
            rows: row,
            cols: col,
            matrix: vec![0.0; row * col],
        }
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn get(&self, row: usize, col: usize) -> f32 {
        let index = self.flat_index(row, col).expect("Matrix Error");
        self.matrix[index]
    }

    pub fn set(&mut self, row: usize, col: usize, value: f32) {
        let index = self.flat_index(row, col).expect("Matrix Error");
        self.matrix[index] = value;
    }

    fn flat_index(&self, row: usize, col: usize) -> Result<usize, MatrixError> {
        let (rows, cols) = self.shape();
        if row >= rows || col >= cols {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                col,
                rows,
                cols,
            });
        }
        Ok((row * cols) + col)
    }

    pub fn from_vector(rows: usize, cols: usize, matrix: Vec<f32>) -> Result<Self, MatrixError> {
        let matrix_size = rows * cols;
        if matrix_size != matrix.len() {
            return Err(MatrixError::ShapeMismatch {
                got: matrix.len(),
                expected: matrix_size,
            });
        }
        Ok(Matrix { rows, cols, matrix })
    }

    pub fn identity(n: usize) -> Self {
        let mut matrix = Matrix::new(n, n);
        for i in 0..n {
            matrix.set(i, i, 1.0);
        }
        matrix
    }

    pub fn matmul(&self, other: &Matrix) -> Result<Matrix, MatrixError> {
        let (m, k) = self.shape();
        let (k2, n) = other.shape();

        if k != k2 {
            return Err(MatrixError::MultiplicationRuleError {
                left: (m, k),
                right: (k2, n),
            });
        }

        let mut result = Matrix::new(m, n);

        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += self[(r, p)] * other[(p, c)];
                }
                result.set(r, c, sum);
            }
        }
        Ok(result)
    }

    pub fn transpose(&self) -> Matrix {
        let (rows, cols) = self.shape();
        let mut result = Matrix::new(cols, rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                result.set(c, r, self.get(r, c));
            }
        }
        result
    }

    pub fn random(rows: usize, cols: usize, rng: &mut impl rand::Rng) -> Matrix {
        let mut matrix = Matrix::new(rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                matrix[(r, c)] = rng.random_range(-1.0..1.0);
            }
        }
        matrix
    }

    pub fn sub(&self, other: &Matrix) -> Result<Matrix, MatrixError> {
        let (lr, lc) = self.shape();
        let (rr, rc) = other.shape();
        if (lr, lc) != (rr, rc) {
            return Err(MatrixError::ShapeMismatchElementwise {
                left: (lr, lc),
                right: (rr, rc),
            });
        }

        let mut result = Matrix::new(lr, lc);
        for r in 0..lr {
            for c in 0..lc {
                result[(r, c)] = self[(r, c)] - other[(r, c)];
            }
        }
        Ok(result)
    }

    pub fn add_scalar(&self, value: f32) -> Matrix {
        let (row, col) = self.shape();
        let mut result = Matrix::new(row, col);
        for r in 0..row {
            for c in 0..col {
                result[(r, c)] = self[(r, c)] + value;
            }
        }
        result
    }

    pub fn scale(&self, value: f32) -> Matrix {
        let (row, col) = self.shape();
        let mut result = Matrix::new(row, col);
        for r in 0..row {
            for c in 0..col {
                result[(r, c)] = self[(r, c)] * value;
            }
        }
        result
    }

    // Returns the total of the elements in a matrix
    pub fn sum(&self) -> f32 {
        let (rows, cols) = self.shape();
        let mut total = 0.0;
        for r in 0..rows {
            for c in 0..cols {
                total += self[(r, c)];
            }
        }
        total
    }
}

impl std::ops::Index<(usize, usize)> for Matrix {
    type Output = f32;
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        let i = self.flat_index(row, col).expect("IndexOutOfBounds");
        &self.matrix[i]
    }
}

impl std::ops::IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        let i = self.flat_index(row, col).expect("IndexOutOfBounds");
        &mut self.matrix[i]
    }
}

#[cfg(test)]
mod test {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    #[test]
    fn constructor_creates_valid_matrix() {
        let matrix = Matrix::new(2, 2);
        assert_eq!(matrix.shape(), (2, 2));
        assert_eq!(matrix.get(0, 1), 0.0);
    }

    #[test]
    #[should_panic(expected = "IndexOutOfBounds")]
    fn empty_matrix_fails() {
        Matrix::new(0, 3).get(0, 0);
    }

    #[test]
    fn from_vector_generates_correct_matrix() {
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let matrix = Matrix::from_vector(2, 2, data).unwrap();
        assert_eq!(matrix.shape(), (2, 2));
        assert_eq!(matrix.get(0, 1), 3.0);
        assert_eq!(matrix.get(1, 1), 3.2);
    }

    #[test]
    fn from_vector_rejects_wrong_length() {
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let result = Matrix::from_vector(2, 3, data);
        assert_eq!(
            result,
            Err(MatrixError::ShapeMismatch {
                expected: 6,
                got: 4
            })
        );
    }

    #[test]
    fn set_creates_valid_matrix() {
        let mut matrix = Matrix::new(2, 2);
        matrix.set(0, 1, 2.0);
        assert_eq!(matrix.get(0, 1), 2.0);
    }

    #[test]
    #[should_panic(expected = "IndexOutOfBounds")]
    fn set_detects_invalid_row_and_column_number() {
        let mut matrix = Matrix::new(2, 2);
        matrix.set(3, 3, 2.0);
    }

    #[test]
    fn get_returns_correct_result() {
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let matrix = Matrix::from_vector(2, 2, data).unwrap();
        assert_eq!(matrix.get(0, 1), 3.0);
        assert_eq!(matrix.get(1, 0), 2.2);
    }

    #[test]
    #[should_panic(expected = "IndexOutOfBounds")]
    fn get_returns_index_out_of_bounds_index() {
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let matrix = Matrix::from_vector(2, 2, data).unwrap();
        matrix.get(0, 2);
    }

    #[test]
    fn identity_creates_valid_matrix() {
        let matrix = Matrix::identity(2);
        assert_eq!(matrix.shape(), (2, 2));
        assert_eq!(matrix.get(0, 0), 1.0);
        assert_eq!(matrix.get(0, 1), 0.0);
        assert_eq!(matrix.get(1, 0), 0.0);
        assert_eq!(matrix.get(1, 1), 1.0);
    }

    #[test]
    fn matmul_verifies_matrix_shape() {
        let matrix_a = Matrix::new(2, 3);
        let matrix_b = Matrix::new(1, 3);
        assert_eq!(
            matrix_a.matmul(&matrix_b),
            Err(MatrixError::MultiplicationRuleError {
                left: (2, 3),
                right: (1, 3)
            })
        );
    }

    #[test]
    fn matmul_calculates_matrix_mul() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b: Vec<f32> = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let matrix_a = Matrix::from_vector(2, 3, a).unwrap();
        let matrix_b = Matrix::from_vector(3, 2, b).unwrap();
        let result = matrix_a.matmul(&matrix_b).unwrap();
        assert_eq!(result.shape(), (2, 2));
        assert_eq!(result.get(0, 0), 58.0);
        assert_eq!(result.get(0, 1), 64.0);
        assert_eq!(result.get(1, 0), 139.0);
        assert_eq!(result.get(1, 1), 154.0);
    }

    #[test]
    fn identity_matmul_test() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix_a = Matrix::from_vector(2, 3, a).unwrap();
        let result = matrix_a.matmul(&Matrix::identity(3)).unwrap();
        assert_eq!(result, matrix_a);
    }

    #[test]
    fn matmul_order_test() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b: Vec<f32> = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let matrix_a = Matrix::from_vector(2, 3, a).unwrap();
        let matrix_b = Matrix::from_vector(3, 2, b).unwrap();
        assert_ne!(matrix_a.matmul(&matrix_b), matrix_b.matmul(&matrix_a));
    }

    #[test]
    fn transpose_works_correctly() {
        let matrix_a = Matrix::from_vector(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = matrix_a.transpose();
        assert_eq!(t.shape(), (3, 2));
        assert_eq!(t.get(2, 0), 3.0);
        assert_eq!(t.get(1, 1), 5.0);
    }

    #[test]
    fn multiple_transpose_is_equal_to_original() {
        let matrix_a = Matrix::from_vector(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = matrix_a.transpose().transpose();
        assert_eq!(matrix_a, t);
    }

    #[test]
    fn test_index_trait_gets_successfully() {
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let matrix = Matrix::from_vector(2, 2, data).unwrap();
        assert_eq!(matrix[(0, 1)], 3.0);
        assert_eq!(matrix[(1, 0)], 2.2);
    }

    #[test]
    fn test_index_trait_sets_successfully() {
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let mut matrix = Matrix::from_vector(2, 2, data).unwrap();
        assert_eq!(matrix[(0, 1)], 3.0);
        matrix[(0, 1)] = 4.0;
        assert_eq!(matrix[(0, 1)], 4.0);
    }

    #[test]
    #[should_panic(expected = "IndexOutOfBounds")]
    fn test_index_trait_through_index_out_of_bound() {
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let matrix = Matrix::from_vector(2, 2, data).unwrap();
        assert_eq!(matrix[(0, 3)], 3.0);
    }

    #[test]
    fn test_random_generates_random_numbers() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut rng2 = StdRng::seed_from_u64(42);
        let matrix = Matrix::random(3, 1, &mut rng);
        let matrix_b = Matrix::random(3, 1, &mut rng2);
        assert_eq!(matrix, matrix_b);
    }

    #[test]
    fn test_random_generator_generates_random_number_diff_matrices() {
        let mut rng = StdRng::seed_from_u64(42);
        let matrix = Matrix::random(3, 1, &mut rng);
        let matrix_b = Matrix::random(3, 1, &mut rng);
        assert_ne!(matrix, matrix_b);
    }

    #[test]
    fn test_random_generator_matrices_are_within_bounds() {
        let mut rng = StdRng::seed_from_u64(42);
        let matrix = Matrix::random(3, 4, &mut rng);
        let (rows, cols) = matrix.shape();
        for r in 0..rows {
            for c in 0..cols {
                let value = matrix[(r, c)];
                assert!((-1.0..1.0).contains(&value));
            }
        }
    }

    #[test]
    fn test_random_generator_matrices_cells_not_equal() {
        let mut rng = StdRng::seed_from_u64(42);
        let matrix = Matrix::random(3, 4, &mut rng);
        assert_ne!(matrix[(0, 1)], matrix[(1, 0)]);
        assert_ne!(matrix[(1, 2)], matrix[(1, 1)]);
    }

    #[test]
    fn test_matrix_subtraction() {
        let matrix_a = Matrix::from_vector(4, 1, vec![0.5, 1.0, 1.5, 2.0]).unwrap();
        let matrix_b = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let expected = Matrix::from_vector(4, 1, vec![-2.5, -4.0, -5.5, -7.0]).unwrap();
        assert_eq!(matrix_a.sub(&matrix_b).unwrap(), expected);
    }

    #[test]
    fn test_matrix_subtraction_fails_unequal_matrix_shape() {
        let matrix_a = Matrix::from_vector(4, 1, vec![0.5, 1.0, 1.5, 2.0]).unwrap();
        let matrix_b = Matrix::from_vector(2, 2, vec![3.0, 5.0, 7.0, 9.0]).unwrap();

        assert_eq!(
            matrix_a.sub(&matrix_b),
            Err(MatrixError::ShapeMismatchElementwise {
                left: matrix_a.shape(),
                right: matrix_b.shape()
            })
        );
    }

    #[test]
    fn test_matrix_subtraction_property() {
        let matrix_a = Matrix::from_vector(4, 1, vec![0.5, 1.0, 1.5, 2.0]).unwrap();
        let expected = Matrix::new(4, 1);
        assert_eq!(matrix_a.sub(&matrix_a).unwrap(), expected);
    }

    #[test]
    fn test_add_scalar_works() {
        let matrix = Matrix::from_vector(2, 2, vec![1.0, -2.0, 3.5, 0.0]).unwrap();
        let expected = Matrix::from_vector(2, 2, vec![1.5, -1.5, 4.0, 0.5]).unwrap();
        assert_eq!(matrix.add_scalar(0.5), expected);
    }

    #[test]
    fn test_add_scalar_keeps_shape_of_matrix() {
        let matrix = Matrix::from_vector(2, 3, vec![1.0, -2.0, 3.5, 0.0, 1.0, 2.3]).unwrap();
        assert_eq!(matrix.add_scalar(0.5).shape(), matrix.shape());
    }

    #[test]
    fn test_add_scalar_works_with_zero() {
        let matrix = Matrix::from_vector(2, 3, vec![1.0, -2.0, 3.5, 0.0, 1.0, 2.3]).unwrap();
        assert_eq!(matrix.add_scalar(0.0), matrix);
    }

    #[test]
    fn test_matrix_scale_works() {
        let matrix = Matrix::from_vector(2, 2, vec![1.0, -2.0, 3.5, 0.0]).unwrap();
        let expected = Matrix::from_vector(2, 2, vec![2.0, -4.0, 7.0, 0.0]).unwrap();
        assert_eq!(matrix.scale(2.0), expected);
    }

    #[test]
    fn test_matrix_scale_keeps_shape_of_matrix() {
        let matrix = Matrix::from_vector(2, 3, vec![1.0, -2.0, 3.5, 0.0, 1.0, 2.3]).unwrap();
        assert_eq!(matrix.scale(2.0).shape(), matrix.shape());
    }

    #[test]
    fn test_matrix_scale_works_for_zero() {
        let matrix = Matrix::from_vector(2, 3, vec![1.0, -2.0, 3.5, 0.0, 1.0, 2.3]).unwrap();
        let expected = Matrix::new(2, 3);
        assert_eq!(matrix.scale(0.0), expected);
    }

    #[test]
    fn test_matrix_sum_works() {
        let matrix = Matrix::from_vector(2, 2, vec![-2.5, -4.0, -5.5, -7.0]).unwrap();
        assert_eq!(matrix.sum(), -19.0);
    }

    #[test]
    fn test_empty_matrix_return_zero() {
        let matrix = Matrix::new(0, 3);
        assert_eq!(matrix.sum(), 0.0);
    }
}
