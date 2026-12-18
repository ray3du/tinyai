#[derive(Debug, PartialEq, Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    matrix: Vec<f32>
}

#[derive(Debug, PartialEq)]
pub enum MatrixError {
    ShapeMismatch { expected: usize, got: usize },
    IndexOutOfBounds { row: usize, col: usize, rows: usize, cols: usize }
}

impl Matrix{
    pub fn new(row: usize, col: usize) -> Self {
        Matrix { rows: row, cols: col, matrix: vec![0.0; row * col] }
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn get(&self, row: usize, col: usize) -> f32 {
        let index = self.index(row, col).expect("Matrix Error");
        self.matrix[index]
    }

    pub fn set(&mut self, row: usize, col: usize, value: f32){
        let index = self.index(row, col).expect("Matrix Error");
        self.matrix[index] = value;
    }

    fn index(&self, row: usize, col: usize) -> Result<usize, MatrixError> {
        if row >= self.rows {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                col,
                rows: self.rows,
                cols: self.cols
            })
        }

        if col >= self.cols {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                col,
                rows: self.rows,
                cols: self.cols
            })
        }
        Ok((row * self.cols) + col)
    }

    pub fn from_vector(rows: usize, cols: usize, matrix: Vec<f32>) -> Result<Self, MatrixError> {
        let matrix_size = rows * cols;
        if matrix_size != matrix.len()  {
            return Err(MatrixError::ShapeMismatch {
                got: matrix.len(),
                expected: matrix_size
            })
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
}

#[cfg(test)]
mod test {
    use super::*;
    #[test]
    fn constructor_creates_valid_matrix(){
        let matrix = Matrix::new(2, 2);
        assert_eq!(matrix.shape(), (2, 2));
        assert_eq!(matrix.get(0, 1), 0.0);
    }

    #[test]
    fn from_vector_generates_correct_matrix(){
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let matrix = Matrix::from_vector(2, 2, data)
            .expect("Matrix error");
        assert_eq!(matrix.shape(), (2, 2));
        assert_eq!(matrix.get(0, 1), 3.0);
        assert_eq!(matrix.get(1, 1), 3.2);
    }

    #[test]
    #[should_panic(expected = "ShapeMismatch")]
    fn from_vector_rejects_wrong_length(){
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let result = Matrix::from_vector(2, 3, data);
        assert_eq!(result, Err(MatrixError::ShapeMismatch { expected: 4, got: 6 }));
    }

    #[test]
    fn set_creates_valid_matrix(){
        let mut matrix = Matrix::new(2, 2);
        matrix.set(0, 1, 2.0);
        assert_eq!(matrix.get(0, 1), 2.0);
    }

    #[test]
    #[should_panic(expected = "IndexOutOfBounds")]
    fn set_detects_invalid_row_and_column_number(){
        let mut matrix = Matrix::new(2, 2);
        matrix.set(3, 3, 2.0);
    }

    #[test]
    fn get_returns_correct_result(){
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let matrix = Matrix::from_vector(2, 2, data)
            .expect("Matrix error");
        assert_eq!(matrix.get(0, 1), 3.0);
        assert_eq!(matrix.get(1, 0), 2.2);
    }

    #[test]
    #[should_panic(expected = "IndexOutOfBounds")]
    fn get_returns_index_out_of_bounds_index(){
        let data = vec![1.0, 3.0, 2.2, 3.2];
        let matrix = Matrix::from_vector(2, 2, data)
            .expect("Matrix error");
        matrix.get(0, 2);
    }

    #[test]
    fn identity_creates_valid_matrix(){
        let matrix = Matrix::identity(2);
        assert_eq!(matrix.shape(), (2,2));
        assert_eq!(matrix.get(0, 0), 1.0);
        assert_eq!(matrix.get(0, 1), 0.0);
        assert_eq!(matrix.get(1, 0), 0.0);
        assert_eq!(matrix.get(1, 1), 1.0);
    }
}