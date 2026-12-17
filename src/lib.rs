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
        let max = n * n;
        for i in 0..max{
            matrix.matrix[i] = 1.0;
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
    #[should_panic]
    fn invalid_row_and_column_number(){
        let matrix = Matrix::new(2, 2);
        matrix.get(0, 3);
    }

}