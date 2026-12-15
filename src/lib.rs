#[derive(Debug)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>
}

impl Matrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Matrix {rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn get(&self, rows: usize, cols: usize) -> f32 {
        let index = self.index(rows, cols);
        self.data[index]
    }

    pub fn set(&mut self, rows: usize, cols: usize, data: f32) {
        let index = self.index(rows, cols);
        self.data[index] = data;
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn index(&self, rows: usize, cols: usize) -> usize {
        (rows * self.cols) + cols
    }
}