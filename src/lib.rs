
#[derive(Debug)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32> // float *data = malloc(rows * cols * sizeof(float)) = 2 * 2 * 4 (16bytes)
}

trait IMatrix {
    fn new(rows: usize, cols: usize) -> Self;
    fn get(&self, rows: usize, cols: usize) -> f32;
    fn set(&mut self, rows: usize, cols: usize, data: f32) -> f32;
    fn shape(&self) -> usize;

}

impl IMatrix for Matrix {
    fn new(rows: usize, cols: usize) -> Self {
        Matrix {rows, cols, data: vec![] }
    }

    fn get(&self, rows: usize, cols: usize) -> f32 {
        let index = (rows * cols) + cols;
        self.data[index]
    }

    fn set(&mut self, rows: usize, cols: usize, data: f32) -> f32 {
        let index = (rows * cols) + cols;
        self.data[index] = data;
        self.data[index]
    }
    fn shape(&self) -> usize {
        self.rows * self.cols
    }
}