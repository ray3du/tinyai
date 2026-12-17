use tinyai::Matrix;

fn main() {
    // Matrix is a rectangular grid rows, cols
    // 2 x 3
    // |1, 3, 4| row count starts from 0 sames case with col count
    // |5, 8, 9 |
    // shape of 2, 3
    // [1, 3, 4, 5, 8, 9]
    // (0, 1) = 3
    // calc index = (row * number of cols) + col
    // index = (0 x 3) + 1
    // index = 1
    // 3
    let mut matrix = Matrix::new(2, 3);
    matrix.set(0, 0, 1.0);
    matrix.set(0, 1, 3.0);
    matrix.set(0, 2, 4.0);
    matrix.set(1, 0, 5.0);
    matrix.set(1, 1, 8.0);
    matrix.set(1, 2, 9.0);

    println!("{:?}", matrix);
    println!("{:?}", matrix.shape());
    println!("Element (0, 1): {:?}", matrix.get(0, 2));

    // |1, 3 | row count starts from 0 sames case with col count
    // |5, 8 |
    // [1.0, 3.0, 5.0, 8.0]
    let matrix_new = Matrix::from_vector(2, 2, vec![1.0, 3.0, 5.0, 8.0])
        .expect("Matrix Error");
    println!("{:?}", matrix_new);
    println!("{:?}", matrix_new.shape());

    let i_matrix = Matrix::identity(3);
    println!("{:?}", i_matrix)
}

