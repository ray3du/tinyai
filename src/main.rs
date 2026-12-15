mod lib;

use lib::Matrix;

fn main() {
    let mut a = Matrix::new(2, 2);
    a.set(0, 0, 1.0);
    a.set(0, 1, 2.0);
    a.set(1, 0, 3.0);
    a.set(1, 1, 4.0);
    
    println!("{:?}", a);
}

