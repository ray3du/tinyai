use crate::{Matrix, MatrixError};
use rand::RngExt;

#[derive(Debug, Clone, PartialEq)]
pub struct LinearModel {
    w: Matrix,
    b: f32,
}

impl LinearModel {
    pub fn new(features: usize, rng: &mut impl rand::Rng) -> Self {
        LinearModel {
            w: Matrix::random(features, 1, rng),
            b: rng.random_range(-1.0..1.0),
        }
    }

    pub fn with_params(w: Matrix, b: f32) -> Self {
        let (_, col) = w.shape();
        assert_eq!(col, 1, "weights must be a column (features × 1)");
        LinearModel { w, b }
    }

    pub fn weight_shape(&self) -> (usize, usize) {
        self.w.shape()
    }

    pub fn predict(&self, x: &Matrix) -> Result<Matrix, MatrixError> {
        let wx = x.matmul(&self.w)?;
        Ok(wx.add_scalar(self.b))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn test_linear_model_generates_weights_shape_correctly() {
        let mut rng = StdRng::seed_from_u64(42);
        let linear_model = LinearModel::new(4, &mut rng);
        assert_eq!(linear_model.weight_shape(), (4, 1));
    }

    #[test]
    #[should_panic(expected = "weights must be a column (features × 1)")]
    fn test_linear_model_with_params_checks_shape() {
        let matrix = Matrix::new(3, 2);
        LinearModel::with_params(matrix, 1.0);
    }

    #[test]
    fn test_linear_model_with_params_works_correctly() {
        let matrix = Matrix::new(4, 1);
        let linear = LinearModel::with_params(matrix, 1.0);
        assert_eq!(linear.weight_shape(), (4, 1));
    }

    #[test]
    fn test_prediction_returns_expected_y() {
        let expected = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]);
        let w = Matrix::from_vector(1, 1, vec![2.0]).unwrap();
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 1.0);
        assert_eq!(linear_model.predict(&x), expected)
    }

    #[test]
    fn test_prediction_returns_expected_y_different_values() {
        let expected = Matrix::from_vector(4, 1, vec![0.5, 1.0, 1.5, 2.0]);
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 0.0);
        assert_eq!(linear_model.predict(&x), expected)
    }

    #[test]
    fn test_prediction_returns_error_invalid_shape_for_x() {
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let x = Matrix::from_vector(4, 2, vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 0.0);
        assert_eq!(
            linear_model.predict(&x),
            Err(MatrixError::MultiplicationRuleError {
                left: (4, 2),
                right: (1, 1)
            })
        )
    }
}
