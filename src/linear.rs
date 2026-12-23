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
        let wx = x.matmul(self.weights())?;
        Ok(wx.add_scalar(self.bias()))
    }

    pub fn weights(&self) -> &Matrix {
        &self.w
    }

    pub fn bias(&self) -> f32 {
        self.b
    }

    pub fn loss(&self, x: &Matrix, y: &Matrix) -> Result<f32, MatrixError> {
        let prediction = self.predict(x)?;
        let error = prediction.sub(y)?;
        let sum_sq_error = error.transpose().matmul(&error)?;
        let (n, _) = y.shape();
        Ok(sum_sq_error[(0, 0)] / (n as f32))
    }

    pub fn gradients(&self, x: &Matrix, y: &Matrix) -> Result<(Matrix, f32), MatrixError> {
        let error = self.predict(x)?.sub(y)?;
        let (n, _) = y.shape();
        let grad_w = x.transpose().matmul(&error)?.scale(2.0 / n as f32);
        let grad_b = error.sum() * 2.0 / n as f32;
        Ok((grad_w, grad_b))
    }

    pub fn step(&mut self, x: &Matrix, y: &Matrix, learning_rate: f32) -> Result<(), MatrixError>{
        let (grad_w, grad_b) = self.gradients(&x, &y)?;
        self.w = self.w.sub(&grad_w.scale(learning_rate))?;
        self.b -= learning_rate * grad_b;
        Ok(())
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

    #[test]
    fn test_prediction_returns_expected_y_three_features() {
        let expected = Matrix::from_vector(2, 1, vec![2.5, 8.5]);
        let w = Matrix::from_vector(3, 1, vec![1.0, 2.0, -1.0]).unwrap();
        let x = Matrix::from_vector(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 0.5);
        assert_eq!(linear_model.predict(&x).unwrap(), expected.unwrap())
    }

    #[test]
    fn test_loss_works_as_expected() {
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let linear_model = LinearModel::with_params(w, 0.0);
        let loss = linear_model.loss(&x, &y).unwrap();
        assert_eq!(loss, 25.375);
    }

    #[test]
    fn test_loss_works_with_true_line() {
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![2.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 1.0);
        let loss = linear_model.loss(&x, &y).unwrap();
        assert_eq!(loss, 0.0);
    }

    #[test]
    fn test_loss_works_more_test() {
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![2.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 0.0);
        let loss = linear_model.loss(&x, &y).unwrap();
        assert_eq!(loss, 1.0);
    }

    #[test]
    fn loss_returns_error_for_wrong_y_shape() {
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(3, 1, vec![3.0, 5.0, 7.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![2.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 0.0);
        let loss = linear_model.loss(&x, &y);
        assert_eq!(
            loss,
            Err(MatrixError::ShapeMismatchElementwise {
                left: (4, 1),
                right: (3, 1)
            })
        );
    }

    #[test]
    fn test_gradient_generates_grad_w_and_grad_b() {
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let grad_w_expected = Matrix::from_vector(1, 1, vec![-27.5]).unwrap();
        let linear_model = LinearModel::with_params(w, 0.0);
        let (grad_w, grad_b) = linear_model.gradients(&x, &y).unwrap();
        assert_eq!(grad_w, grad_w_expected);
        assert_eq!(grad_b, -9.5);
    }

    #[test]
    fn test_gradient_generates_grad_w_and_grad_b_true_line() {
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![2.0]).unwrap();
        let grad_w_expected = Matrix::from_vector(1, 1, vec![0.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 1.0);
        let (grad_w, grad_b) = linear_model.gradients(&x, &y).unwrap();
        assert_eq!(grad_w, grad_w_expected);
        assert_eq!(grad_b, 0.0);
    }

    #[test]
    fn test_gradient_generates_grad_w_one_step_per_weight() {
        let x = Matrix::from_vector(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let y = Matrix::from_vector(2, 1, vec![1.0, 2.0]).unwrap();
        let w = Matrix::from_vector(3, 1, vec![1.0, 2.0, -1.0]).unwrap();
        let linear_model = LinearModel::with_params(w, 1.0);
        let (grad_w, grad_b) = linear_model.gradients(&x, &y).unwrap();
        assert_eq!(grad_w, Matrix::from_vector(3, 1, vec![30.0, 39.0, 48.0]).unwrap());
        assert_eq!(grad_b, 9.0);
    }

    #[test]
    fn test_gradient_passes_error_up() {
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(3, 1, vec![3.0, 5.0, 7.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let linear_model = LinearModel::with_params(w, 0.0);
        let gradient = linear_model.gradients(&x, &y);
        assert_eq!(
            gradient,
            Err(MatrixError::ShapeMismatchElementwise {
                left: (4, 1),
                right: (3, 1)
            })
        );
    }

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn test_gradient_numeric_check() {
        let h = 0.001;
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let w_plus_h = Matrix::from_vector(1, 1, vec![0.5 + h]).unwrap();
        let w_minus_h = Matrix::from_vector(1, 1, vec![0.5 - h]).unwrap();

        let linear_model = LinearModel::with_params(w, 0.0);
        let (grad_w, _) = linear_model.gradients(&x, &y).unwrap();
        let linear_model_plus_h = LinearModel::with_params(w_plus_h, 0.0);
        let linear_model_minus_h = LinearModel::with_params(w_minus_h, 0.0);
        let loss_plus = linear_model_plus_h.loss(&x, &y).unwrap();
        let loss_minus = linear_model_minus_h.loss(&x, &y).unwrap();
        let numeric_w = (loss_plus - loss_minus) / (2.0 * h);
        assert_eq!(approx_eq(numeric_w, grad_w[(0, 0)], 0.01), true);
    }

    #[test]
    fn test_gradient_numeric_check_bias() {
        let h = 0.001;
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let linear_model = LinearModel::with_params(w.clone(), 0.0);
        let (_, grad_b) = linear_model.gradients(&x, &y).unwrap();
        let linear_model_plus_h = LinearModel::with_params(w.clone(), 0.0 + h);
        let linear_model_minus_h = LinearModel::with_params(w.clone(), 0.0 - h);
        let loss_plus = linear_model_plus_h.loss(&x, &y).unwrap();
        let loss_minus = linear_model_minus_h.loss(&x, &y).unwrap();
        let numeric_b = (loss_plus - loss_minus) / (2.0 * h);
        assert_eq!(approx_eq(numeric_b, grad_b, 0.01), true);
    }

    #[test]
    fn test_step_adjustment(){
        let h = 0.001;
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let mut linear_model = LinearModel::with_params(w, 0.0);
        linear_model.step(&x, &y, 0.05).unwrap();
        assert_eq!(approx_eq(linear_model.w[(0,0 )], 1.875, h), true);
        assert_eq!(approx_eq(linear_model.b, 0.475, h), true);
    }

    #[test]
    fn test_step_adjustment_loss_reduces(){
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![0.5]).unwrap();
        let mut linear_model = LinearModel::with_params(w, 0.0);
        linear_model.step(&x, &y, 0.05).unwrap();
        let loss_step_one = linear_model.loss(&x, &y).unwrap();
        linear_model.step(&x, &y, 0.05).unwrap();
        let loss_step_two = linear_model.loss(&x, &y).unwrap();
        assert!(loss_step_two < loss_step_one)
    }

    #[test]
    fn test_step_adjustment_true_line_no_movement(){
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let w = Matrix::from_vector(1, 1, vec![2.0]).unwrap();
        let mut linear_model = LinearModel::with_params(w, 1.0);
        linear_model.step(&x, &y, 0.05).unwrap();
        let loss_step_one = linear_model.loss(&x, &y).unwrap();
        linear_model.step(&x, &y, 0.05).unwrap();
        let loss_step_two = linear_model.loss(&x, &y).unwrap();
        assert_eq!(loss_step_two, loss_step_one)
    }

    #[test]
    fn test_step_model_learns(){
        let mut rng = StdRng::seed_from_u64(42);
        let mut linear_model = LinearModel::new(1, &mut rng);
        let x = Matrix::from_vector(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Matrix::from_vector(4, 1, vec![3.0, 5.0, 7.0, 9.0]).unwrap();
        let mut step = 0;
        loop {
            // y = mx + c
            linear_model.step(&x, &y, 0.05).unwrap();
            if step == 2000 {
                break
            }
            step += 1;
        }

        let h = 0.001;
        assert_eq!(approx_eq(linear_model.w[(0,0)], 2.0, h), true);
        assert_eq!(approx_eq(linear_model.b, 1.0, h), true);
    }

    #[test]
    fn test_step_model_learns_with_two_features(){
        let mut rng = StdRng::seed_from_u64(42);
        let mut linear_model = LinearModel::new(2, &mut rng);
        let x = Matrix::from_vector(6, 2, vec![1.0, 2.0, 2.0, 1.0, 3.0, 4.0, 4.0, 3.0, 5.0, 6.0, 6.0, 5.0]).unwrap();
        let y = Matrix::from_vector(6, 1, vec![0.0, 5.0, 2.0, 7.0, 4.0, 9.0]).unwrap();
        let mut step = 0;
        loop {
            // y = mx + c
            linear_model.step(&x, &y, 0.05).unwrap();
            if step == 5000 {
                break
            }
            step += 1;
        }

        let h = 0.001;
        assert_eq!(approx_eq(linear_model.w[(0,0)], 3.0, h), true);
        assert_eq!(approx_eq(linear_model.w[(0,1)], -2.0, h), true);
        assert_eq!(approx_eq(linear_model.b, 1.0, h), true);
    }
}
