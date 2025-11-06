use rand::{prelude::*, rng};

/// Holds the result of a successful RANSAC run.
#[derive(Debug, Clone)]
pub struct RansacResult<M> {
    /// The best-fit model, refit using all inliers from the best consensus set.
    pub model: M,
    /// The indices of the inlier data points that support this model.
    pub inliers: Vec<usize>,
}

/// Trait for a model that can be fitted using RANSAC.
///
/// 'D' is the type of the data point.
pub trait RansacModel<D> {
    /// The minimum number of data points required to fit this model. (e.g., 2 for a line).
    fn min_samples_required() -> usize;

    /// Fit a new model instance from a slice of data point references.
    ///
    /// The input slice `data` is guaranteed to contain at least `min_samples_required()` points.
    /// Returns `None` if a model cannot be fit (e.g., degenerate data like collinear points for a plane).
    fn fit(data: &[&D]) -> Option<Self>
    where
        Self: Sized;

    /// Calculate the "distance" or error of a single data point to this model.
    /// This distance is compared against the `distance_threshold`.
    fn distance(&self, point: &D) -> f64;
}

/// Performs RANSAC to fit a model to data containing outliers.
///
/// # Type Parameters
/// * `D`: The data point type (e.g., `Point2D`).
/// * `M`: The model type (e.g., `Line`) that implements `RansacModel<D>`.
///
/// # Arguments
/// * `data`: A slice of all data points.
/// * `max_iterations`: The maximum number of RANSAC iterations to run (k).
/// * `distance_threshold`: The maximum distance a point can be from the model to be
///   considered an inlier (t).
/// * `min_inliers_for_success`: The minimum number of inliers required to consider
///   a model "good" (d).
///
/// # Returns
/// An `Option<RansacResult<M>>` containing the best model and its inliers if a
/// model with at least `min_inliers_for_success` was found.
pub fn ransac<D, M>(
    data: &[D],
    max_iterations: usize, // k
    distance_threshold: f64, // t
    min_inliers_for_success: usize, // d
) -> Option<RansacResult<M>>
where
    M: RansacModel<D> + Clone, // Model must be clonable to be stored
{
    let min_samples = M::min_samples_required();
    if data.len() < min_samples {
        // Not enough data to even fit one model
        return None;
    }

    let mut rng = rng();
    let mut best_model: Option<M> = None;
    let mut best_inliers: Vec<usize> = Vec::new();

    let all_indices: Vec<usize> = (0..data.len()).collect();

    for _ in 0..max_iterations {
        // 1. Randomly select `min_samples` (n) points
        let sample_indices: Vec<usize> = all_indices
            .choose_multiple(&mut rng, min_samples)
            .cloned()
            .collect();

        let sample_data_refs: Vec<&D> = sample_indices.iter().map(|&i| &data[i]).collect();

        // 2. Fit a model to this random sample
        let model = match M::fit(&sample_data_refs) {
            Some(m) => m,
            None => continue, // Degenerate sample, skip this iteration
        };

        // 3. Find all inliers for this model (the "consensus set")
        let current_inliers: Vec<usize> = (0..data.len())
            .filter(|&i| model.distance(&data[i]) < distance_threshold)
            .collect();

        // 4. Check if this is the best model found so far
        if current_inliers.len() > best_inliers.len() {
            best_inliers = current_inliers;
            best_model = Some(model);
        }
    }

    // 5. After all iterations, check if the best model met the success threshold
    if best_inliers.len() >= min_inliers_for_success {
        // "Robust" step: Refit the model using ALL inliers from the best set
        // This provides a more accurate model than the one fit from the
        // small, potentially noisy initial sample.
        let final_inlier_refs: Vec<&D> = best_inliers.iter().map(|&i| &data[i]).collect();

        if let Some(final_model) = M::fit(&final_inlier_refs) {
            // Successfully refit. This is the best-case result.
            Some(RansacResult {
                model: final_model,
                inliers: best_inliers,
            })
        } else {
            // Refit failed (e.g., all inliers were degenerate).
            // Fall back to returning the model from the *sample*
            // that produced this best inlier set.
            Some(RansacResult {
                model: best_model.unwrap(), // We know this is Some if best_inliers.len() > 0
                inliers: best_inliers,
            })
        }
    } else {
        // No model was found with at least `min_inliers_for_success`
        None
    }
}


// --- 1. Define our Data Point ---
#[derive(Debug, Clone, Copy)]
struct Point2D {
    x: f64,
    y: f64,
}

// --- 2. Define our Model ---
/// Represents a line in the form ax + by + c = 0
/// Assumes it is "normalized" such that a*a + b*b = 1
#[derive(Debug, Clone)]
struct Line {
    a: f64,
    b: f64,
    c: f64,
}

// --- 3. Implement `RansacModel` for our `Line` and `Point2D` ---
impl RansacModel<Point2D> for Line {
    /// A line needs 2 points to be defined.
    fn min_samples_required() -> usize {
        2
    }

    /// Fit a line to a set of points (at least 2).
    /// If more than 2, it performs a least-squares-like fit
    /// (by using the two farthest-apart points, a common heuristic).
    fn fit(data: &[&Point2D]) -> Option<Self> {
        if data.len() < 2 {
            return None;
        }

        // For simplicity, we just use the first and last points.
        // A more robust `fit` for >2 points might use total least squares
        // or find the two most distant points in the sample.
        let p1 = data[0];
        let p2 = data[data.len() - 1];

        // Standard 2-point line equation:
        let a = p2.y - p1.y;
        let b = p1.x - p2.x;
        let c = -a * p1.x - b * p1.y;

        // Normalize (a*a + b*b = 1) for stable distance calculation
        let norm = (a * a + b * b).sqrt();
        if norm < 1e-9 {
            // Points are the same, degenerate line
            return None;
        }

        Some(Line {
            a: a / norm,
            b: b / norm,
            c: c / norm,
        })
    }

    /// Point-to-line distance for a normalized line.
    fn distance(&self, point: &Point2D) -> f64 {
        (self.a * point.x + self.b * point.y + self.c).abs()
    }
}

// --- 4. Run the RANSAC algorithm ---
fn main() {
    // Generate some sample data
    // True model: y = 2x + 1  (or 2x - y + 1 = 0)
    let mut data = Vec::new();

    // Inliers
    data.push(Point2D { x: 0.0, y: 1.1 });  // (0, 1) with noise
    data.push(Point2D { x: 1.0, y: 3.0 });  // (1, 3)
    data.push(Point2D { x: 2.0, y: 4.9 });  // (2, 5) with noise
    data.push(Point2D { x: 3.0, y: 7.1 });  // (3, 7) with noise
    data.push(Point2D { x: 4.0, y: 9.0 });  // (4, 9)
    data.push(Point2D { x: 5.0, y: 11.2 }); // (5, 11) with noise

    // Outliers
    data.push(Point2D { x: 0.0, y: 20.0 });
    data.push(Point2D { x: 1.0, y: -5.0 });
    data.push(Point2D { x: 4.0, y: 2.0 });

    println!("Total data points: {}", data.len());

    // RANSAC parameters
    let max_iterations = 100;           // k
    let distance_threshold = 0.5;         // t (max distance to be an inlier)
    let min_inliers_for_success = 4;    // d (min inliers to "succeed")

    // Run RANSAC
    let result: Option<RansacResult<Line>> = ransac(
        &data,
        max_iterations,
        distance_threshold,
        min_inliers_for_success,
    );

    match result {
        Some(result) => {
            println!("\n🎉 RANSAC Succeeded!");
            println!("Found model: {:?}", result.model);
            println!("Found {} inliers:", result.inliers.len());
            // Print the inlier points
            for &index in &result.inliers {
                println!("  - {:?}", data[index]);
            }
        }
        None => {
            println!("\n😢 RANSAC Failed");
            println!("No model could be found with at least {} inliers.", min_inliers_for_success);
        }
    }
}