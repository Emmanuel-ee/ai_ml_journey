"""
Linear Algebra Applications in Machine Learning
Real-world examples and practical implementations
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris, make_blobs
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# APPLICATION 1: IMAGE COMPRESSION WITH SVD
# ============================================================================

def application_1_image_compression():
    """
    Compress an image using SVD by keeping only the most significant components.
    """
    print("=" * 70)
    print("APPLICATION 1: IMAGE COMPRESSION WITH SVD")
    print("=" * 70)
    
    # Create a synthetic "image" (gray-scale)
    np.random.seed(42)
    # Simple pattern: diagonal stripes
    image_size = 100
    image = np.zeros((image_size, image_size))
    
    # Create a pattern
    for i in range(image_size):
        for j in range(image_size):
            image[i, j] = np.sin(i/10) * np.cos(j/10) + np.random.randn() * 0.1
    
    print(f"\nOriginal image shape: {image.shape}")
    print(f"Original matrix rank: {np.linalg.matrix_rank(image)}")
    
    # Apply SVD
    U, singular_values, Vt = svd(image, full_matrices=False)
    
    print(f"\nSingular values (first 10): {singular_values[:10]}")
    
    # Compression: keep only top-k components
    compression_ratios = [0.1, 0.2, 0.5]
    
    for ratio in compression_ratios:
        k = int(image_size * ratio)
        
        # Reconstruct using only k components
        U_k = U[:, :k]
        Sigma_k = np.diag(singular_values[:k])
        Vt_k = Vt[:k, :]
        image_compressed = np.dot(U_k, np.dot(Sigma_k, Vt_k))
        
        # Compression metrics
        original_size = image_size * image_size
        compressed_size = (image_size * k) + k + (k * image_size)  # U + Σ + V^T
        compression_ratio = compressed_size / original_size
        reconstruction_error = np.linalg.norm(image - image_compressed) / np.linalg.norm(image)
        
        print(f"\nUsing {k} components ({ratio*100:.0f}%):")
        print(f"  Compression ratio: {compression_ratio:.2%}")
        print(f"  Relative error: {reconstruction_error:.4f}")
    
    return image, U, singular_values, Vt


# ============================================================================
# APPLICATION 2: DIMENSIONALITY REDUCTION WITH PCA
# ============================================================================

def application_2_pca_iris():
    """
    Apply PCA to Iris dataset for visualization and analysis.
    """
    print("\n" + "=" * 70)
    print("APPLICATION 2: DIMENSIONALITY REDUCTION WITH PCA")
    print("=" * 70)
    
    # Load iris dataset
    iris = load_iris()
    X = iris.data  # 150 samples, 4 features
    y = iris.target
    target_names = iris.target_names
    
    print(f"\nDataset: Iris")
    print(f"Shape: {X.shape}")
    print(f"Features: {iris.feature_names}")
    
    # Standardize the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply PCA manually
    cov_matrix = np.cov(X_scaled.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    
    # Sort by eigenvalues
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Explained variance
    total_variance = np.sum(eigenvalues)
    explained_variance = eigenvalues / total_variance
    cumulative_variance = np.cumsum(explained_variance)
    
    print(f"\nVariance explained by each component:")
    for i in range(len(eigenvalues)):
        print(f"PC{i+1}: {explained_variance[i]*100:6.2f}% (cumulative: {cumulative_variance[i]*100:6.2f}%)")
    
    # Determine number of components for 95% variance
    n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
    print(f"\nComponents needed for 95% variance: {n_components_95} out of {len(eigenvalues)}")
    
    # Project to 2D for visualization
    n_components = 2
    principal_components = eigenvectors[:, :n_components]
    X_pca = np.dot(X_scaled, principal_components)
    
    print(f"\nProjected to {n_components} components:")
    print(f"Shape: {X_pca.shape}")
    
    # Reconstruction
    X_reconstructed = np.dot(X_pca, principal_components.T)
    reconstruction_error = np.linalg.norm(X_scaled - X_reconstructed)
    print(f"Reconstruction error: {reconstruction_error:.6f}")
    
    return X, X_pca, y, target_names, explained_variance


# ============================================================================
# APPLICATION 3: RECOMMENDER SYSTEM WITH MATRIX FACTORIZATION
# ============================================================================

def application_3_collaborative_filtering():
    """
    Simple collaborative filtering using SVD (matrix factorization).
    """
    print("\n" + "=" * 70)
    print("APPLICATION 3: COLLABORATIVE FILTERING WITH SVD")
    print("=" * 70)
    
    # Create a sample user-item rating matrix
    # Users (rows), Items (columns), Ratings (values)
    # 0 means no rating (missing)
    ratings = np.array([
        [5, 4, 0, 1],  # User 1
        [4, 5, 0, 1],  # User 2
        [1, 1, 5, 4],  # User 3
        [1, 0, 4, 5],  # User 4
        [0, 2, 3, 2],  # User 5
    ], dtype=float)
    
    n_users, n_items = ratings.shape
    print(f"\nUser-Item Rating Matrix:")
    print(f"Users: {n_users}, Items: {n_items}")
    print(f"\nRating Matrix (0 = no rating):")
    print(ratings)
    
    # Count known ratings
    known_ratings = np.sum(ratings > 0)
    print(f"\nKnown ratings: {known_ratings} out of {n_users * n_items}")
    
    # Simple SVD-based filling of missing ratings
    # First, fill missing values with mean
    item_means = np.array([np.mean(ratings[ratings[:, j] > 0, j]) for j in range(n_items)])
    ratings_filled = ratings.copy()
    for i in range(n_users):
        for j in range(n_items):
            if ratings_filled[i, j] == 0:
                ratings_filled[i, j] = item_means[j]
    
    # Apply SVD
    U, S, Vt = svd(ratings_filled, full_matrices=False)
    
    print(f"\nSVD Components:")
    print(f"U shape (user embeddings): {U.shape}")
    print(f"S shape (singular values): {S.shape}")
    print(f"V^T shape (item embeddings): {Vt.shape}")
    
    # Reconstruct using top-k factors
    k = 2  # 2-dimensional latent space
    U_k = U[:, :k]
    S_k = np.diag(S[:k])
    Vt_k = Vt[:k, :]
    
    ratings_predicted = np.dot(U_k, np.dot(S_k, Vt_k))
    
    print(f"\nPredicted ratings (using {k} latent factors):")
    print(np.round(ratings_predicted, 2))
    
    # Show predictions for missing values
    print(f"\nPredicted ratings for missing values:")
    for i in range(n_users):
        for j in range(n_items):
            if ratings[i, j] == 0:
                print(f"User {i+1}, Item {j+1}: {ratings_predicted[i, j]:.2f}")
    
    return ratings, ratings_predicted, U, S, Vt


# ============================================================================
# APPLICATION 4: FEATURE EXTRACTION WITH COVARIANCE
# ============================================================================

def application_4_covariance_analysis():
    """
    Analyze covariance structure for feature relationships.
    """
    print("\n" + "=" * 70)
    print("APPLICATION 4: COVARIANCE STRUCTURE ANALYSIS")
    print("=" * 70)
    
    # Create synthetic correlated features
    np.random.seed(42)
    n_samples = 1000
    
    # Feature 1: original
    f1 = np.random.randn(n_samples)
    
    # Feature 2: correlated with 1
    f2 = 2 * f1 + np.random.randn(n_samples) * 0.5
    
    # Feature 3: relatively independent
    f3 = np.random.randn(n_samples)
    
    X = np.column_stack([f1, f2, f3])
    
    print(f"\nDataset shape: {X.shape}")
    print(f"Features: 3")
    
    # Standardize
    X_scaled = (X - X.mean(axis=0)) / X.std(axis=0)
    
    # Compute covariance matrix
    cov_matrix = np.cov(X_scaled.T)
    
    print(f"\nCovariance Matrix:")
    print(np.round(cov_matrix, 3))
    
    # Correlation matrix (normalized covariance)
    correlation = np.corrcoef(X_scaled.T)
    print(f"\nCorrelation Matrix:")
    print(np.round(correlation, 3))
    
    # Eigenanalysis
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    
    # Sort
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    print(f"\nEigenvalues: {np.round(eigenvalues, 3)}")
    print(f"Sum (should equal trace): {np.sum(eigenvalues):.3f} vs {np.trace(cov_matrix):.3f}")
    
    print(f"\nVariance explained by each eigenvalue:")
    var_explained = eigenvalues / np.sum(eigenvalues)
    for i, var in enumerate(var_explained):
        print(f"λ{i+1}: {var*100:.2f}%")
    
    return X, cov_matrix, correlation, eigenvalues, eigenvectors


# ============================================================================
# APPLICATION 5: SOLVING LEAST SQUARES OPTIMIZATION
# ============================================================================

def application_5_polynomial_fitting():
    """
    Fit polynomial to noisy data using least squares matrix algebra.
    """
    print("\n" + "=" * 70)
    print("APPLICATION 5: POLYNOMIAL FITTING WITH LEAST SQUARES")
    print("=" * 70)
    
    # Generate synthetic data: y = 2x^2 - 3x + 1 + noise
    np.random.seed(42)
    x = np.linspace(-5, 5, 50)
    true_coeffs = [1, -3, 2]  # constant, linear, quadratic
    y = true_coeffs[0] + true_coeffs[1]*x + true_coeffs[2]*x**2 + np.random.randn(50)*5
    
    print(f"True polynomial: y = 1 - 3x + 2x²")
    print(f"Data points: {len(x)}")
    print(f"Noise added: Yes")
    
    # Build design matrix for quadratic fit
    degree = 2
    X = np.column_stack([x**i for i in range(degree + 1)])
    
    print(f"\nDesign matrix shape: {X.shape}")
    print(f"Degree: {degree}")
    
    # Solve using normal equations: w = (X^T X)^-1 X^T y
    XtX = np.dot(X.T, X)
    Xty = np.dot(X.T, y)
    coefficients = np.linalg.solve(XtX, Xty)
    
    print(f"\nEstimated coefficients: {np.round(coefficients, 3)}")
    print(f"True coefficients: {true_coeffs}")
    
    # Predictions
    y_pred = np.dot(X, coefficients)
    
    # Residuals and metrics
    residuals = y - y_pred
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1 - (ss_res / ss_tot)
    rmse = np.sqrt(np.mean(residuals**2))
    
    print(f"\nR² Score: {r_squared:.6f}")
    print(f"RMSE: {rmse:.6f}")
    
    # Try higher degree for comparison
    print(f"\n--- Comparison with higher degree ---")
    
    for deg in [1, 2, 3, 4]:
        X_deg = np.column_stack([x**i for i in range(deg + 1)])
        coeff_deg = np.linalg.lstsq(X_deg, y, rcond=None)[0]
        y_pred_deg = np.dot(X_deg, coeff_deg)
        r2_deg = 1 - (np.sum((y - y_pred_deg)**2) / ss_tot)
        print(f"Degree {deg}: R² = {r2_deg:.6f}")
    
    return x, y, coefficients, X, y_pred


# ============================================================================
# APPLICATION 6: SPECTRAL CLUSTERING WITH EIGENVALUES
# ============================================================================

def application_6_spectral_clustering():
    """
    Simple spectral clustering using eigenvectors of Laplacian matrix.
    """
    print("\n" + "=" * 70)
    print("APPLICATION 6: SPECTRAL CLUSTERING")
    print("=" * 70)
    
    # Create sample data with two clusters
    np.random.seed(42)
    X, y_true = make_blobs(n_samples=100, centers=2, n_features=2, random_state=42)
    
    print(f"Dataset: 2D points with 2 clusters")
    print(f"Shape: {X.shape}")
    
    # Compute distance matrix
    from scipy.spatial.distance import pdist, squareform
    distances = squareform(pdist(X))
    
    # Build affinity matrix (Gaussian kernel)
    sigma = 2.0
    affinity = np.exp(-distances**2 / (2 * sigma**2))
    np.fill_diagonal(affinity, 0)  # Remove self-loops
    
    # Compute degree matrix
    degree = np.sum(affinity, axis=1)
    D = np.diag(degree)
    
    # Compute Laplacian: L = D - A
    laplacian = D - affinity
    
    print(f"\nAffinity matrix shape: {affinity.shape}")
    print(f"Laplacian matrix shape: {laplacian.shape}")
    
    # Eigendecomposition of Laplacian
    eigenvalues, eigenvectors = np.linalg.eig(laplacian)
    
    # Sort by eigenvalues
    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    print(f"\nFirst 5 eigenvalues: {np.round(eigenvalues[:5], 4)}")
    
    # Use first k eigenvectors as new features
    k = 2
    features_spectral = eigenvectors[:, 1:k+1]  # Skip first (all zeros)
    
    print(f"\nUsing {k} eigenvectors as features:")
    print(f"Spectral features shape: {features_spectral.shape}")
    
    # Simple clustering on spectral features (using sign of features)
    clusters = np.sign(features_spectral[:, 0])
    clusters[clusters < 0] = 0
    
    # Accuracy (permuted labels)
    accuracy = np.mean(clusters == (y_true == 1))
    accuracy = max(accuracy, 1 - accuracy)
    
    print(f"Clustering accuracy: {accuracy*100:.2f}%")
    
    return X, affinity, laplacian, eigenvalues, eigenvectors, features_spectral


# ============================================================================
# APPLICATION 7: PSEUDO-INVERSE FOR LEAST NORM SOLUTION
# ============================================================================

def application_7_pseudoinverse():
    """
    Use pseudo-inverse to find least norm solution to underdetermined systems.
    """
    print("\n" + "=" * 70)
    print("APPLICATION 7: PSEUDO-INVERSE FOR UNDERDETERMINED SYSTEMS")
    print("=" * 70)
    
    # Underdetermined system: 2 equations, 3 unknowns
    # We want the minimum norm solution
    A = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])
    b = np.array([6, 15])
    
    print(f"System: Ax = b")
    print(f"A ({A.shape[0]}x{A.shape[1]}):\n{A}")
    print(f"b: {b}")
    print(f"Underdetermined: 2 equations, 3 unknowns")
    
    # Method 1: Using pseudo-inverse directly
    A_pinv = np.linalg.pinv(A)
    x_pinv = np.dot(A_pinv, b)
    
    print(f"\nPseudo-inverse solution:")
    print(f"x = A⁺ @ b = {np.round(x_pinv, 4)}")
    print(f"||x||² = {np.linalg.norm(x_pinv)**2:.6f}")
    
    # Verify solution
    b_check = np.dot(A, x_pinv)
    print(f"Verification (Ax): {np.round(b_check, 4)}")
    print(f"Matches b? {np.allclose(b_check, b)}")
    
    # Method 2: Using SVD
    U, S, Vt = np.linalg.svd(A, full_matrices=True)
    
    # Compute pseudo-inverse manually
    # For A (m x n), U is (m x m), S is (k,), Vt is (n x n)
    # A+ = V @ S+ @ U^T, where S+ is (n x m)
    m, n = A.shape
    S_pinv = np.zeros((n, m))
    for i in range(len(S)):
        if S[i] > 1e-10:
            S_pinv[i, i] = 1 / S[i]
    
    A_pinv_svd = np.dot(Vt.T, np.dot(S_pinv, U.T))
    x_svd = np.dot(A_pinv_svd, b)
    
    print(f"\nUsing SVD:")
    print(f"Singular values: {np.round(S, 4)}")
    print(f"Solution: {np.round(x_svd, 4)}")
    print(f"Same as direct pseudo-inverse? {np.allclose(x_pinv, x_svd)}")
    
    # Find other solutions with same norm
    print(f"\nOther valid solutions:")
    null_space_basis = Vt[len(S):, :].T
    print(f"Null space dimension: {null_space_basis.shape[1]}")
    
    for i in range(null_space_basis.shape[1]):
        x_other = x_pinv + 0.1 * null_space_basis[:, i]
        b_check = np.dot(A, x_other)
        print(f"Solution {i+1}: {np.round(x_other, 4)}, ||x||² = {np.linalg.norm(x_other)**2:.6f}")
    
    return A, b, x_pinv, A_pinv


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Run all applications."""
    
    print("\n" + "=" * 70)
    print("LINEAR ALGEBRA APPLICATIONS IN MACHINE LEARNING")
    print("=" * 70)
    
    # Run all applications
    application_1_image_compression()
    application_2_pca_iris()
    application_3_collaborative_filtering()
    application_4_covariance_analysis()
    application_5_polynomial_fitting()
    application_6_spectral_clustering()
    application_7_pseudoinverse()
    
    print("\n" + "=" * 70)
    print("APPLICATIONS SUMMARY")
    print("=" * 70)
    print("""
Key Applications:
1. Image Compression: SVD for low-rank approximation
2. Dimensionality Reduction: PCA using eigenvectors
3. Collaborative Filtering: Matrix factorization with SVD
4. Covariance Analysis: Understanding feature relationships
5. Polynomial Fitting: Least squares regression
6. Spectral Clustering: Eigenvectors of Laplacian for clustering
7. Pseudo-Inverse: Solving underdetermined systems

Each application demonstrates how linear algebra forms the foundation
of machine learning algorithms and techniques.
    """)


if __name__ == "__main__":
    main()
