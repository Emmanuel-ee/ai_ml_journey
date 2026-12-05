"""
Linear Algebra for Machine Learning - Code Examples
Comprehensive Python implementations with NumPy and SciPy
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd, eigh
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# SECTION 1: VECTORS AND BASIC OPERATIONS
# ============================================================================

def section_1_vectors():
    """
    Demonstrate vector operations: addition, scalar multiplication,
    dot product, and norms.
    """
    print("=" * 70)
    print("SECTION 1: VECTORS AND BASIC OPERATIONS")
    print("=" * 70)
    
    # Create vectors
    u = np.array([1, 2, 3])
    v = np.array([4, 5, 6])
    
    print(f"\nVector u: {u}")
    print(f"Vector v: {v}")
    
    # Vector addition
    addition = u + v
    print(f"\nVector addition (u + v): {addition}")
    
    # Scalar multiplication
    scalar = 2
    scaled = scalar * u
    print(f"Scalar multiplication (2 * u): {scaled}")
    
    # Dot product
    dot_product = np.dot(u, v)
    print(f"Dot product (u · v): {dot_product}")
    
    # Norms
    l2_norm = np.linalg.norm(u)  # Euclidean norm
    l1_norm = np.linalg.norm(u, ord=1)  # Manhattan norm
    print(f"\nL2 Norm (||u||): {l2_norm:.4f}")
    print(f"L1 Norm (||u||₁): {l1_norm:.4f}")
    
    # Angle between vectors (using dot product)
    cos_theta = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    angle_rad = np.arccos(np.clip(cos_theta, -1, 1))
    angle_deg = np.degrees(angle_rad)
    print(f"\nCosine similarity: {cos_theta:.4f}")
    print(f"Angle between vectors: {angle_deg:.2f}°")
    
    # Orthogonality check
    ortho_u = np.array([1, 0, 0])
    ortho_v = np.array([0, 1, 0])
    dot_ortho = np.dot(ortho_u, ortho_v)
    print(f"\nDot product of orthogonal vectors: {dot_ortho}")
    print("(0 means perpendicular)")
    
    # Vector normalization (unit vector)
    u_normalized = u / np.linalg.norm(u)
    print(f"\nNormalized u: {u_normalized}")
    print(f"Norm of normalized u: {np.linalg.norm(u_normalized):.4f}")
    
    return u, v


# ============================================================================
# SECTION 2: MATRICES AND BASIC OPERATIONS
# ============================================================================

def section_2_matrices():
    """
    Demonstrate matrix operations: creation, transposition, multiplication,
    and special matrices.
    """
    print("\n" + "=" * 70)
    print("SECTION 2: MATRICES AND BASIC OPERATIONS")
    print("=" * 70)
    
    # Create matrices
    A = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])
    
    B = np.array([
        [9, 8, 7],
        [6, 5, 4],
        [3, 2, 1]
    ])
    
    print("\nMatrix A:")
    print(A)
    print("\nMatrix B:")
    print(B)
    
    # Transpose
    A_T = A.T
    print("\nTranspose of A (A^T):")
    print(A_T)
    
    # Matrix addition
    C = A + B
    print("\nMatrix addition (A + B):")
    print(C)
    
    # Matrix multiplication
    C_mult = np.dot(A, B)
    print("\nMatrix multiplication (A · B):")
    print(C_mult)
    
    # Element-wise multiplication (Hadamard product)
    C_elem = A * B  # Element-wise, not A · B
    print("\nElement-wise multiplication (A ⊙ B):")
    print(C_elem)
    
    # Determinant
    det_A = np.linalg.det(A)
    print(f"\nDeterminant of A: {det_A:.6f}")
    print("(Close to 0 means singular matrix)")
    
    # Trace (sum of diagonal)
    trace_A = np.trace(A)
    print(f"Trace of A: {trace_A}")
    
    # Frobenius norm
    frob_norm = np.linalg.norm(A, 'fro')
    print(f"Frobenius norm of A: {frob_norm:.4f}")
    
    # Rank
    rank_A = np.linalg.matrix_rank(A)
    print(f"Rank of A: {rank_A}")
    
    # Identity matrix
    I = np.eye(3)
    print("\nIdentity matrix (I):")
    print(I)
    print(f"A · I = A? {np.allclose(np.dot(A, I), A)}")
    
    # Create an invertible matrix
    A_inv = np.array([
        [1, 2],
        [3, 4]
    ])
    A_inv_inv = np.linalg.inv(A_inv)
    print("\nInvertible matrix:")
    print(A_inv)
    print("\nIts inverse:")
    print(A_inv_inv)
    print(f"A · A^-1 = I? {np.allclose(np.dot(A_inv, A_inv_inv), np.eye(2))}")
    
    return A, B


# ============================================================================
# SECTION 3: LINEAR SYSTEMS AND LEAST SQUARES
# ============================================================================

def section_3_linear_systems():
    """
    Solve linear systems Ax = b and demonstrate least squares solutions.
    """
    print("\n" + "=" * 70)
    print("SECTION 3: LINEAR SYSTEMS AND LEAST SQUARES")
    print("=" * 70)
    
    # Case 1: Square system with unique solution
    print("\n--- Case 1: Square System (Unique Solution) ---")
    A_square = np.array([
        [1, 2],
        [3, 4]
    ])
    b_square = np.array([5, 11])
    
    x_square = np.linalg.solve(A_square, b_square)
    print(f"System: Ax = b")
    print(f"A:\n{A_square}")
    print(f"b: {b_square}")
    print(f"Solution x: {x_square}")
    print(f"Verification (Ax): {np.dot(A_square, x_square)}")
    
    # Case 2: Overdetermined system (least squares)
    print("\n--- Case 2: Overdetermined System (Least Squares) ---")
    # 3 equations, 2 unknowns - no exact solution
    A_over = np.array([
        [1, 1],
        [1, 2],
        [1, 3]
    ])
    b_over = np.array([2, 3, 5])
    
    # Least squares solution: x = (A^T A)^-1 A^T b
    x_least_sq = np.linalg.lstsq(A_over, b_over, rcond=None)[0]
    print(f"Overdetermined system (more equations than unknowns)")
    print(f"A (3x2):\n{A_over}")
    print(f"b: {b_over}")
    print(f"Least squares solution: {x_least_sq}")
    
    # Calculate residual
    residual = np.dot(A_over, x_least_sq) - b_over
    residual_norm = np.linalg.norm(residual)
    print(f"Residual (Ax - b): {residual}")
    print(f"Residual norm: {residual_norm:.6f}")
    
    # Case 3: Underdetermined system (infinite solutions)
    print("\n--- Case 3: Underdetermined System (Infinite Solutions) ---")
    # 2 equations, 3 unknowns
    A_under = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])
    b_under = np.array([7, 8])
    
    # Find least norm solution
    x_under = np.linalg.lstsq(A_under, b_under, rcond=None)[0]
    print(f"Underdetermined system (fewer equations than unknowns)")
    print(f"A (2x3):\n{A_under}")
    print(f"b: {b_under}")
    print(f"Least norm solution: {x_under}")
    print(f"Verification (Ax): {np.dot(A_under, x_under)}")
    
    return A_square, b_square, A_over, b_over


# ============================================================================
# SECTION 4: EIGENVALUES AND EIGENVECTORS
# ============================================================================

def section_4_eigenanalysis():
    """
    Compute eigenvalues and eigenvectors, and understand their properties.
    """
    print("\n" + "=" * 70)
    print("SECTION 4: EIGENVALUES AND EIGENVECTORS")
    print("=" * 70)
    
    # Symmetric matrix (guaranteed real eigenvalues)
    A = np.array([
        [4, 1],
        [1, 3]
    ])
    
    print("\nMatrix A:")
    print(A)
    print("(This is symmetric: A = A^T)")
    
    # Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(A)
    
    print(f"\nEigenvalues: {eigenvalues}")
    print(f"\nEigenvectors:\n{eigenvectors}")
    
    # Verify: A * v = λ * v
    print("\nVerification: Av = λv")
    for i, (lam, v) in enumerate(zip(eigenvalues, eigenvectors.T)):
        Av = np.dot(A, v)
        lambda_v = lam * v
        print(f"\nEigenvector {i+1}: {v}")
        print(f"Eigenvalue {i+1}: {lam:.4f}")
        print(f"Av: {Av}")
        print(f"λv: {lambda_v}")
        print(f"Equal? {np.allclose(Av, lambda_v)}")
    
    # Properties
    print(f"\nProperties:")
    print(f"Sum of eigenvalues: {np.sum(eigenvalues):.4f}")
    print(f"Trace of A: {np.trace(A):.4f}")
    print(f"Product of eigenvalues: {np.prod(eigenvalues):.4f}")
    print(f"Determinant of A: {np.linalg.det(A):.4f}")
    
    # Orthogonality of eigenvectors
    dot_product = np.dot(eigenvectors[:, 0], eigenvectors[:, 1])
    print(f"\nDot product of eigenvectors: {dot_product:.10f}")
    print("(Close to 0 means orthogonal)")
    
    # 3x3 symmetric matrix
    print("\n" + "-" * 70)
    print("3x3 Example:")
    A3 = np.array([
        [6, -1, 0],
        [-1, 5, -1],
        [0, -1, 4]
    ])
    
    eigenvals3, eigenvecs3 = np.linalg.eig(A3)
    print(f"\nEigenvalues (sorted): {np.sort(eigenvals3)[::-1]}")
    
    return A, eigenvalues, eigenvectors


# ============================================================================
# SECTION 5: SINGULAR VALUE DECOMPOSITION
# ============================================================================

def section_5_svd():
    """
    Demonstrate Singular Value Decomposition and its applications.
    """
    print("\n" + "=" * 70)
    print("SECTION 5: SINGULAR VALUE DECOMPOSITION (SVD)")
    print("=" * 70)
    
    # Non-square matrix
    A = np.array([
        [1, 0, 0],
        [0, 2, 0],
        [0, 0, 3],
        [0, 0, 0]
    ])
    
    print("\nMatrix A (4x3):")
    print(A)
    
    # Compute SVD: A = U Σ V^T
    U, singular_values, Vt = np.linalg.svd(A, full_matrices=True)
    
    print("\nSingular Value Decomposition: A = UΣV^T")
    print(f"\nU (4x4):\n{U}")
    print(f"\nSingular values: {singular_values}")
    print(f"\nV^T (3x3):\n{Vt}")
    
    # Reconstruct A
    Sigma = np.zeros((4, 3))
    np.fill_diagonal(Sigma, singular_values)
    A_reconstructed = np.dot(U, np.dot(Sigma, Vt))
    
    print(f"\nReconstructed A:\n{A_reconstructed}")
    print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed):.10f}")
    
    # Low-rank approximation
    print("\n" + "-" * 70)
    print("Low-Rank Approximation:")
    
    # Keep only first k singular values
    k = 2
    U_k = U[:, :k]
    Sigma_k = np.diag(singular_values[:k])
    Vt_k = Vt[:k, :]
    A_lowrank = np.dot(U_k, np.dot(Sigma_k, Vt_k))
    
    print(f"\nKeeping only {k} singular values:")
    print(f"Approximation rank: {k}")
    print(f"Original rank: {len(singular_values)}")
    print(f"Approximation error: {np.linalg.norm(A - A_lowrank):.6f}")
    
    # Pseudoinverse: A^+ = V Σ^+ U^T
    print("\n" + "-" * 70)
    print("Pseudoinverse:")
    
    # Compute pseudoinverse
    A_pinv = np.linalg.pinv(A)
    print(f"Pseudoinverse A^+ (3x4):\n{A_pinv}")
    
    # For overdetermined systems
    A_rect = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])
    b_rect = np.array([1, 2, 3])
    
    # Least squares using pseudoinverse
    x_pinv = np.dot(A_rect.T, np.linalg.lstsq(A_rect, b_rect, rcond=None)[0])
    print(f"\nUsing pseudoinverse for least squares:")
    print(f"A (3x2) @ x ≈ b")
    print(f"x = A^+ @ b = {x_pinv}")
    
    return A, U, singular_values, Vt


# ============================================================================
# SECTION 6: PRINCIPAL COMPONENT ANALYSIS (PCA)
# ============================================================================

def section_6_pca():
    """
    Implement Principal Component Analysis from scratch.
    """
    print("\n" + "=" * 70)
    print("SECTION 6: PRINCIPAL COMPONENT ANALYSIS (PCA)")
    print("=" * 70)
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 100
    
    # Create correlated 2D data
    x = np.random.randn(n_samples)
    y = 2 * x + np.random.randn(n_samples) * 0.5
    X = np.column_stack([x, y])
    
    print(f"Original data shape: {X.shape}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Number of samples: {X.shape[0]}")
    
    # Step 1: Standardize data
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X_normalized = (X - X_mean) / X_std
    
    print(f"\nMean: {X_mean}")
    print(f"Std: {X_std}")
    
    # Step 2: Compute covariance matrix
    cov_matrix = np.cov(X_normalized.T)
    print(f"\nCovariance matrix:\n{cov_matrix}")
    
    # Step 3: Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    
    # Sort by eigenvalues (descending)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    print(f"\nEigenvalues: {eigenvalues}")
    print(f"Eigenvectors:\n{eigenvectors}")
    
    # Explained variance
    total_variance = np.sum(eigenvalues)
    explained_variance = eigenvalues / total_variance
    cumulative_variance = np.cumsum(explained_variance)
    
    print(f"\nVariance explained by each component:")
    for i, (var, cum_var) in enumerate(zip(explained_variance, cumulative_variance)):
        print(f"PC{i+1}: {var*100:.2f}% (cumulative: {cum_var*100:.2f}%)")
    
    # Step 4: Project onto principal components
    n_components = 1
    principal_components = eigenvectors[:, :n_components]
    X_pca = np.dot(X_normalized, principal_components)
    
    print(f"\nProjected onto {n_components} principal component:")
    print(f"Shape: {X_pca.shape}")
    print(f"First 5 samples:\n{X_pca[:5]}")
    
    # Step 5: Reconstruct
    X_reconstructed = np.dot(X_pca, principal_components.T)
    reconstruction_error = np.linalg.norm(X_normalized - X_reconstructed)
    print(f"\nReconstruction error: {reconstruction_error:.6f}")
    
    # Visualization preparation
    return X, X_normalized, X_pca, eigenvectors, eigenvalues


# ============================================================================
# SECTION 7: LINEAR REGRESSION WITH MATRIX ALGEBRA
# ============================================================================

def section_7_linear_regression():
    """
    Solve linear regression using matrix algebra.
    """
    print("\n" + "=" * 70)
    print("SECTION 7: LINEAR REGRESSION WITH MATRIX ALGEBRA")
    print("=" * 70)
    
    # Generate synthetic data: y = 2x + 1 + noise
    np.random.seed(42)
    n_samples = 50
    X_raw = np.linspace(0, 10, n_samples)
    y = 2 * X_raw + 1 + np.random.randn(n_samples) * 2
    
    # Add bias term (column of 1s)
    X = np.column_stack([np.ones(n_samples), X_raw])
    
    print(f"Data shape: X={X.shape}, y={y.shape}")
    print("Model: y = w₀ + w₁*x + ε")
    
    # Solution: w = (X^T X)^-1 X^T y
    XtX = np.dot(X.T, X)
    Xty = np.dot(X.T, y)
    w = np.linalg.solve(XtX, Xty)
    
    print(f"\nSolution (w₀, w₁): {w}")
    print(f"True parameters: (1.0, 2.0)")
    
    # Predictions
    y_pred = np.dot(X, w)
    
    # Error metrics
    residuals = y - y_pred
    mse = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    r_squared = 1 - (np.sum(residuals**2) / np.sum((y - np.mean(y))**2))
    
    print(f"\nMean Squared Error: {mse:.6f}")
    print(f"Root Mean Squared Error: {rmse:.6f}")
    print(f"R² Score: {r_squared:.6f}")
    
    # Alternative: using pseudoinverse
    w_pinv = np.dot(np.linalg.pinv(X), y)
    print(f"\nUsing pseudoinverse: {w_pinv}")
    print(f"Same result? {np.allclose(w, w_pinv)}")
    
    return X, y, w, y_pred


# ============================================================================
# SECTION 8: MATRIX NORMS AND CONDITIONING
# ============================================================================

def section_8_norms_conditioning():
    """
    Demonstrate matrix norms and condition numbers.
    """
    print("\n" + "=" * 70)
    print("SECTION 8: MATRIX NORMS AND CONDITIONING")
    print("=" * 70)
    
    A = np.array([
        [1, 2],
        [3, 4]
    ])
    
    print("\nMatrix A:")
    print(A)
    
    # Frobenius norm
    frob_norm = np.linalg.norm(A, 'fro')
    print(f"\nFrobenius Norm: {frob_norm:.6f}")
    print("(√(sum of squared elements))")
    
    # Spectral norm (largest singular value)
    spec_norm = np.linalg.norm(A, 2)
    print(f"Spectral Norm (L2): {spec_norm:.6f}")
    print("(largest singular value)")
    
    # Other norms
    l1_norm = np.linalg.norm(A, 1)
    linf_norm = np.linalg.norm(A, np.inf)
    print(f"L1 Norm (max column sum): {l1_norm:.6f}")
    print(f"L∞ Norm (max row sum): {linf_norm:.6f}")
    
    # Condition number
    cond_number = np.linalg.cond(A)
    print(f"\nCondition number (L2): {cond_number:.6f}")
    print("(ratio of largest to smallest singular value)")
    print("- Large condition number → ill-conditioned matrix")
    print("- Small changes in b lead to large changes in x")
    
    # Ill-conditioned matrix example
    print("\n" + "-" * 70)
    print("Ill-Conditioned Matrix Example:")
    
    ill_cond = np.array([
        [1, 1],
        [1, 1.0001]
    ])
    
    cond_ill = np.linalg.cond(ill_cond)
    print(f"\nMatrix:\n{ill_cond}")
    print(f"Condition number: {cond_ill:.2f}")
    
    # Demonstrate sensitivity
    b1 = np.array([2, 2.0001])
    b2 = np.array([2, 2])
    
    x1 = np.linalg.solve(ill_cond, b1)
    x2 = np.linalg.solve(ill_cond, b2)
    
    print(f"\nSmall change in b:")
    print(f"Δb = {b1 - b2}")
    print(f"Δx = {x1 - x2}")
    print(f"Relative change in b: {np.linalg.norm(b1-b2)/np.linalg.norm(b2)*100:.6f}%")
    print(f"Relative change in x: {np.linalg.norm(x1-x2)/np.linalg.norm(x2)*100:.2f}%")
    
    return A, cond_number


# ============================================================================
# SECTION 9: MATRIX DECOMPOSITIONS SUMMARY
# ============================================================================

def section_9_decompositions_summary():
    """
    Summary of common matrix decompositions and their uses.
    """
    print("\n" + "=" * 70)
    print("SECTION 9: MATRIX DECOMPOSITIONS SUMMARY")
    print("=" * 70)
    
    decompositions = {
        "LU Decomposition": {
            "Form": "A = LU",
            "Use": "Solving systems, computing determinants",
            "Properties": "L is lower triangular, U is upper triangular",
            "Stability": "Medium"
        },
        "QR Decomposition": {
            "Form": "A = QR",
            "Use": "Least squares problems, orthonormalization",
            "Properties": "Q is orthogonal, R is upper triangular",
            "Stability": "High"
        },
        "SVD": {
            "Form": "A = UΣV^T",
            "Use": "Dimensionality reduction, pseudoinverse, low-rank approx",
            "Properties": "U, V orthogonal; Σ diagonal with singular values",
            "Stability": "Very High"
        },
        "Eigendecomposition": {
            "Form": "A = QΛQ^-1",
            "Use": "Spectral methods, PCA, matrix functions",
            "Properties": "Only for square matrices; Q = eigenvectors, Λ = eigenvalues",
            "Stability": "Medium (depends on condition number)"
        },
        "Cholesky": {
            "Form": "A = LL^T",
            "Use": "Solving positive definite systems efficiently",
            "Properties": "Only for symmetric positive definite matrices",
            "Stability": "Very High"
        }
    }
    
    for name, props in decompositions.items():
        print(f"\n{name}:")
        for key, value in props.items():
            print(f"  {key}: {value}")
    
    # Demonstrate QR decomposition
    print("\n" + "-" * 70)
    print("QR Decomposition Example:")
    
    A = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 10]
    ])
    
    Q, R = np.linalg.qr(A)
    
    print(f"\nOriginal matrix A:\n{A}")
    print(f"\nQ (orthogonal):\n{Q}")
    print(f"\nR (upper triangular):\n{R}")
    print(f"\nReconstruction error: {np.linalg.norm(A - np.dot(Q, R)):.10f}")
    
    # Verify Q is orthogonal: Q^T Q = I
    QtQ = np.dot(Q.T, Q)
    print(f"\nQ^T Q (should be I):\n{QtQ}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Run all demonstrations."""
    
    print("\n" + "=" * 70)
    print("LINEAR ALGEBRA FOR MACHINE LEARNING - COMPREHENSIVE GUIDE")
    print("=" * 70)
    
    # Run all sections
    section_1_vectors()
    section_2_matrices()
    section_3_linear_systems()
    section_4_eigenanalysis()
    section_5_svd()
    section_6_pca()
    section_7_linear_regression()
    section_8_norms_conditioning()
    section_9_decompositions_summary()
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
Key Concepts Covered:
1. Vectors: Addition, dot product, norms, angles
2. Matrices: Operations, transposition, determinants, inverses
3. Linear Systems: Solving Ax=b, least squares solutions
4. Eigenanalysis: Finding eigenvalues and eigenvectors
5. SVD: Decomposing matrices for approximation
6. PCA: Dimensionality reduction using eigenvectors
7. Regression: Matrix formulation for linear regression
8. Norms & Conditioning: Matrix properties and numerical stability
9. Decompositions: LU, QR, SVD, Eigen, Cholesky

Machine Learning Applications:
- Principal Component Analysis (dimensionality reduction)
- Linear Regression (optimization)
- Eigenfaces (face recognition)
- Spectral Clustering (graph analysis)
- Image Compression (SVD)
- Latent Semantic Analysis (NLP)
    """)


if __name__ == "__main__":
    main()
