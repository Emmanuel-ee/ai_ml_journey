# Linear Algebra Quick Reference for ML

## Essential Formulas and Concepts

### 1. VECTORS

| Operation | Formula | NumPy |
|-----------|---------|-------|
| **Addition** | u + v | `u + v` |
| **Dot Product** | u · v = Σ(uᵢvᵢ) | `np.dot(u, v)` |
| **L2 Norm** | \|\|u\|\| = √(Σ uᵢ²) | `np.linalg.norm(u)` |
| **L1 Norm** | \|\|u\|\|₁ = Σ \|uᵢ\| | `np.linalg.norm(u, ord=1)` |
| **Angle** | cos(θ) = (u·v) / (\|\|u\||\|v\|\|) | `np.arccos(...)` |
| **Orthogonality** | u ⊥ v ⟹ u·v = 0 | Check if dot product ≈ 0 |

### 2. MATRICES

| Operation | Formula | NumPy |
|-----------|---------|-------|
| **Addition** | (A + B)[i,j] = A[i,j] + B[i,j] | `A + B` |
| **Multiplication** | (AB)[i,j] = Σₖ A[i,k]B[k,j] | `np.dot(A, B)` or `A @ B` |
| **Transpose** | (Aᵀ)[i,j] = A[j,i] | `A.T` |
| **Trace** | trace(A) = Σ A[i,i] | `np.trace(A)` |
| **Determinant** | det(A) | `np.linalg.det(A)` |
| **Rank** | rank(A) | `np.linalg.matrix_rank(A)` |
| **Frobenius Norm** | \|\|A\|\|_F = √(Σ aᵢⱼ²) | `np.linalg.norm(A, 'fro')` |

### 3. LINEAR SYSTEMS

| Problem | Solution | NumPy |
|---------|----------|-------|
| **Ax = b (square)** | x = A⁻¹b | `np.linalg.solve(A, b)` |
| **Ax ≈ b (overdetermined)** | x = (AᵀA)⁻¹Aᵀb | `np.linalg.lstsq(A, b)` |
| **Determinant nonzero** | Unique solution | Check `np.linalg.det(A) ≠ 0` |
| **Determinant = 0** | Singular matrix | No unique solution |

### 4. EIGENVALUES & EIGENVECTORS

| Concept | Formula | NumPy |
|---------|---------|-------|
| **Definition** | Av = λv | `np.linalg.eig(A)` |
| **Characteristic Eq.** | det(A - λI) = 0 | Computed internally |
| **Properties** | Σλᵢ = trace(A), ∏λᵢ = det(A) | Verify with computation |
| **Symmetric Matrix** | Real λ, orthogonal v | `np.linalg.eigh(A)` |
| **Largest Eigenvalue** | Dominant eigenvector | First element of sorted eigenvalues |

### 5. SINGULAR VALUE DECOMPOSITION

| Concept | Formula | NumPy |
|---------|---------|-------|
| **SVD** | A = UΣVᵀ | `U, s, Vt = np.linalg.svd(A)` |
| **Reconstruction** | A ≈ U₍ₖ₎Σ₍ₖ₎V₍ₖ₎ᵀ | Keep k largest singular values |
| **Rank** | rank(A) = number of nonzero σᵢ | Count non-zero singular values |
| **Pseudo-inverse** | A⁺ = VΣ⁺Uᵀ | `np.linalg.pinv(A)` |
| **Low-rank approx** | Minimize \|\|A - Aₖ\|\|_F | Use k largest σᵢ |

### 6. PRINCIPAL COMPONENT ANALYSIS

| Step | Formula | NumPy |
|------|---------|-------|
| **Standardize** | X' = (X - μ) / σ | `(X - mean) / std` |
| **Covariance** | C = (1/n)XXᵀ | `np.cov(X.T)` |
| **Eigen-decomp** | C = VΛVᵀ | `np.linalg.eig(C)` |
| **Project** | Z = XV | `np.dot(X, V)` |
| **Variance expl.** | λᵢ / Σλⱼ | `eigenvalues / sum(eigenvalues)` |

### 7. REGRESSION

| Concept | Formula | NumPy |
|---------|---------|-------|
| **Linear Reg.** | min\|\|Ax - b\|\|² | `np.linalg.lstsq(A, b)` |
| **Normal Eq.** | x = (AᵀA)⁻¹Aᵀb | `np.linalg.solve(ATA, ATb)` |
| **R² Score** | 1 - (SS_res / SS_tot) | Custom computation |
| **RMSE** | √(Σ(yᵢ - ŷᵢ)² / n) | `np.sqrt(np.mean(residuals²))` |

---

## Common Matrix Properties

### Positive Definite
- All eigenvalues > 0
- Determinant > 0
- Used in Cholesky decomposition

### Orthogonal
- Q·Qᵀ = I
- Preserves norms and angles
- Used in QR decomposition

### Symmetric
- A = Aᵀ
- Real eigenvalues
- Orthogonal eigenvectors

### Singular
- det(A) = 0
- Not invertible
- Rank < dimension

---

## Complexity and Stability

| Operation | Time | Stability | Notes |
|-----------|------|-----------|-------|
| Matrix mult | O(n³) | Stable | Use BLAS libraries |
| LU decomp | O(n³) | Moderate | For solving systems |
| QR decomp | O(n³) | High | Preferred for least squares |
| SVD | O(mn²) | Very High | Most expensive, most robust |
| Eigendecomp | O(n³) | Moderate | Sensitive to conditioning |
| Cholesky | O(n³) | Very High | Only for pos. definite |

---

## Numerical Considerations

### Condition Number
```
κ(A) = σ_max / σ_min

Large κ → ill-conditioned
Small perturbations → large solution changes
Use SVD-based pseudoinverse for ill-conditioned systems
```

### Rank Deficiency
```
rank(A) < min(m,n) → singular matrix
Cannot invert directly
Use pseudoinverse: A⁺ = VΣ⁺Uᵀ
```

### Orthonormality
```
Check: ||Qᵢ|| = 1 and Qᵢ·Qⱼ = 0
Better numerical properties than general vectors
Used in QR, SVD, spectral methods
```

---

## Quick Implementation Template

```python
import numpy as np
from scipy.linalg import svd, eigh

# 1. Data preparation
X = np.array([...])  # m x n matrix
X = (X - X.mean(axis=0)) / X.std(axis=0)  # Standardize

# 2. Covariance
cov = np.cov(X.T)  # n x n

# 3. Eigen-decomposition
eigenvals, eigenvecs = np.linalg.eigh(cov)  # For symmetric
idx = np.argsort(eigenvals)[::-1]
eigenvals = eigenvals[idx]
eigenvecs = eigenvecs[:, idx]

# 4. Dimensionality reduction
n_components = 2
X_reduced = np.dot(X, eigenvecs[:, :n_components])

# 5. Alternative: SVD directly
U, s, Vt = np.linalg.svd(X, full_matrices=False)
X_svd = U[:, :n_components] * s[:n_components]

# 6. Solve system
w = np.linalg.solve(X.T @ X, X.T @ y)

# 7. Pseudoinverse
X_pinv = np.linalg.pinv(X)
w = X_pinv @ y
```

---

## Resources for Deeper Learning

### Books
- **Linear Algebra and Its Applications** - Gilbert Strang
- **The Elements of Statistical Learning** - Hastie, Tibshirani, Friedman
- **Deep Learning** - Goodfellow, Bengio, Courville (Chapter 2)

### Online Resources
- **3Blue1Brown**: Essence of Linear Algebra (YouTube)
- **MIT OpenCourseWare**: 18.06 Linear Algebra (Gilbert Strang)
- **Fast.ai**: Computational Linear Algebra

### Libraries
- **NumPy**: Basic operations
- **SciPy**: Advanced decompositions
- **scikit-learn**: ML implementations
- **PyTorch/TensorFlow**: GPU-accelerated operations

---

## Key Takeaways

1. **Vectors** represent data points; operations measure similarity/distance
2. **Matrices** represent transformations; multiplication is composition
3. **Eigenvalues/eigenvectors** find principal directions and variance
4. **SVD** is the most robust decomposition for all matrices
5. **PCA** uses eigenvectors to reduce dimensions
6. **Least squares** solves overdetermined systems optimally
7. **Condition number** determines numerical stability
8. **Orthogonality** leads to numerically stable algorithms

Understanding these concepts deeply will unlock the mathematics behind most ML algorithms!
