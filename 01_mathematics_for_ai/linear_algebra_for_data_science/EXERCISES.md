# Linear Algebra for ML - Practice Exercises

Complete these exercises to reinforce your understanding. Solutions are provided below.

---

## 🏋️ Level 1: Beginner (Vectors & Matrices)

### Exercise 1.1: Vector Operations
Given vectors:
- u = [1, 2, 3]
- v = [4, 5, 6]

**Tasks:**
1. Compute u + v
2. Compute 2u - v
3. Compute u · v (dot product)
4. Compute ||u|| (L2 norm)
5. Find angle between u and v

```python
import numpy as np

u = np.array([1, 2, 3])
v = np.array([4, 5, 6])

# Your code here
print("u + v =", u + v)
print("2u - v =", 2*u - v)
print("u · v =", np.dot(u, v))
print("||u|| =", np.linalg.norm(u))
cos_angle = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
angle = np.arccos(cos_angle)
print("Angle (radians) =", angle)
print("Angle (degrees) =", np.degrees(angle))
```

**Expected Output:**
- u + v = [5 7 9]
- 2u - v = [-2, -1, 0]
- u · v = 32
- ||u|| ≈ 3.742
- Angle ≈ 0.226 rad ≈ 12.93°

---

### Exercise 1.2: Matrix Properties
Given matrix:
```
A = [[1, 2, 3],
     [4, 5, 6],
     [7, 8, 9]]
```

**Tasks:**
1. Compute A^T (transpose)
2. Compute trace(A)
3. Compute det(A)
4. Compute rank(A)
5. Compute ||A||_F (Frobenius norm)

```python
A = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print("A^T =\n", A.T)
print("trace(A) =", np.trace(A))
print("det(A) =", np.linalg.det(A))
print("rank(A) =", np.linalg.matrix_rank(A))
print("||A||_F =", np.linalg.norm(A, 'fro'))
```

**Expected Output:**
- rank(A) = 2 (linearly dependent rows)
- det(A) ≈ 0 (singular matrix)
- ||A||_F ≈ 16.88

---

## 🏋️ Level 2: Intermediate (Linear Systems & Eigenanalysis)

### Exercise 2.1: Solve Linear Systems
Solve the following systems:

**System 1 (Unique solution):**
```
x + 2y = 5
3x + 4y = 11
```

**System 2 (Least squares - overdetermined):**
```
x + y = 2
x + 2y = 3
x + 3y = 5
```

```python
# System 1
A1 = np.array([[1, 2],
               [3, 4]], dtype=float)
b1 = np.array([5, 11], dtype=float)
x1 = np.linalg.solve(A1, b1)
print("System 1 solution:", x1)
print("Verification (Ax):", np.dot(A1, x1))

# System 2 (overdetermined)
A2 = np.array([[1, 1],
               [1, 2],
               [1, 3]], dtype=float)
b2 = np.array([2, 3, 5], dtype=float)
x2 = np.linalg.lstsq(A2, b2, rcond=None)[0]
print("\nSystem 2 (least squares) solution:", x2)
print("Residual:", np.dot(A2, x2) - b2)
```

**Expected Output:**
- System 1: x = [1, 2]
- System 2: x ≈ [0.333, 1.5], residual norm ≈ 0.408

---

### Exercise 2.2: Eigenanalysis
Given symmetric matrix:
```
A = [[4, 1],
     [1, 3]]
```

**Tasks:**
1. Find eigenvalues
2. Find eigenvectors
3. Verify Av = λv
4. Check orthogonality of eigenvectors

```python
A = np.array([[4, 1],
              [1, 3]], dtype=float)

eigenvalues, eigenvectors = np.linalg.eig(A)

print("Eigenvalues:", eigenvalues)
print("Eigenvectors:\n", eigenvectors)

# Verify Av = λv
for i, (lam, v) in enumerate(zip(eigenvalues, eigenvectors.T)):
    Av = np.dot(A, v)
    lambda_v = lam * v
    print(f"\nEigenpair {i+1}:")
    print(f"  λ = {lam:.4f}")
    print(f"  Av = {Av}")
    print(f"  λv = {lambda_v}")
    print(f"  Equal? {np.allclose(Av, lambda_v)}")

# Check orthogonality
dot_product = np.dot(eigenvectors[:, 0], eigenvectors[:, 1])
print(f"\nDot product of eigenvectors: {dot_product:.10f}")
print(f"Orthogonal? {np.abs(dot_product) < 1e-10}")
```

**Expected Output:**
- Eigenvalues: approximately [4.618, 2.382]
- Eigenvectors are orthogonal (dot product ≈ 0)

---

## 🏋️ Level 3: Advanced (SVD & Applications)

### Exercise 3.1: SVD and Low-Rank Approximation
Given matrix:
```
A = [[1, 2, 3],
     [4, 5, 6],
     [7, 8, 9],
     [10, 11, 12]]
```

**Tasks:**
1. Compute full SVD: A = UΣV^T
2. Reconstruct A from full SVD
3. Create rank-1 approximation
4. Compare reconstruction errors

```python
A = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9],
              [10, 11, 12]], dtype=float)

# Full SVD
U, s, Vt = np.linalg.svd(A, full_matrices=True)

print("A shape:", A.shape)
print("U shape:", U.shape)
print("s shape:", s.shape)
print("Vt shape:", Vt.shape)
print("Singular values:", s)

# Reconstruct
Sigma = np.zeros(A.shape)
np.fill_diagonal(Sigma, s)
A_reconstructed = U @ Sigma @ Vt
error_full = np.linalg.norm(A - A_reconstructed)
print(f"\nFull reconstruction error: {error_full:.10f}")

# Rank-1 approximation
k = 1
U_k = U[:, :k]
s_k = s[:k]
Vt_k = Vt[:k, :]
Sigma_k = np.diag(s_k)
A_rank1 = U_k @ Sigma_k @ Vt_k

error_rank1 = np.linalg.norm(A - A_rank1)
error_norm = error_rank1 / np.linalg.norm(A)
print(f"Rank-1 error: {error_rank1:.4f}")
print(f"Relative error: {error_norm:.4f}")
```

**Expected Output:**
- Full reconstruction error ≈ 0 (numerical precision limit)
- Rank-1 relative error ≈ 0.0968
- Singular values show rapid decay

---

### Exercise 3.2: PCA Implementation
Implement PCA from scratch:

```python
# Generate synthetic data
np.random.seed(42)
x = np.random.randn(100)
y = 2*x + np.random.randn(100)*0.5
X = np.column_stack([x, y])

# 1. Standardize
X_mean = X.mean(axis=0)
X_std = X.std(axis=0)
X_normalized = (X - X_mean) / X_std

# 2. Covariance matrix
cov_matrix = np.cov(X_normalized.T)
print("Covariance matrix:\n", cov_matrix)

# 3. Eigendecomposition
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# 4. Variance explained
var_explained = eigenvalues / np.sum(eigenvalues)
print(f"Variance explained: {var_explained}")
print(f"Cumulative variance: {np.cumsum(var_explained)}")

# 5. Project to 1D
n_components = 1
X_pca = np.dot(X_normalized, eigenvectors[:, :n_components])
print(f"\nPCA projection shape: {X_pca.shape}")
print(f"First 5 projections: {X_pca[:5].flatten()}")

# 6. Reconstruction
X_reconstructed = np.dot(X_pca, eigenvectors[:, :n_components].T)
error = np.linalg.norm(X_normalized - X_reconstructed)
print(f"Reconstruction error: {error:.4f}")
```

**Expected Output:**
- 2D data reduced to 1D
- Variance explained by PC1 ≈ 0.80 (80%)
- Variance explained by PC2 ≈ 0.20 (20%)

---

### Exercise 3.3: Matrix Factorization for Collaborative Filtering
Given user-movie ratings (incomplete):
```
     Movie1  Movie2  Movie3  Movie4
User1   5      4       ?       1
User2   4      5       ?       1
User3   1      1       5       4
User4   1      ?       4       5
```

**Tasks:**
1. Fill missing values with item mean
2. Apply SVD
3. Predict missing ratings using k=2 factors
4. Evaluate predictions on held-out data

```python
# Rating matrix
ratings = np.array([
    [5, 4, 0, 1],
    [4, 5, 0, 1],
    [1, 1, 5, 4],
    [1, 0, 4, 5]
], dtype=float)

# Fill with item mean
item_means = np.array([np.mean(ratings[ratings[:, j] > 0, j]) 
                       for j in range(ratings.shape[1])])
ratings_filled = ratings.copy()
for i in range(ratings.shape[0]):
    for j in range(ratings.shape[1]):
        if ratings_filled[i, j] == 0:
            ratings_filled[i, j] = item_means[j]

# SVD with k=2
U, s, Vt = np.linalg.svd(ratings_filled, full_matrices=False)
k = 2
U_k = U[:, :k]
s_k = s[:k]
Vt_k = Vt[:k, :]
ratings_predicted = U_k @ np.diag(s_k) @ Vt_k

print("Original ratings:")
print(ratings)
print("\nPredicted ratings:")
print(np.round(ratings_predicted, 2))
print("\nMissing value predictions:")
for i in range(ratings.shape[0]):
    for j in range(ratings.shape[1]):
        if ratings[i, j] == 0:
            print(f"User {i+1}, Movie {j+1}: {ratings_predicted[i, j]:.2f}")
```

**Expected Output:**
- Predictions should be reasonable (1-5 scale)
- Known ratings should be approximately reconstructed

---

## 🧪 Challenge Exercises

### Challenge 1: Image Compression
Compress an image using SVD. Create a small image (or use a real image), apply SVD, and compare file sizes for different compression ratios.

### Challenge 2: Dimensionality Reduction
Load a high-dimensional dataset (e.g., MNIST digits, Iris, Wine) and:
1. Apply PCA manually
2. Compare to sklearn.PCA
3. Visualize in 2D/3D
4. Measure classification accuracy with/without PCA

### Challenge 3: Spectral Clustering
Implement basic spectral clustering:
1. Create affinity matrix from data
2. Compute Laplacian
3. Find eigenvectors
4. Cluster using eigenvector components

### Challenge 4: Numerical Stability
Create an ill-conditioned matrix and:
1. Solve a system using direct inversion
2. Solve using SVD
3. Compare stability and accuracy
4. Explain why SVD is better

---

## 📚 Solution Template

Create a file `solutions.py`:

```python
"""
Solutions to Linear Algebra Exercises
"""

import numpy as np

# Exercise 1.1: Vector Operations
def exercise_1_1():
    u = np.array([1, 2, 3], dtype=float)
    v = np.array([4, 5, 6], dtype=float)
    
    print("Exercise 1.1: Vector Operations")
    print(f"u + v = {u + v}")
    print(f"2u - v = {2*u - v}")
    print(f"u · v = {np.dot(u, v)}")
    print(f"||u|| = {np.linalg.norm(u):.4f}")
    
    cos_angle = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    angle = np.arccos(np.clip(cos_angle, -1, 1))
    print(f"Angle = {np.degrees(angle):.2f}°")
    print()

# Exercise 1.2: Matrix Properties
def exercise_1_2():
    A = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]], dtype=float)
    
    print("Exercise 1.2: Matrix Properties")
    print(f"A^T =\n{A.T}")
    print(f"trace(A) = {np.trace(A)}")
    print(f"det(A) = {np.linalg.det(A):.6f}")
    print(f"rank(A) = {np.linalg.matrix_rank(A)}")
    print(f"||A||_F = {np.linalg.norm(A, 'fro'):.4f}")
    print()

# ... continue for other exercises

if __name__ == "__main__":
    exercise_1_1()
    exercise_1_2()
    # ... call other exercises
```

---

## 🎓 Learning Tips

1. **Don't skip hand calculations** - Do 2×2 examples by hand first
2. **Modify the code** - Change parameters and observe results
3. **Visualize results** - Plot vectors, matrices, projections
4. **Verify properties** - Check mathematical properties hold
5. **Combine exercises** - Apply PCA to collaborative filtering data
6. **Compare methods** - Solve same problem different ways
7. **Think numerically** - Consider numerical stability and precision

---

## ✅ Self-Check

After completing these exercises, you should understand:

- [ ] How to compute vector operations and norms
- [ ] Matrix operations and properties
- [ ] How to solve linear systems
- [ ] Eigenvalue decomposition and its geometric meaning
- [ ] SVD and low-rank approximations
- [ ] PCA implementation and interpretation
- [ ] Applications of linear algebra in ML
- [ ] Numerical stability considerations

---

## 🚀 Next Steps

1. Run these exercises to verify understanding
2. Modify them to test edge cases
3. Create visualizations of results
4. Apply to your own datasets
5. Combine multiple concepts in a project

Happy practicing! 💪
