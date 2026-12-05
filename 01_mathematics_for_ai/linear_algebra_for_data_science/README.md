# Linear Algebra for Machine Learning

A comprehensive guide to essential linear algebra concepts used in machine learning, with practical Python code examples.

## Table of Contents

1. [Vectors and Scalars](#vectors-and-scalars)
2. [Matrices](#matrices)
3. [Matrix Operations](#matrix-operations)
4. [Systems of Linear Equations](#systems-of-linear-equations)
5. [Vector Spaces and Linear Independence](#vector-spaces-and-linear-independence)
6. [Eigenvalues and Eigenvectors](#eigenvalues-and-eigenvectors)
7. [Singular Value Decomposition (SVD)](#singular-value-decomposition)
8. [Applications in Machine Learning](#applications-in-machine-learning)

---

## 1. Vectors and Scalars

### Concept
- **Scalar**: A single number (0-dimensional)
- **Vector**: An array of numbers (1-dimensional)

### Mathematical Notation
```
Scalar: x ∈ ℝ
Vector: v ∈ ℝⁿ where v = [v₁, v₂, ..., vₙ]
```

### Why It Matters for ML
- Features are represented as vectors
- Each data point is a vector in high-dimensional space
- Distances between vectors measure similarity

### Key Operations

#### 1. Vector Addition
```
u + v = [u₁ + v₁, u₂ + v₂, ..., uₙ + vₙ]
```

#### 2. Scalar Multiplication
```
c·v = [c·v₁, c·v₂, ..., c·vₙ]
```

#### 3. Dot Product (Inner Product)
```
u · v = Σ(uᵢ·vᵢ) = u₁v₁ + u₂v₂ + ... + uₙvₙ
```
**Geometric Interpretation**: u · v = ||u|| ||v|| cos(θ)
- Measures similarity between vectors
- If u·v = 0, vectors are orthogonal (perpendicular)

#### 4. Vector Norm (Magnitude)
```
L2 Norm: ||v|| = √(Σ vᵢ²)
L1 Norm: ||v|| = Σ |vᵢ|
```

---

## 2. Matrices

### Concept
A matrix is a 2-dimensional array of numbers with shape (m × n):
- m rows and n columns
- Used to represent linear transformations
- Collections of vectors

### Matrix Notation
```
A ∈ ℝᵐˣⁿ = 
[a₁₁  a₁₂  ...  a₁ₙ]
[a₂₁  a₂₂  ...  a₂ₙ]
[...  ...  ...  ...]
[aₘ₁  aₘ₂  ...  aₘₙ]
```

### Special Matrix Types

#### Identity Matrix (I)
```
I = [1  0  0]
    [0  1  0]
    [0  0  1]
```
Property: A · I = A

#### Transpose (Aᵀ)
```
If A is m×n, then Aᵀ is n×m
Rows become columns and columns become rows
```

#### Inverse (A⁻¹)
```
A · A⁻¹ = I
Only exists for square, full-rank matrices
```

#### Orthogonal Matrix
```
Q · Qᵀ = I (columns are orthonormal)
```

---

## 3. Matrix Operations

### 1. Matrix Multiplication
For matrices A (m×p) and B (p×n), result C (m×n):
```
C[i,j] = Σ(A[i,k] · B[k,j]) for k = 1 to p
```

**Key Property**: Matrix multiplication is NOT commutative
```
A·B ≠ B·A (in general)
```

### 2. Element-wise Multiplication (Hadamard Product)
```
A ⊙ B means multiply corresponding elements
```

### 3. Frobenius Norm
```
||A||_F = √(Σ aᵢⱼ²) = √(trace(AᵀA))
```

### 4. Trace
```
trace(A) = Σ aᵢᵢ (sum of diagonal elements)
```

---

## 4. Systems of Linear Equations

### Problem
Solve: Ax = b
```
Where A is m×n matrix, x is unknown vector, b is result vector
```

### Three Cases
1. **Unique Solution**: A is square and invertible → x = A⁻¹b
2. **Infinite Solutions**: Underdetermined system (m < n)
3. **No Solution**: Overdetermined system (m > n) with inconsistency

### Least Squares Solution
When no exact solution exists:
```
x = (AᵀA)⁻¹Aᵀb
Minimizes ||Ax - b||²
Used in linear regression!
```

---

## 5. Vector Spaces and Linear Independence

### Linear Independence
Vectors {v₁, v₂, ..., vₖ} are linearly independent if:
```
c₁v₁ + c₂v₂ + ... + cₖvₖ = 0 only when c₁ = c₂ = ... = cₖ = 0
```

### Rank of a Matrix
```
rank(A) = number of linearly independent rows or columns
```

**Properties**:
- rank(A) ≤ min(m, n)
- Full rank: rank(A) = min(m, n)
- rank(A) = rank(Aᵀ)

### Basis and Dimension
- **Basis**: Set of linearly independent vectors that span a space
- **Dimension**: Number of vectors in a basis

**Example**: 2D space has dimension 2, basis is {[1,0], [0,1]}

---

## 6. Eigenvalues and Eigenvectors

### Definition
For square matrix A, eigenvector v and eigenvalue λ satisfy:
```
Av = λv
```

**Geometric Interpretation**: 
- Matrix A stretches/rotates vector v
- Result is just v scaled by λ

### How to Find
Solve: det(A - λI) = 0 (characteristic equation)

### Why Important for ML
- **Principal Component Analysis (PCA)**: Uses eigenvectors of covariance matrix
- **Spectral methods**: Clustering using eigenvalues
- **Matrix approximation**: Low-rank approximations using largest eigenvalues
- **Google PageRank**: Finding eigenvector of link matrix

### Properties
- Symmetric matrices have real eigenvalues and orthogonal eigenvectors
- Sum of eigenvalues = trace(A)
- Product of eigenvalues = det(A)

---

## 7. Singular Value Decomposition (SVD)

### Definition
Any m×n matrix A can be decomposed as:
```
A = UΣVᵀ

Where:
- U: m×m orthogonal matrix (left singular vectors)
- Σ: m×n diagonal matrix (singular values, σ₁ ≥ σ₂ ≥ ... ≥ 0)
- V: n×n orthogonal matrix (right singular vectors)
```

### Relationship to Eigenvalues
```
σᵢ = √(eigenvalue of AᵀA or AAᵀ)
```

### Why Important for ML
- **Dimensionality Reduction**: Keep k largest singular values
- **Low-Rank Approximation**: Reconstruct using top k components
- **Image Compression**: Compress images efficiently
- **Noise Reduction**: Remove small singular values
- **Matrix Inversion**: Pseudoinverse: A⁺ = VΣ⁺Uᵀ

---

## 8. Applications in Machine Learning

### Linear Regression
```
Minimize: ||Ax - b||²
Solution: x = (AᵀA)⁻¹Aᵀb
```
- A: Design matrix (features)
- b: Target values
- x: Weights to learn

### Principal Component Analysis (PCA)
1. Compute covariance matrix: C = (1/n)XXᵀ
2. Find eigenvectors and eigenvalues of C
3. Project data onto top k eigenvectors
4. Reduces dimensionality while preserving variance

### Eigenfaces (Face Recognition)
- Use PCA on face images
- Project new face onto eigenface space
- Classify by nearest neighbor

### Latent Semantic Analysis (LSA)
- Apply SVD to term-document matrix
- Reduce to k-dimensional space
- Find semantic relationships between documents

### Image Compression
- Apply SVD to image matrix
- Keep only largest σᵢ values
- Reconstruct: A_approx = U₍ₖ₎Σ₍ₖ₎V₍ₖ₎ᵀ

### Graph Analysis
- Adjacency matrix eigenvalues reveal graph properties
- Spectral clustering uses eigenvectors
- PageRank uses eigenvector of normalized link matrix

---

## Code Examples

See `linear_algebra_ml.py` for comprehensive Python implementations with:
- Vector operations
- Matrix operations
- Eigenvalue/eigenvector computation
- SVD examples
- PCA implementation
- Real-world applications

---

## Key Takeaways

1. **Vectors** represent data points in high-dimensional spaces
2. **Matrices** represent transformations and relationships
3. **Dot products** measure similarity between vectors
4. **Eigenvalues** reveal important directions in data
5. **SVD** is a fundamental tool for dimensionality reduction and approximation
6. **Linear algebra** is the mathematical foundation of ML algorithms

---

## Resources

- **Book**: Linear Algebra and Its Applications by Gilbert Strang
- **Online**: 3Blue1Brown's "Essence of Linear Algebra" (YouTube)
- **Library**: NumPy (numerical operations), SciPy (advanced operations)

