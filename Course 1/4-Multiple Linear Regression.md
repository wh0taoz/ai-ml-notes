# Multiple Linear Regression

Previously, we had only **one feature**:

$f(x) = wx + b$

For example, if we only knew the **size of a house**, we could use its size to predict its price.

But in reality, we may have many features:

- $x_1$ = house size
- $x_2$ = number of bedrooms
- $x_3$ = number of floors
- $x_4$ = age of the house
- etc.

Each feature is essentially another **input variable**.

---

## Notation

- $n$ = number of features
- $x_j$ = the **j-th feature**
- $\mathbf{x}^{(i)}$ = vector containing all features of the **i-th training example**
- $x_j^{(i)}$ = value of feature $j$ in training example $i$

For example, if we have 4 features:

$$
\mathbf{x}^{(i)} = \begin{bmatrix} x_1^{(i)} \\ x_2^{(i)} \\ x_3^{(i)} \\ x_4^{(i)} \end{bmatrix}
$$

The superscript $(i)$ refers to the **training example**, not an exponent.

---

## Multiple Linear Regression Model

With multiple features, the model becomes:

$$
f_{\mathbf{w},b}(\mathbf{x}) = w_1x_1 + w_2x_2 + w_3x_3 + w_4x_4 + b
$$

For $n$ features:

$$
f_{\mathbf{w},b}(\mathbf{x}) = w_1x_1 + w_2x_2 + \dots + w_nx_n + b
$$

### Intuition

The **bias $b$** can represent a base value, such as a base price for a house.

Each feature then contributes to the prediction according to its corresponding weight.

For example:

- larger house → may increase predicted price
- more bedrooms → may increase predicted price
- older house → may decrease predicted price

The weights determine **how strongly each feature influences the prediction**.

---

## Vector Notation

Instead of writing every feature separately, we can represent the features and weights as vectors.

### Feature vector

$$
\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}
$$

### Parameter vector

$$
\mathbf{w} = \begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_n \end{bmatrix}
$$

where:

- $\mathbf{x}$ = vector of features
- $\mathbf{w}$ = vector of weights
- $b$ = scalar parameter

The model can then be written using a **dot product**:

$$
f_{\mathbf{w},b}(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b
$$

or equivalently:

$$
f_{\mathbf{w},b}(\mathbf{x}) = \mathbf{w}^T \mathbf{x} + b
$$

The dot product expands to:

$$
\mathbf{w} \cdot \mathbf{x} = w_1x_1 + w_2x_2 + \dots + w_nx_n
$$

This is called **Multiple Linear Regression**.

---

## Vectorization

**Vectorization** is the use of vector and matrix operations to perform calculations efficiently instead of explicitly writing loops.

It can make code **significantly faster**, especially when working with large datasets and models.

---

### Without Vectorization

Suppose we want to calculate:

$$
w_1x_1 + w_2x_2 + \dots + w_nx_n + b
$$

We could use a `for` loop:

```python
f = 0

for j in range(n):
    f += w[j] * x[j]

f += b
```

This calculates each multiplication one at a time.

For a small number of features, this difference may not be noticeable.

However, modern ML models can have thousands or even millions of parameters, so efficient computation becomes extremely important.

---

### With Vectorization

NumPy can calculate the dot product directly:

```python
f = np.dot(w, x) + b
```

This is:

- shorter
- cleaner
- significantly faster for large calculations

Behind the scenes, NumPy can take advantage of optimized low-level implementations and parallel hardware to perform many operations efficiently.

### Key idea

Instead of explicitly telling the computer:

> "Multiply this, then multiply that, then multiply the next one..."
> 

we tell it:

> "Compute the dot product of these vectors."
> 

The underlying implementation handles the efficient computation.

---

## Python Indexing vs Mathematical Notation

In mathematical notation, we usually start counting from **1**:

$$
x_1, x_2, \dots, x_n
$$

Python and NumPy use **zero-based indexing**:

```python
x[0], x[1], ..., x[n-1]
```

Therefore:

$$
x_1 \leftrightarrow x[0]
$$

$$
x_2 \leftrightarrow x[1]
$$

and so on.

The mathematical notation and Python indexing refer to the same features; they simply use different conventions.

---

## Why Vectorization Matters

Suppose we have **16 features**.

During Gradient Descent, we need to calculate an update for each of the 16 weights:

$$
w_1, w_2, \dots, w_{16}
$$

A traditional implementation could use a loop that processes each weight individually.

Vectorized operations allow the computer to perform these calculations using optimized numerical operations.

The difference may not be noticeable for 4 or 16 features, but it becomes extremely important when working with:

- thousands of features
- large datasets
- neural networks
- millions of parameters

**Vectorization allows ML algorithms to scale efficiently.**

---

## Gradient Descent for Multiple Linear Regression

For multiple linear regression, the parameters are:

$$
\mathbf{w} = \begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_n \end{bmatrix}
\quad \text{and} \quad b
$$

The model is:

$$
f_{\mathbf{w},b}(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b
$$

The cost function becomes:

$$
J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right)^2
$$

The goal remains exactly the same:

$$
\text{Minimize } J(\mathbf{w}, b)
$$

The only difference is that we now have **n weights instead of one**.

---

## Gradient Descent Without Vector Notation

For each weight $w_j$:

$$
w_j := w_j - \alpha \frac{\partial J(w_1, w_2, \dots, w_n, b)}{\partial w_j}, \quad j = 1, \dots, n
$$

The update for $b$ is:

$$
b := b - \alpha \frac{\partial J(w_1, w_2, \dots, w_n, b)}{\partial b}
$$

The updates are performed **simultaneously**.

---

## Partial Derivatives for Multiple Linear Regression

For each weight $w_j$:

$$
\frac{\partial J(\mathbf{w}, b)}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}
$$

For the bias:

$$
\frac{\partial J(\mathbf{w}, b)}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right)
$$

Therefore, the Gradient Descent updates are:

$$
w_j := w_j - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}, \quad j = 1, \dots, n
$$

and:

$$
b := b - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right)
$$

---

## Vectorized Gradient Descent

Instead of calculating each derivative separately, we can represent all of the weight derivatives as a vector.

The gradient with respect to $\mathbf{w}$ is:

$$
\nabla_{\mathbf{w}} J(\mathbf{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right) \mathbf{x}^{(i)}
$$

The update becomes:

$$
\mathbf{w} := \mathbf{w} - \alpha \nabla_{\mathbf{w}} J(\mathbf{w}, b)
$$

and the bias is updated with:

$$
b := b - \alpha \frac{\partial J(\mathbf{w}, b)}{\partial b}
$$

The important idea is that **the entire vector of weights can be updated using vectorized operations** instead of explicitly looping through every feature.

---

## Alternative to Gradient Descent: Normal Equation

For Linear Regression, there is another way to find the optimal parameters: the **Normal Equation**.

Unlike Gradient Descent, it can solve directly for the optimal parameters without iteratively updating them.

### Advantages

- No learning rate to choose
- No iterations required
- Can directly calculate the optimal solution

### Disadvantages

- Only applies to certain models, such as Linear Regression
- Becomes computationally expensive when the number of features is very large
- Does not generalize to other Machine Learning algorithms

When there are a very large number of features (e.g. >10,000), solving the Normal Equation can become slow.

For most practical Machine Learning problems, **Gradient Descent is preferred**, especially when dealing with large-scale models.

---

## Key Takeaways

- **Multiple Linear Regression** uses multiple features to make a prediction.
- Each feature $x_j$ has a corresponding weight $w_j$.
- $\mathbf{w}$ and $\mathbf{x}$ can be represented as vectors.
- The model can be written compactly as:

$$
f_{\mathbf{w},b}(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b
$$

- **Vectorization** allows calculations to be performed efficiently using vector/matrix operations.
- NumPy's `np.dot()` is an example of vectorized computation.
- With multiple features, Gradient Descent updates **every weight $w_j$** as well as **b**.
- The updates are performed **simultaneously**.
- The **Normal Equation** provides an alternative to Gradient Descent for Linear Regression, but becomes impractical with very large numbers of features.