# Linear Regression

# Linear Regression

Linear Regression is a **supervised learning algorithm** used for **regression problems**.

It models the relationship between an input feature and an output using a straight line.

## Model

$\hat{y}=f_{w,b}(x)=wx+b$

where:

- **x** = input feature
- **ŷ** = predicted output
- **w** = weight (slope)
- **b** = bias (intercept)

---

## Terminology

- **Training set** – the data used to train the model.
- **Feature (x)** – the input variable.
- **Target (y)** – the correct output.
- **m** – number of training examples.
- **(x, y)** – one training example.
- **(x⁽ⁱ⁾, y⁽ⁱ⁾)** – the *i*th training example (**not an exponent**).

The learning algorithm uses the training set to learn a function **f(x)** that predicts the target.

---

## Understanding the Parameters

### Weight (w)

Controls the slope of the line.

- Positive **w** → increasing line
- Negative **w** → decreasing line
- Larger |w| → steeper slope

### Bias (b)

Moves the line up or down.

If:

- **w = 0**
- **b = 5**

then

$\hat y = 5$

The prediction is always 5, regardless of the input.

---

# Cost Function

The **cost function** measures **how well the model fits the training data**.

It calculates the average prediction error over the entire training set.

## Squared Error Cost Function

$J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}(\hat y^{(i)}-y^{(i)})^2$

where:

- **ŷ⁽ⁱ⁾** = predicted value
- **y⁽ⁱ⁾** = actual target
- **m** = number of training examples

### Why divide by *m*?

To compute the **average squared error**, making the cost independent of dataset size.

### Why divide by 2?

Purely for mathematical convenience. During differentiation, the 2 from the square cancels with the denominator.

---

## Intuition

Model:

$\hat y = wx+b$

Parameters:

- **w**
- **b**

Cost function:

$J(w,b)$ measures **how good our choice of w and b is**.

A **smaller cost** means the model's predictions are closer to the actual values.

### Goal of Linear Regression

Find the values of **w** and **b** that minimize $J(w,b)$

---

## Visualizing the Cost Function

### Simplified Case (b = 0)

Model:

$\hat y = wx$

Now the cost depends only on **w**.

We can draw a 2D graph of:

- x-axis → **w**
- y-axis → **J(w)**

The minimum point represents the optimal value of **w**.

---

### General Case (w and b)

Now the cost depends on two parameters.

The graph becomes a **3D surface**, where:

- x-axis → **w**
- y-axis → **b**
- z-axis → **J(w,b)**

This surface often looks like a bowl.

---

### Contour Plot

A contour plot is a **2D representation of the 3D cost surface**.

Each contour line represents points with the **same cost value**.

The center of the concentric contours corresponds to the minimum cost.