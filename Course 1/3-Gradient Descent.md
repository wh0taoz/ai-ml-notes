# Gradient Descent

# Gradient Descent

Gradient Descent is an **optimization algorithm** used to find the values of **w** and **b** that minimize the cost function.

It is one of the most important algorithms in Machine Learning and is also used extensively in Deep Learning.

---

# Idea

1. Start with an initial guess for **w** and **b** (often both are initialized to 0).
2. Compute the gradient (partial derivatives) of the cost function.
3. Update the parameters in the direction that reduces the cost.
4. Repeat until the algorithm converges (the parameters change very little between iterations).

---

# Intuition

Imagine standing on top of a mountain in heavy fog.

You cannot see the bottom, so you repeatedly take small steps in the direction of the **steepest downhill slope**.

Eventually, you reach a minimum.

For general optimization problems, different starting points may lead to different **local minima**.

**However, for Linear Regression with the squared error cost function, the cost function is convex, meaning there is only one global minimum.**

---

# Update Rule

For **w**:

$w := w-\alpha\frac{\partial J(w,b)}{\partial w}$

For **b**:

$b := b-\alpha\frac{\partial J(w,b)}{\partial b}$

where:

- **α (alpha)** = learning rate (controls the step size)
- **∂J/∂w**, **∂J/∂b** = partial derivatives of the cost function

The gradient tells us **which direction increases the cost the fastest**.

By subtracting the gradient, we move in the direction that **decreases the cost the fastest**.

---

# Understanding the Derivative

To build intuition, consider the simplified cost function **J(w)** (where **b = 0**).

The derivative represents the **slope of the tangent line** at the current value of **w**.

### Positive derivative

If the derivative is positive:

$\frac{dJ(w)}{dw}>0$

the cost function is increasing.

The update becomes:

$w=w-\alpha(\text{positive number})$

Since we subtract a positive value, **w decreases**, moving us toward the minimum.

---

### Negative derivative

If the derivative is negative:

$\frac{dJ(w)}{dw}<0$

the cost function is decreasing.

The update becomes:

$w=w-\alpha(\text{negative number})$

Subtracting a negative number is equivalent to adding a positive number, so **w increases**, again moving toward the minimum.

---

### At the minimum

At the minimum,

$\frac{dJ(w)}{dw}=0$

The update becomes

$w=w-\alpha\cdot0=w$

so the parameter no longer changes.

This explains why Gradient Descent can stop at the minimum even with a constant learning rate.

---

### Near the minimum

As we approach the minimum, the slope becomes smaller.

Therefore:

- the derivative becomes smaller,
- the parameter updates become smaller,
- Gradient Descent naturally slows down as it converges.

---

# Learning Rate (α)

The learning rate controls **how large each update step is**.

### Small learning rate

If α is too small:

- very small update steps
- slow convergence
- many iterations required

---

### Large learning rate

If α is too large:

- may overshoot the minimum
- the cost may increase instead of decrease
- the algorithm may oscillate or even diverge

Choosing an appropriate learning rate is one of the most important aspects of training a model.

---

# Simultaneous Update

Both parameters **must be updated simultaneously**.

### Incorrect approach

Update **w**, then immediately use the new value of **w** to compute **b**.

This changes the optimization step.

---

### Correct approach

```python
tmp_w = w - alpha * dJ_dw
tmp_b = b - alpha * dJ_db

w = tmp_w
b = tmp_b
```

Using temporary variables ensures both updates are computed using the **same previous values** of **w** and **b**.

---

# Gradient Descent for Linear Regression

For Linear Regression using the squared error cost function

$J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}\left(f_{w,b}(x^{(i)})-y^{(i)}\right)^2$

where

$f_{w,b}(x)=wx+b$

the partial derivatives are

### Derivative with respect to **w**

$[\frac{\partial J(w,b)}{\partial w}\frac{1}{m}\sum_{i=1}^{m}\left(f_{w,b}(x^{(i)})-y^{(i)}\right)x^{(i)}]$

### Derivative with respect to **b**

$[\frac{\partial J(w,b)}{\partial b}\frac{1}{m}\sum_{i=1}^{m}\left(f_{w,b}(x^{(i)})-y^{(i)}\right)]$

These derivatives measure how changing **w** or **b** affects the cost function.

Gradient Descent repeatedly computes these derivatives and updates **w** and **b** until convergence.

---

# Batch Gradient Descent

**Batch Gradient Descent** computes the gradient using **every training example** before updating the parameters.

At each iteration:

1. Calculate predictions for the entire training set.
2. Compute the cost.
3. Compute the gradients.
4. Update **w** and **b** once.

Because every update uses the complete dataset, Batch Gradient Descent follows a smooth path toward the minimum, but it can become slow on very large datasets.

---

# Key Takeaways

- Gradient Descent minimizes the cost function by repeatedly updating the parameters.
- The gradient points in the direction of the greatest increase in cost.
- Subtracting the gradient moves toward lower cost.
- The learning rate determines the size of each update.
- Parameters must be updated **simultaneously**.
- For Linear Regression with the squared error cost function, the optimization problem is **convex**, so Gradient Descent converges toward the unique global minimum (assuming an appropriate learning rate).