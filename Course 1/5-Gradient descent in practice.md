# Gradient descent in practice

# Feature Scaling

**Feature scaling** transforms the features so that they have **similar ranges of values**.

It is especially important for Gradient Descent because features with very different scales can make optimization much slower.

---

## Why Do We Need Feature Scaling?

Suppose we want to predict the price of a house using:

- ($x_1$) = size of the house
- ($x_2$) = number of bedrooms

The ranges might look like:

$x_1: 300-3000\text{ m}^2$

$x_2: 1-5\text{ bedrooms}$

The features have very different scales.

Because the model needs to account for these differences, the learned weights may also have very different magnitudes.

For example:

$w_1 \text{ may be small}$

while

$w_2 \text{ may be much larger}$

This is not inherently a problem for the model itself, but it can create a problem for **Gradient Descent**.

---

# Feature Scaling and Gradient Descent

When features have very different ranges, the contour plot of the cost function can become very elongated, producing narrow **elliptical contours**.

Instead of moving smoothly toward the minimum, Gradient Descent may:

- bounce back and forth across the narrow valley,
- require many more iterations,
- take much longer to converge.

### Without feature scaling

Features have very different ranges:

$x_1 \gg x_2$

The contours may look like elongated ellipses.

### With feature scaling

The features have more comparable ranges.

The contours become more circular, allowing Gradient Descent to move more directly toward the minimum.

**Therefore, feature scaling can make Gradient Descent converge much faster.**

---

# How to Perform Feature Scaling

There are several common approaches.

## 1. Dividing by the Maximum

A simple approach is:

$x_j = \frac{x_j}{\max(x_j)}$

This scales the feature so that its maximum value becomes approximately 1.

For example, if house sizes range from 0 to 3000:

$x_1'=\frac{x_1}{3000}$

Now the values are approximately between 0 and 1.

---

# 2. Mean Normalization

Mean normalization centers the feature around zero.

The formula is:

$x_j'=\frac{x_j-\mu_j}{x_{\max}-x_{\min}}$

where:

- ($\mu_j$) = mean of feature (j)
- ($x_{\max}$) = maximum value
- ($x_{\min}$) = minimum value

Subtracting the mean shifts the values so that they are centered around approximately zero.

The resulting values are generally both positive and negative.

---

# 3. Z-Score Normalization

Another common approach is **Z-score normalization**, also called **standardization**.

The formula is:

$x_j'=\frac{x_j-\mu_j}{\sigma_j}$

where:

- ($\mu_j$) = mean of feature (j)
- ($\sigma_j)$ = standard deviation of feature (j)

This transforms the feature so that it has:

- mean approximately 0
- standard deviation approximately 1

---

# What Range Should We Aim For?

When performing feature scaling, we generally want the features to have **comparable ranges**.

A rough guideline is:

- $1 \leq x_j \leq 1$

However, this is **not a strict requirement**.

Values outside this range can still be perfectly acceptable. The important thing is that the features are not extremely different in scale.

---

# Checking Gradient Descent for Convergence

The objective of Gradient Descent is:

$\min_{\mathbf{w},b}J(\mathbf{w},b)$

We can monitor the value of the cost function (J) during training.

## Learning Curve

Plot:

- **x-axis** → number of iterations
- **y-axis** → cost (J)

This is called a **learning curve**.

If Gradient Descent is working correctly, the cost should generally **decrease with each iteration**.

Eventually, the curve should level off as the algorithm approaches a minimum.

---

## What if the Cost Increases?

If the cost consistently increases, possible causes include:

- learning rate ($\alpha$) is too large
- there is a bug in the implementation
- the features have not been scaled appropriately

With a correctly implemented algorithm and an appropriately small learning rate, the cost should decrease.

---

# Automatic Convergence Test

Instead of deciding in advance how many iterations to run, we can use an **automatic convergence test**.

If the decrease in cost between iterations becomes smaller than some very small value ($\epsilon$):

$J_{\text{previous}}-J_{\text{current}} < \epsilon$

we can consider Gradient Descent to have **converged**.

This means that additional iterations are no longer producing a meaningful improvement.

---

# Choosing the Learning Rate

The learning rate ($\alpha$) controls the size of each Gradient Descent step.

### If α is too small

- steps are extremely small
- convergence is very slow
- many iterations are required

### If α is too large

- the algorithm may overshoot the minimum
- the cost may increase
- the algorithm may oscillate
- it may fail to converge

### Finding a good learning rate

One approach is to try several values of ($\alpha$) and compare their learning curves.

We want a learning rate that:

- decreases the cost consistently
- converges reasonably quickly
- does not overshoot or diverge

---

# Feature Engineering

**Feature engineering** is the process of using our knowledge of the problem to **create new features by transforming or combining existing features**.

The choice of features can have a significant effect on how well a learning algorithm performs.

### Example: House Price Prediction

Suppose we have:

- ($x_1$) = frontage
- ($x_2$) = depth

We could use these as two separate features.

However, we could create a new feature:

$x_3=x_1x_2$

where (x_3) represents the **area**.

We can then use:

$x_1,x_2,x_3$

as features in our model.

The new feature may make it easier for the learning algorithm to make accurate predictions.

### Key idea

> **Feature engineering = using intuition about the problem to design useful features.**
> 

---

# Polynomial Regression

Linear Regression does not necessarily have to produce a straight line with respect to the original feature.

By creating new features such as:

$x^2,\quad x^3,\quad \sqrt{x}$

we can fit **curved relationships** to the data.

For example:

$f(x)=w_1x+w_2x^2+b$

or:

$f(x)=w_1x+w_2x^2+w_3x^3+b$

This is called **Polynomial Regression**.

It allows Linear Regression to model nonlinear relationships between the input and output.

---

## Example

Instead of using only:

$x=\text{house size}$

we could create:

$x_1=\text{house size}$

$x_2=(\text{house size})^2$

$x_3=(\text{house size})^3$

and use them together in the model.

---

# Feature Scaling with Polynomial Regression

Feature scaling becomes particularly important when creating polynomial features.

For example, if:

$x=100$

then:

$x^2=10,000$

and:

$x^3=1,000,000$

The resulting features can have dramatically different scales.

Scaling them helps Gradient Descent optimize the model more efficiently.

---

# Key Takeaways

- **Feature scaling** makes features have more comparable ranges.
- It can make Gradient Descent **much faster**.
- Large differences in feature scales can produce elongated contours in the cost function.
- Common scaling methods include:
    - dividing by the maximum
    - mean normalization
    - Z-score normalization
- We monitor the **learning curve** to check whether Gradient Descent is converging.
- A learning rate that is too small makes training slow.
- A learning rate that is too large can cause overshooting or divergence.
- **Feature engineering** creates useful new features from existing ones.
- **Polynomial Regression** uses transformed features such as (x^2) and (x^3) to model curved relationships.
- Polynomial features can make feature scaling even more important.