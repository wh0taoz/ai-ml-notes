# Cost function and gradient descent for logistic regression

## Training Set for Classification

The training set might look like this: tumor size, patient's age, malignant (yes/no), etc.

- $m$ = number of training examples
- $n$ = number of features
- Target $y$ is 0 or 1
- $f(x) = \dfrac{1}{1 + e^{-(wx+b)}}$

The question we want to answer: **how do we choose parameters $w$ and $b$?**

---

## Why We Need a New Cost Function

For **linear regression**, the squared error cost function is **convex**, so gradient descent easily finds the global minimum.

For **logistic regression**, using that same squared error cost function with the sigmoid $f(x)$ produces a **non-convex** function — gradient descent could get stuck in local minima instead of finding the global minimum.

So we use a **different cost function** to make the optimization landscape convex again.

---

## Loss Function

The definition needs to change a bit. We define a **loss function** for a single example:

$$
L\big(f(x^{(i)}), y^{(i)}\big)
$$

The loss function takes in the prediction $f(x^{(i)})$ and the true label $y^{(i)}$:

$$
L\big(f(x^{(i)}), y^{(i)}\big) =
\begin{cases}
-\log\big(f(x^{(i)})\big) & \text{if } y^{(i)} = 1 \\
-\log\big(1-f(x^{(i)})\big) & \text{if } y^{(i)} = 0
\end{cases}
$$

### Intuition

Plotting $-\log(f(x))$ and $-\log(1-f(x))$ gives two curves that are mirror images of each other, both intersecting the x-axis at 1. Since logistic regression outputs are restricted between 0 and 1, we only look at the part of each graph between 0 and 1.

**If $y = 1$:** as $f(x^{(i)}) \to 1$, the loss $\to 0$ (very close to the right answer). If the model predicts 0.5, the loss is noticeably higher. The loss function pushes the model toward more accurate predictions.

**If $y = 0$:** the curve is inverted, but the same logic applies — loss approaches 0 for correct (near-0) predictions and approaches infinity for very wrong (near-1) predictions.

**In general:** the further the prediction $f(x^{(i)})$ is from the target $y^{(i)}$, the higher the loss.

---

## Simplified Loss Function

$$
L\big(f(x^{(i)}), y^{(i)}\big) = -y^{(i)}\log\big(f(x^{(i)})\big) - (1-y^{(i)})\log\big(1-f(x^{(i)})\big)
$$

This single equation is equivalent to the two-case definition above:

- If $y = 1$: the term $(1-y)$ becomes 0, which zeroes out (negates) the second part, leaving only $-\log(f(x))$.
- If $y = 0$: the term $y$ becomes 0, which zeroes out (negates) the first part, leaving only $-\log(1-f(x))$.

This lets us write the loss as **one equation** instead of two separate cases.

---

## Cost Function

$$
J(w, b) = \frac{1}{m} \sum_{i=1}^{m} L\big(f(x^{(i)}), y^{(i)}\big)
$$

$$
J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\big(f(x^{(i)})\big) + (1-y^{(i)}) \log\big(1-f(x^{(i)})\big) \right]
$$

**Loss** applies to a single training example; **cost** is the average loss across all training examples.

---

## Gradient Descent Implementation

**Goal:** find $w$ and $b$ such that, given a new $x$, the model outputs an accurate $f(x)$.

### Gradient Descent

Minimize $J(w, b)$ by repeating until convergence:

$$
w_j := w_j - \alpha \frac{\partial J(w,b)}{\partial w_j}
$$

$$
b := b - \alpha \frac{\partial J(w,b)}{\partial b}
$$

Where the derivatives work out to:

$$
\frac{\partial J(w,b)}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right) x_j^{(i)}
$$

$$
\frac{\partial J(w,b)}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)
$$

So the full updates are:

$$
w_j := w_j - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right) x_j^{(i)}
$$

$$
b := b - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f(x^{(i)}) - y^{(i)} \right)
$$

**Simultaneous updates** are still very important — update $w_1, ..., w_n$ and $b$ using their old values, not values already updated in the same step.

These equations *look* identical to linear regression's gradient descent — but the definition of $f(x)$ is different (sigmoid vs. straight line), which is what actually makes this logistic regression.

### Same Concepts as Linear Regression

- Monitoring gradient descent (e.g. plotting $J(w,b)$ vs. iterations to check convergence)
- Vectorized implementation
- Feature scaling

---

## Key Takeaways

- Using the squared error cost function with a sigmoid $f(x)$ makes $J(w,b)$ **non-convex**, so a new cost function is needed.
- The **loss function** for logistic regression is $-\log(f(x))$ when $y=1$, and $-\log(1-f(x))$ when $y=0$.
- These two cases combine into a single **simplified loss function**: $-y\log(f(x)) - (1-y)\log(1-f(x))$.
- The **cost function** $J(w,b)$ is the average loss across all $m$ training examples, and this version *is* convex.
- **Gradient descent** for logistic regression has the same update rule form as linear regression — only $f(x)$ (now the sigmoid) is different.
- Simultaneous updates, vectorization, and feature scaling all still apply, just as in linear regression.