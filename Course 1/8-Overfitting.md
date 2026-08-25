# Overfitting

Overfitting causes an algorithm to perform poorly on new data. The opposite problem is **underfitting**.

### Underfitting (High Bias)

Using the housing linear regression example: the model is underfitting if the algorithm has **high bias** → it does not fit the training set well. The algorithm has underfit the data — it fails to capture the underlying pattern. For example, using a straight line where a quadratic function would fit the training set much better.

### Generalization

**Generalization** means we want the algorithm to make good predictions even on new, unseen data — not just the training set.

### Overfitting (High Variance)

If we fit a 4th-degree polynomial, it may fit the training data perfectly — the cost function could be exactly zero. However, the resulting curve is wiggly and erratic. This model is **not** good at predicting housing prices for new data; it will produce estimates that are far too low or too high. This is called **overfitting** — the model does not generalize well, and it has **high variance**.

- **Underfitting → high bias**
- **Overfitting → high variance**

The goal is to find a model that is neither underfitting nor overfitting.

Overfitting and underfitting apply to classification problems as well as regression.

---

## Addressing Overfitting

If a model has high variance, there are a few ways to address it:

1. **Collect more training examples** — this is the number one tool, though sometimes more data isn't available.
2. **Use fewer features** — e.g. avoid using too many polynomial features. Lots of features combined with insufficient data will lead to overfitting, so we can use **feature selection**. The disadvantage is that some of the discarded features may actually have been useful, and that information is now lost.
3. **Regularization** — the parameters (the $w_j$ values) are often relatively large in an overfit model. Setting a parameter to exactly 0 would eliminate a feature entirely. Regularization instead encourages smaller values of $w_j$ without completely eliminating any feature — so you keep all your features, but they have a smaller impact on the prediction. Typically only $w_1$ through $w_n$ are regularized, **not** $b$.

---

## Cost Function with Regularization

### Intuition

Suppose we have a model with a quadratic term and want to shrink the influence of $w_3$ and $w_4$. We could add a penalty like $1000w_3^2 + 1000w_4^2$ to the cost function — this way, the cost function is penalized heavily whenever $w_3$ and $w_4$ are large, pushing them close to zero (tiny contributions).

In practice, we don't know in advance which parameters are important and which aren't, so we penalize **all** of the parameters.

$$
J(\mathbf{w}, b) = \frac{1}{2m}\sum_{i=1}^{m}\left(f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)}\right)^2 + \frac{\lambda}{2m}\sum_{j=1}^{n} w_j^2
$$

Here, $\lambda$ is the **regularization parameter**, and $\lambda \geq 0$. Both terms are scaled the same way (by $\frac{1}{2m}$). We typically don't penalize $b$, though some implementations do.

The new cost function consists of two parts:

- The **mean squared error** term, which encourages the algorithm to fit the data well.
- The **regularization** term, which keeps $w_j$ small.

$\lambda$ balances both goals:

- If $\lambda = 0$, the regularization term is multiplied by 0, so nothing changes — the model can overfit.
- If $\lambda$ is very large, we place very heavy weight on the regularization term, forcing all $w_j \approx 0$. In that case, $f(x)$ is basically equal to $b$ — a constant — and the model will **underfit**.

---

## Regularized Linear Regression

$$
J(\mathbf{w}, b) = \frac{1}{2m}\sum_{i=1}^{m}\left(f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)}\right)^2 + \frac{\lambda}{2m}\sum_{j=1}^{n} w_j^2
$$

Previously, we simultaneously updated $w_j$ and $b$. The derivative expression for $w_j$ now changes to include an extra $\frac{\lambda}{m}w_j$ term:

$$
w_j := w_j - \alpha\left[\frac{1}{m}\sum_{i=1}^{m}\left(f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)}\right)x_j^{(i)} + \frac{\lambda}{m}w_j\right]
$$

$$
b := b - \alpha \cdot \frac{1}{m}\sum_{i=1}^{m}\left(f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)}\right)
$$

The formula for $b$ does not change, since we don't regularize $b$.

Rearranging the $w_j$ update shows what regularization actually does on each iteration:

$$
w_j := w_j\left(1 - \alpha\frac{\lambda}{m}\right) - \alpha\cdot\frac{1}{m}\sum_{i=1}^{m}\left(f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)}\right)x_j^{(i)}
$$

Since $\left(1 - \alpha\frac{\lambda}{m}\right)$ is a number **slightly less than 1** (not less than 0), this means on every iteration, $w_j$ gets multiplied by a number slightly smaller than 1 before the usual gradient descent step is applied — this is what keeps shrinking $w_j$ a little on every update.

---

## Regularized Logistic Regression

The regularized cost function adds the same penalty term to the logistic regression cost function:

$$
J(\mathbf{w}, b) = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log\left(f_{\mathbf{w},b}(\mathbf{x}^{(i)})\right) + (1-y^{(i)})\log\left(1-f_{\mathbf{w},b}(\mathbf{x}^{(i)})\right)\right] + \frac{\lambda}{2m}\sum_{j=1}^{n} w_j^2
$$

High-order polynomial terms get passed into the sigmoid function to compute $f$. Without regularization, the decision boundary can become overly complex, risking overfitting. Adding the $\frac{\lambda}{2m}\sum w_j^2$ term produces a more reasonable, smoother boundary.

The gradient descent update is similar to regularized linear regression — the $w_j$ term again gets the extra $+\frac{\lambda}{m}w_j$ term:

$$
w_j := w_j - \alpha\left[\frac{1}{m}\sum_{i=1}^{m}\left(f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)}\right)x_j^{(i)} + \frac{\lambda}{m}w_j\right]
$$

$$
b := b - \alpha \cdot \frac{1}{m}\sum_{i=1}^{m}\left(f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)}\right)
$$

This looks the same as the linear regression update — the only difference is that $f_{\mathbf{w},b}(\mathbf{x}^{(i)})$ is now the sigmoid-based prediction rather than the linear one. As before, $b$ is not regularized, so its update is unchanged.

---

## Key Takeaways

- **Underfitting** = high bias, model doesn't fit the training data well.
- **Overfitting** = high variance, model fits training data very well (even perfectly) but fails to generalize to new data.
- Ways to address overfitting: **collect more data**, **reduce the number of features**, or **regularization**.
- **Regularization** shrinks the parameters $w_j$ toward (but not to) zero, keeping all features while limiting their impact. $b$ is typically not regularized.
- The regularization parameter $\lambda$ controls the tradeoff: $\lambda = 0$ → no regularization (risk of overfitting); very large $\lambda$ → all $w_j \approx 0$, model reduces to $f(x) \approx b$ (risk of underfitting).
- The regularized gradient descent update for $w_j$ adds a $\frac{\lambda}{m}w_j$ term to the usual gradient; this is equivalent to multiplying $w_j$ by a factor slightly **less than 1** on every iteration, in addition to the normal update.
- The same regularization approach applies to both **linear regression** and **logistic regression** — only the form of $f_{\mathbf{w},b}(\mathbf{x})$ changes (linear vs. sigmoid).