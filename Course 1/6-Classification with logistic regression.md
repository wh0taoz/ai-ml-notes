# Classification with logistic regression

Classification problems have only a small number of possible outcomes (predetermined outcomes).

### Examples

- Spam emails (yes/no)
- Fraudulent transactions (yes/no)
- Malignant tumor (yes/no)

These are examples of **binary classification**: $y$ can only take one of two values (false/true, 0/1, no/yes).

- **Class** = category
- **Negative class** → $y = 0$ (often represents the absence of something)
- **Positive class** → $y = 1$ (often represents the presence of something)

### Intuition

When plotting, we plot the classes on the vertical axis. For linear regression, we would pick a threshold between the classes to predict $y$.

However, this does not work well for classification, because adding new data points (e.g. outliers) can shift the best-fit line, which in turn shifts the decision boundary and can lead to wrong classifications.

---

## Logistic Regression

Using the malignant tumor (yes/no) example: the $y$-axis shows "yes" or "no," and the $x$-axis shows tumor size. The threshold is where our tumor size, once marked on the $x$-axis, maps onto the $y$-axis.

However, we want outputs restricted between 0 and 1. The **sigmoid function** (also called the **logistic function**) is useful here, since it outputs values between 0 and 1:

$$
g(z) = \frac{1}{1 + e^{-z}}, \qquad 0 < g(z) < 1
$$

When $z$ is a large positive number, $g(z) \to 1$. When $z$ is a large negative number, $g(z) \to 0$. When $z = 0$, $g(z) = 0.5$.

We start with the familiar linear regression function:

$$
f(x) = wx + b \quad \rightarrow \quad z
$$

We then pass $z$ into the sigmoid function:

$$
g(z) = \frac{1}{1 + e^{-z}}
$$

Putting these together gives logistic regression:

$$
f(x) = g(wx + b) = \frac{1}{1 + e^{-(wx + b)}}
$$

where $w$ and $x$ are vectors.

---

## Interpretation of Logistic Regression Output

$$
f(x) = \frac{1}{1 + e^{-(w \cdot x + b)}}
$$

This is the "probability" that the class is 1. For example, if $x$ is tumor size and $y$ is 0 or 1:

If $f(x) = 0.7$, the model predicts a 70% chance that $y = 1$.

$$
P(y = 0) + P(y = 1) = 1
$$

$$
f(x) = P(y = 1 \mid x; w, b)
$$

This reads: "the probability that $y = 1$, given input $x$ and parameters $w, b$."

---

## Decision Boundary

$$
z = wx + b, \qquad g(wx + b)
$$

The prediction needs a threshold in order to decide whether $y$ should be 0 or 1.

When is $f(x) \geq 0.5$? This happens exactly when $z \geq 0$, i.e. whenever $wx + b \geq 0$.

$$
f(x) = g(z) = g(w_1 x_1 + w_2 x_2 + b)
$$

For example, let $w_1 = 1$, $w_2 = 1$, $b = -3$.

The decision boundary occurs where $wx + b$ is exactly 0 (this is the "neutral" point):

$$
z = x_1 + x_2 - 3 = 0 \quad \Rightarrow \quad x_1 + x_2 = 3
$$

---

## Non-Linear Decision Boundaries

$$
z = w_1 x_1^2 + w_2 x_2^2 + b
$$

Using polynomial terms like this, we can get non-linear decision boundaries — for example, a circle, where the inside of the circle is classified as 1 and the outside as 0. To get even more complex decision boundaries, we can add higher-order (greater exponent) terms.

---

## Key Takeaways

- **Classification** predicts one of a small, fixed set of outcomes (often binary: 0 or 1).
- Linear regression is not well suited to classification, since its decision boundary can shift with new/outlier data.
- The **sigmoid function** $g(z) = \dfrac{1}{1+e^{-z}}$ squashes any real number into the range $(0, 1)$.
- **Logistic regression** combines a linear function with the sigmoid: $f(x) = g(wx+b)$.
- The output $f(x)$ is interpreted as $P(y=1 \mid x; w, b)$ — the probability that $y=1$.
- The **decision boundary** is where $wx + b = 0$; it separates the region predicted as class 1 from class 0.
- Adding polynomial terms (e.g. $x_1^2$, $x_2^2$) allows the decision boundary to become **non-linear**.