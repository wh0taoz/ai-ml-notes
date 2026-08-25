# ML Fundimentals

# Machine Learning

## What is Machine Learning?

**Machine Learning (ML)** is a field of Artificial Intelligence that enables computers to learn patterns from data and make predictions or decisions **without being explicitly programmed** for every task.

### Main Types of Machine Learning

1. **Supervised Learning**
2. **Unsupervised Learning**
3. **Recommender Systems**
4. **Reinforcement Learning**

---

# Supervised Learning

Supervised learning learns a mapping from **inputs** to **outputs** (**x → y**).

The model is trained using examples where the correct answer (**label/target**) is already known. By learning from these examples, it can make predictions on new, unseen data.

### Applications

- Spam filtering
- Speech recognition
- Machine translation
- Online advertising
- Self-driving cars
- Visual inspection

## Main Learning Tasks

### Regression

Regression predicts **continuous numerical values**.

Examples:

- House price prediction
- Temperature prediction
- Salary prediction

Regression has infinitely many possible outputs.

---

### Classification

Classification predicts **discrete categories (classes)**.

Examples:

- Spam / Not Spam
- Benign / Malignant
- Cat / Dog

Unlike regression, classification predicts one of a limited number of classes.

The model learns a **decision boundary** that separates different classes based on the training data.

---

# Unsupervised Learning

In unsupervised learning, the training data **does not contain labels (y)**.

The algorithm only receives the input data (**x**) and must discover hidden patterns or structures by itself.

## Main Tasks

### Clustering

Groups similar data points together.

Applications:

- Google News (grouping similar articles)
- Customer segmentation
- DNA microarray analysis

---

### Anomaly Detection

Finds unusual or abnormal data points.

Applications:

- Fraud detection
- Network intrusion detection
- Manufacturing defect detection

---

### Dimensionality Reduction

Compresses data into fewer features while preserving as much important information as possible.

Applications:

- Data visualization
- Noise reduction
- Faster model training