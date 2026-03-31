# Intelligent Medical Risk Assessment & Triage System (IMRATS)

**Author:** Jyotirmay Mahendra Adwant (25BAI11619)

## 👁️ Project Vision
IMRATS is a self-contained, interactive Python application that simulates an AI-powered hospital intelligence platform. The primary vision of this project is to bridge the gap between abstract computer science theory and practical application. 

Instead of relying on black-box external APIs or heavy, pre-packaged frameworks (like TensorFlow or scikit-learn), **every core algorithm is implemented entirely from scratch** using only fundamental mathematical libraries (`numpy`). This repository serves as a comprehensive educational sandbox, demonstrating how a single domain—medical triage—can successfully encapsulate the entire spectrum of foundational AI and Machine Learning curricula.

---

## 🧠 Comprehensive Topic Mapping
This project is engineered to explicitly demonstrate the following theoretical concepts in a practical, unified environment:

### 1. Problem Solving & Search Strategies
* **Uninformed Search (BFS, DFS, UCS):** Used to model optimal, shortest-path routing for a patient navigating the hospital graph (e.g., Reception → Pharmacy → Discharge).
* **Informed Search (Greedy Best-First, A* Search):** Utilizes straight-line heuristic estimates to dynamically and optimally route patients based on expected navigational costs.

### 2. Adversarial Search
* **Minimax with Alpha-Beta Pruning:** Models a resource allocation game between the Hospital (maximizing patient coverage) and a Budget Committee (minimizing expenditure) to optimally distribute beds and medical equipment.

### 3. Local Search Algorithms
* **Hill Climbing, Simulated Annealing, & Genetic Algorithms:** Applied to optimize patient appointment scheduling, attempting to maximize patient throughput while escaping local optima.

### 4. Knowledge Representation
* **Propositional Logic:** Uses a forward-chaining inference engine to derive medical conclusions from basic facts (e.g., `high_bp ∧ high_cholesterol → cardiovascular_risk`).
* **First-Order Predicate Logic (FOPL):** Employs variable binding and backward-chaining to evaluate universally quantified rules across different patient age groups and symptoms.

### 5. Probability Theory & ML Statistics
* **Axioms, Random Variables, & Common Distributions:** Generates synthetic patient data using Normal distributions (vitals), Poisson processes (ER arrivals), and Bernoulli trials (recovery outcomes).
* **Mean, Variance, Joint & Conditional Distributions:** Calculates feature covariances to prove independent additive effects.
* **Bayes' Theorem:** Demonstrates medical diagnostic updates (Sensitivity/Specificity), adjusting the probability of High Risk after a positive diagnostic test.

### 6. Linear Algebra & Data Representation
* **Dimensionality Reduction:** Implements Covariance Matrices, Eigendecomposition, Principal Component Analysis (PCA), and Singular Value Decomposition (SVD) from scratch to project 6-dimensional patient data into a 2D visualization space.
* **Data Representation & Feature Learning:** Utilizes Z-score normalization, mutual information for feature importance, and engineers mathematical interaction terms (e.g., Age × Blood Pressure).

### 7. Convex Optimization
* **Gradient Descent Variants:** Implements Batch Gradient Descent, Stochastic Gradient Descent (SGD), and the adaptive **Adam** optimizer from scratch to find the global minimum of the log-loss function in Logistic Regression.

### 8. Statistical Decision Theory
* **Asymmetric Loss Functions:** Optimizes the classification threshold by weighing the cost of a False Negative (missed high-risk patient) against a False Positive, minimizing the overall Expected Loss.

### 9. Machine Learning Basics
* **Supervised Learning (Classification & Regression):** * *Linear Regression* (via Ordinary Least Squares) for continuous risk prediction.
  * *Logistic Regression*, *K-Nearest Neighbors (KNN)*, and *Decision Trees* (via Entropy/Information Gain) for binary high-risk classification.
* **Unsupervised Learning (Clustering):** Implements *K-Means* and *Agglomerative Hierarchical Clustering* to partition the patient population into risk groups without relying on predefined labels.
* **Reinforcement Learning:** Uses Tabular *Q-Learning* in a simulated triage environment, allowing an agent to deduce the optimal triage policy (Ward vs. ER vs. ICU) strictly through a reward/penalty mechanism.
* **Perspectives & Issues:** Addresses the limitations of synthetic data generation and the necessity of robust data pipelines in clinical settings.

### 10. Core ML Diagnostics & Model Selection
* **Overfitting & Underfitting:** Demonstrated via a Polynomial Regression sandbox, comparing Degree 1 (high bias/underfitting) against Degree 10 (high variance/overfitting).
* **Bias and Variance (Estimators):** Uses Bootstrap sampling to decompose total model error into Bias², Variance, and irreducible noise.
* **Hyper-parameters & Validation Sets:** Evaluates models using Grid Search (for KNN's 'k'), Random Search (for learning rates), and rigorous k-Fold Cross-Validation.
* **Bayesian Statistics:** Implements a fully probabilistic *Gaussian Naive Bayes* classifier leveraging class priors and Gaussian likelihoods.
* **The Curse of Dimensionality:** Contains a mathematical proof demonstrating how the ratio of nearest-to-furthest neighbor distances converges to 1 as dimensions scale from 2 to 100, rendering distance-based models (like KNN) unreliable in high-dimensional space.

---

## 🚀 Installation & Usage

Because IMRATS is built entirely from first principles, the dependency footprint is incredibly small. It requires zero external web APIs or heavy frameworks.

### Prerequisites
* Python 3.10+
