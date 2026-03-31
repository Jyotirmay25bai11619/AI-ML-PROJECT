# INTELLIGENT MEDICAL RISK ASSESSMENT & TRIAGE SYSTEM (IMRATS)
## A Comprehensive AI/ML Technical Project Report

---

## 1. PROJECT OVERVIEW

### 1.1 Title
**Intelligent Medical Risk Assessment & Triage System (IMRATS)**

### 1.2 Use Case
IMRATS is a self-contained Python application that simulates an AI-powered hospital intelligence platform. It ingests synthetic patient records (age, blood pressure, cholesterol, glucose, BMI, heart rate) and applies the full breadth of AI and Machine Learning techniques to:

- **Triage patients** by predicted cardiovascular risk
- **Route patients** through a hospital graph using optimal search strategies
- **Allocate medical resources** using adversarial game-tree search
- **Schedule appointments** using local search optimisation
- **Diagnose risks** using logical knowledge bases and probabilistic inference
- **Learn predictive models** from data using supervised, unsupervised and reinforcement learning
- **Evaluate model quality** rigorously with bias-variance analysis, cross-validation and hyperparameter search

The project is entirely self-contained — no web APIs, no external ML frameworks (sklearn, TensorFlow, PyTorch). Every algorithm is implemented from first principles using only **NumPy**, **SciPy** and **Matplotlib**.

---

## 2. TOOLS & TECHNOLOGIES

| Component | Tool/Library | Purpose |
|-----------|-------------|---------|
| Language | Python 3.10+ | All implementation |
| Numerics | NumPy | Matrix ops, linear algebra, random vars |
| Visualisation | Matplotlib | All 6 plot figures |
| Statistics | SciPy | Distribution utilities |
| No ML frameworks | From scratch | All ML algorithms hand-coded |
| No external APIs | Standalone | Zero network dependency |

**Run the project:**
```bash
pip install numpy matplotlib scipy
python main.py
```

---

## 3. DATASET

A synthetic patient dataset of **600 records** with 6 clinical features is generated via controlled distributions:

| Feature | Distribution | Parameters |
|---------|-------------|------------|
| Age | Normal | μ=50, σ=15, clipped [18,90] |
| Blood Pressure | Normal | μ=120, σ=20, clipped [80,200] |
| Cholesterol | Normal | μ=200, σ=40, clipped [100,350] |
| Glucose | Normal | μ=100, σ=25, clipped [60,300] |
| BMI | Normal | μ=26, σ=5, clipped [15,45] |
| Heart Rate | Normal | μ=75, σ=12, clipped [50,120] |

**Label:** A risk score is computed as a weighted combination of the features plus Gaussian noise; patients with score > 0.45 are labelled *high-risk* (class 1).

---

## 4. TOPIC COVERAGE

---

### 4.1 Problem Solving & Search Strategies

**How it's covered:**  
A hospital navigation graph with 10 nodes (Reception, Triage, ER, ICU, Surgery, Recovery, Ward, Radiology, Pharmacy, Discharge) and weighted edges models the problem of routing a patient from Reception to Discharge.

#### 4.1.1 Uninformed Search

| Algorithm | Principle | Result |
|-----------|-----------|--------|
| **BFS** (Breadth-First Search) | Explores nodes level by level; guarantees shortest hop-count path | 2-step path (Reception → Pharmacy → Discharge) |
| **DFS** (Depth-First Search) | Explores as deep as possible before backtracking | 8-step path (explores via ICU, Surgery etc.) |
| **UCS** (Uniform Cost Search) | Priority queue ordered by cumulative cost; guarantees cheapest path | Cost=6, same route as BFS in this graph |

BFS and UCS find the optimal path by different criteria (hops vs. weight). DFS is fast but non-optimal, useful when memory is limited.

#### 4.1.2 Informed Search

| Algorithm | Heuristic | Result |
|-----------|-----------|--------|
| **Greedy Best-First** | Straight-line distance estimate h(n) to Discharge | 2-step path, fast but not guaranteed optimal |
| **A\*** | f(n) = g(n) + h(n) — combines actual cost and heuristic | Optimal cost=6, balances speed and correctness |

A* is admissible (never overestimates) because the heuristic is a true lower bound, guaranteeing an optimal solution.

---

### 4.2 Adversarial Search — Minimax with Alpha-Beta Pruning

**Use case:** A resource allocation game between the Hospital (MAX player — wants to maximise patient coverage) and the Budget Committee (MIN player — wants to minimise resource allocation).

**Implementation:**
- States encode `(beds, equipment)` pairs in [1,3]×[1,3]
- Terminal states have pre-defined utility scores
- Alpha-beta pruning prunes branches where β ≤ α, avoiding needless exploration

**Result:** From state (2 beds, 2 equipment), the game-tree recommends allocating to (3 beds, 3 equipment) with game value 5, exploring only 82 nodes (vs. ~729 without pruning).

**Concepts demonstrated:** Game trees, minimax theorem, alpha-beta pruning, zero-sum games.

---

### 4.3 Local Search Algorithms

Applied to **patient appointment scheduling**: find an ordering of 8 patients (each requiring 1–4 time slots) that maximises throughput while minimising descent in priority.

| Algorithm | Key Idea | Score Achieved |
|-----------|----------|----------------|
| **Hill Climbing** | Accept only improving neighbours; stops at local optima | 18.0 |
| **Simulated Annealing** | Accept worse states probabilistically at high temperature T | 18.0 |
| **Genetic Algorithm** | Crossover + mutation on a population; elitist selection | 18.0 |

SA is theoretically superior for escaping local optima. GA explores the space in parallel. Hill climbing is fastest but most likely to get trapped.

---

### 4.4 Knowledge Representation

#### 4.4.1 Propositional Logic
A forward-chaining inference engine uses a KB of facts and rules to derive medical conclusions:

```
Facts:  high_bp, high_cholesterol, age_over_50
Rules:  high_bp ∧ high_cholesterol  →  cardiovascular_risk
        cardiovascular_risk ∧ age_over_50  →  high_priority_triage
        high_priority_triage  →  admit_immediately
```

The engine correctly infers `admit_immediately` via two-step chain reasoning.

#### 4.4.2 First-Order Predicate Logic (FOPL)
A minimal FOPL engine with variable binding and backward-chaining evaluates universally-quantified rules:

```prolog
∀p. HasSymptom(p, chest_pain) ∧ HasSymptom(p, high_bp) → CardiacRisk(p)
∀p. CardiacRisk(p) ∧ AgeGroup(p, senior)              → HighPriority(p)
```

Patient Alice (chest_pain, high_bp, senior) → CardiacRisk=True, HighPriority=True  
Patient Bob  (fatigue, adult)               → CardiacRisk=False, HighPriority=False

---

### 4.5 Probability Theory

#### Kolmogorov Axioms
- P(HighRisk) = 0.350, P(Symptom) = 0.420, P(H∩S) = 0.200
- P(H|S) = 0.476 — conditional probability (how likely is high-risk given symptom)
- P(S|H) = 0.571 — reverse conditional

#### Bayes' Theorem (Medical Diagnostic Test)
With sensitivity=0.90 and specificity=0.95:
```
P(HighRisk | Test+) = P(Test+ | HighRisk) × P(HighRisk) / P(Test+)
                    = 0.90 × 0.35 / 0.348  =  0.906
```
A positive test raises risk probability from 35% to 90.6%.

#### Random Variables & Distributions
- **Normal/Gaussian** — Age, BP, Cholesterol (continuous real-valued)
- **Poisson** — ER arrivals per hour (count process, λ=5)
- **Bernoulli** — Recovery outcome (binary trial, p=0.85)

#### Mean, Variance, Joint & Conditional Distributions
Computed for all 6 features. Covariance and correlation between Age and BP are reported, showing near-independence (corr ≈ -0.04) in the synthetic data.

---

### 4.6 Linear Algebra

#### Covariance Matrix & Eigendecomposition
The 6×6 covariance matrix of normalised features is eigendecomposed using `np.linalg.eigh`. Eigenvalues ≈ {1.11, 1.07, 1.04, 0.98, 0.92, 0.89} — near-uniform spread indicating uncorrelated features (by design).

#### PCA — Principal Component Analysis
Implemented from scratch:
1. Compute covariance matrix C = XᵀX / (n-1)
2. Eigendecompose C → sort eigenvectors by descending eigenvalue
3. Project: Z = X × W_k

PC1+PC2 explain **36.2%** of variance; the 2D projection is used for all visualisations.

#### SVD — Singular Value Decomposition
`np.linalg.svd` applied to the 600×6 normalised matrix. Six non-zero singular values confirm full rank. SVD underpins PCA, low-rank approximation, and latent factor models.

---

### 4.7 Convex Optimisation

Three optimisers are implemented from scratch and applied to Logistic Regression:

| Optimiser | Update Rule | Final Loss |
|-----------|-------------|-----------|
| **Batch Gradient Descent** | w ← w − α·(1/n)·Xᵀ(σ(Xw)−y) | 0.3738 |
| **SGD** | w ← w − α·xᵢ·(σ(xᵢᵀw)−yᵢ) per sample | 0.3545 |
| **Adam** | Adaptive moments: m̂/(√v̂+ε) | 0.3599 |

Log-loss (cross-entropy) is a convex function of w for logistic regression; gradient descent is guaranteed to converge to the global minimum.

**Adam** uses bias-corrected first and second moment estimates to adaptively scale learning rates per parameter — the de facto standard for deep learning.

---

### 4.8 Statistical Decision Theory

#### Loss Functions
From the Adam-trained Logistic Regression model:
- Accuracy: 0.845 | Precision: 0.697 | Recall: 0.484 | F1: 0.571

#### Decision Threshold Optimisation
In medical settings, a **False Negative** (missed high-risk patient) costs 5× more than a False Positive. The expected loss at different thresholds:

| Threshold | FP | FN | Expected Loss |
|-----------|----|----|---------------|
| 0.3 | 82 | 30 | 0.387 ← optimal |
| 0.5 | 27 | 66 | 0.595 |
| 0.6 | 11 | 84 | 0.718 |

Statistical Decision Theory formalises this as minimising expected loss E[L(y, ŷ)] = Σ P(y)·L(y, ŷ(x)).

---

### 4.9 Supervised Learning

All models are implemented from scratch. Dataset split: 70% train / 15% val / 15% test.

| Model | Principle | Test Accuracy |
|-------|-----------|--------------|
| **Linear Regression** | OLS closed form: w = (XᵀX)⁻¹Xᵀy | R²=0.29 |
| **Logistic Regression** | Adam-optimised log-loss | 0.7889 |
| **KNN (k=7)** | Majority vote among k nearest neighbours | 0.7444 |
| **Gaussian Naive Bayes** | Bayesian posterior, Gaussian likelihood | 0.7778 |
| **Decision Tree** | Entropy-based information gain splits | 0.7556 |

**Logistic Regression** (Adam) achieves the highest accuracy, benefiting from continuous gradient updates and flexible learning rates.

---

### 4.10 Unsupervised Learning

#### K-Means Clustering
Iterative EM-style algorithm:
1. Assign each point to nearest centroid
2. Recompute centroids as cluster means
3. Repeat until convergence

K=3 clusters of sizes {175, 218, 207} partition the patient population into low/medium/high-risk groups. Elbow method (inertia vs K) guides cluster count selection.

#### Agglomerative Hierarchical Clustering
Complete-linkage clustering on a 50-sample subset forms 3 clusters via bottom-up merging, providing a dendrogram-like interpretable structure with no fixed K required at training time.

---

### 4.11 Reinforcement Learning — Q-Learning

**Environment:** A simplified triage environment with 5 severity states (0–4) and 3 actions (Ward, ER, ICU). Correct triage earns +10, wrong triage −5.

**Algorithm:** Tabular Q-Learning with ε-greedy exploration:
```
Q(s,a) ← Q(s,a) + α[r + γ·max_a'Q(s',a') − Q(s,a)]
```

After 2000 episodes, the Q-table has converged to the **correct optimal policy**:
- Severity 0–1 → Ward
- Severity 2–3 → ER
- Severity 4 → ICU

This demonstrates policy gradient learning without labelled training data.

---

### 4.12 Overfitting, Underfitting & Bias-Variance

#### Polynomial Regression Demo
Fitting degree-1 to degree-11 polynomials to the age–risk relationship:
- **Degree 1:** high train MSE + high test MSE = **underfitting** (high bias)
- **Degree 10:** low train MSE + high test MSE = **overfitting** (high variance)
- **Degree 7:** lowest test MSE = **optimal bias-variance tradeoff**

#### Bias-Variance Decomposition (Bootstrap)
Using 20 bootstrap samples:
- Bias² = 0.134 (model systematically underestimates risk)
- Variance = 0.002 (model is stable across samples)
- Noise ≈ 0.050 (irreducible)
- Total Error ≈ 0.186

The bias dominates — a signal to use more expressive models or add features.

---

### 4.13 Curse of Dimensionality

As dimensionality increases, the ratio of nearest-to-furthest distance approaches 1:

| Dimensions | Nearest Distance | Furthest Distance | Ratio |
|------------|-----------------|-------------------|-------|
| 2 | 0.136 | 4.609 | 0.03 |
| 10 | 1.792 | 7.716 | 0.23 |
| 50 | 6.448 | 12.943 | 0.50 |
| 100 | 11.718 | 16.697 | **0.70** ← converging |

In high dimensions, all points are approximately equidistant, making distance-based methods (KNN, K-Means) unreliable. This is the core curse: data becomes sparse, distances become meaningless, and models require exponentially more samples.

---

### 4.14 Hyperparameters & Validation Sets

#### Grid Search (KNN)
k ∈ {1, 3, 5, 7, 9, 11, 15, 21} evaluated on the validation set. Optimal k=9 (Val Acc=0.789). The validation set acts as a proxy for test performance without leaking test information.

#### Random Search (Logistic Regression)
10 random samples from lr ∈ [10⁻³, 10⁻¹] and epochs ∈ [100, 500]. Best: lr=0.044, epochs=308 (Val Acc=0.800). Random search is more efficient than grid search in high-dimensional hyperparameter spaces.

#### k-Fold Cross-Validation (k=5)
5-Fold CV on full dataset: Mean=0.837 ± 0.034. CV gives a more reliable estimate of generalisation error by averaging over k different train/val splits.

---

### 4.15 Estimators, Bias & Bayesian Statistics

#### Estimators
- **OLS** for linear regression is an unbiased, minimum-variance (BLUE) estimator by Gauss-Markov theorem
- **MLE** is used implicitly in Logistic Regression (maximising log-likelihood = minimising log-loss)
- **MAP** is the Bayesian equivalent — adds a prior term equivalent to L2 regularisation

#### Bayesian Statistics
**Gaussian Naive Bayes** is a fully probabilistic classifier:
```
P(class | x) ∝ P(class) × ∏ᵢ P(xᵢ | class)
```
Class priors: P(0)=0.80, P(1)=0.20. Likelihoods modelled as Gaussians per feature per class. Classification selects the class with highest log-posterior.

Bayesian updating (Bayes' theorem) is applied directly to diagnostic testing — prior P(HighRisk)=0.35 becomes posterior 0.906 after a positive test.

---

### 4.16 Data Representations & Feature Learning

#### Feature Importance
Absolute Pearson correlation with the binary label:
1. Age (0.386) — strongest predictor
2. Blood Pressure (0.283)
3. Cholesterol (0.214)
4. BMI (0.077)
5. Glucose (0.038)
6. Heart Rate (0.021)

#### Feature Engineering
Adding an **Age × BloodPressure interaction term** tests whether the joint effect of these top features exceeds their individual predictive power. Evaluated on test set — in this dataset the interaction did not improve over the baseline, indicating independent additive effects.

---

## 5. VISUALISATIONS

Six figures are saved to the `outputs/` directory:

| File | Contents |
|------|----------|
| `01_feature_distributions.png` | Histograms of all 6 features by risk class |
| `02_search_strategies.png` | Path comparison chart + local search scores |
| `03_optimisation.png` | Optimiser convergence curves + Gaussian PDFs |
| `04_pca_bias_variance.png` | PCA 2D scatter + overfitting/underfitting curve |
| `05_clustering_rl.png` | K-Means clusters in PCA space + RL reward curve |
| `06_model_comparison.png` | Model accuracy bar chart + curse of dimensionality |

---

## 6. CONCLUSION

IMRATS demonstrates that every core topic in an AI/ML curriculum can be grounded in a single coherent application domain. By anchoring abstract algorithms — from A* search to Q-learning — in the tangible context of medical triage, the project shows:

1. **Search** is the backbone of planning and navigation
2. **Logic** enables interpretable, rule-based reasoning
3. **Probability** formalises uncertainty and evidence integration
4. **Linear Algebra** is the language of data transformation
5. **Optimisation** is how models learn from data
6. **ML algorithms** are tools for discovering patterns in complex data
7. **Rigorous evaluation** (CV, bias-variance, threshold tuning) is what separates academic prototypes from production systems

All 600+ lines of Python run end-to-end in under 30 seconds with three standard scientific libraries and zero internet access.

---

## 7. HOW TO RUN

```bash
# 1. Install dependencies (one-time)
pip install numpy matplotlib scipy

# 2. Run the project
python main.py

# 3. View outputs
ls outputs/
```

**Expected runtime:** ~15–30 seconds on any modern laptop.

---

*Project: IMRATS | Language: Python 3.10+ | Dependencies: NumPy, Matplotlib, SciPy*
