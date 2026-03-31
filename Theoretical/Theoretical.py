#!/usr/bin/env python3
"""
================================================================================
  INTELLIGENT MEDICAL RISK ASSESSMENT & TRIAGE SYSTEM (IMRATS)
  A Comprehensive AI/ML Technical Project
================================================================================
  Covers All Topics:
    - Problem Solving & Search (BFS, DFS, UCS, A*, Greedy, Minimax, Local Search)
    - Knowledge Representation (Propositional Logic, First-Order Predicate Logic)
    - Probability Theory (Axioms, Distributions, Bayes, Conditional/Joint)
    - Linear Algebra (PCA, SVD, Eigenvalues)
    - Convex Optimization (Gradient Descent, SGD, Adam)
    - Statistical Decision Theory
    - ML Basics: Supervised, Unsupervised, Reinforcement Learning
    - Classification, Clustering, Regression
    - Overfitting/Underfitting, Bias-Variance, Curse of Dimensionality
    - Bayesian Statistics, Hyperparameter Validation

  Requirements: numpy, matplotlib, scipy
  Run:         python main.py
================================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import deque, defaultdict
import heapq, math, random, warnings, os
from itertools import product as cartesian_product

warnings.filterwarnings('ignore')
np.random.seed(42)
random.seed(42)

os.makedirs("outputs", exist_ok=True)

DIVIDER = "=" * 72
SECTION  = "-" * 72

def section_header(title):
    print(f"\n{DIVIDER}")
    print(f"  {title}")
    print(DIVIDER)

# ============================================================================
#  PART 0 — SYNTHETIC MEDICAL DATASET
# ============================================================================

def generate_medical_dataset(n=600):
    """
    Synthesise a patient record dataset.
    Features: age, blood_pressure, cholesterol, glucose, bmi, heart_rate
    Label   : 0 = low risk, 1 = high risk
    """
    age          = np.random.normal(50, 15, n).clip(18, 90)
    bp           = np.random.normal(120, 20, n).clip(80, 200)
    cholesterol  = np.random.normal(200, 40, n).clip(100, 350)
    glucose      = np.random.normal(100, 25, n).clip(60, 300)
    bmi          = np.random.normal(26,  5, n).clip(15, 45)
    heart_rate   = np.random.normal(75, 12, n).clip(50, 120)

    risk = (0.30 * (age - 18) / 72
          + 0.25 * (bp - 80) / 120
          + 0.20 * (cholesterol - 100) / 250
          + 0.15 * (glucose - 60) / 240
          + 0.10 * (bmi - 15) / 30)
    risk += np.random.normal(0, 0.08, n)
    labels = (risk > 0.45).astype(int)

    X = np.column_stack([age, bp, cholesterol, glucose, bmi, heart_rate])
    names = ['Age', 'BloodPressure', 'Cholesterol', 'Glucose', 'BMI', 'HeartRate']
    return X, labels, names

section_header("PART 0 — DATASET GENERATION")
X_raw, y, feature_names = generate_medical_dataset(600)
print(f"  Patients   : {len(X_raw)}")
print(f"  Features   : {feature_names}")
print(f"  High-risk  : {y.sum()} ({100*y.mean():.1f} %)")
print(f"  Low-risk   : {(1-y).sum()} ({100*(1-y).mean():.1f} %)")


# ============================================================================
#  PART 1 — SEARCH STRATEGIES
# ============================================================================
section_header("PART 1 — SEARCH STRATEGIES")

# ---------- Hospital Navigation Graph ----------------------------------------
HOSPITAL_GRAPH = {
    'Reception':   {'Triage': 2, 'Pharmacy': 5},
    'Triage':      {'Reception': 2, 'ER': 3, 'ICU': 8, 'Radiology': 4},
    'ER':          {'Triage': 3, 'ICU': 5, 'Surgery': 6},
    'ICU':         {'Triage': 8, 'ER': 5, 'Surgery': 3},
    'Surgery':     {'ER': 6, 'ICU': 3, 'Recovery': 2},
    'Recovery':    {'Surgery': 2, 'Ward': 3},
    'Ward':        {'Recovery': 3, 'Pharmacy': 4, 'Discharge': 2},
    'Radiology':   {'Triage': 4, 'Ward': 5},
    'Pharmacy':    {'Reception': 5, 'Ward': 4, 'Discharge': 1},
    'Discharge':   {'Ward': 2, 'Pharmacy': 1},
}

HEURISTIC = {   # straight-line distance estimate to 'Discharge'
    'Reception': 10, 'Triage': 9, 'ER': 8, 'ICU': 7,
    'Surgery': 5,    'Recovery': 4, 'Ward': 3,
    'Radiology': 7,  'Pharmacy': 2, 'Discharge': 0,
}

# 1-a  BFS  (Uninformed)
def bfs(graph, start, goal):
    queue   = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == goal:
            return path
        for nb in graph.get(node, {}):
            if nb not in visited:
                visited.add(nb)
                queue.append(path + [nb])
    return None

# 1-b  DFS  (Uninformed)
def dfs(graph, start, goal, path=None, visited=None):
    if path is None:
        path, visited = [start], {start}
    if start == goal:
        return path
    for nb in graph.get(start, {}):
        if nb not in visited:
            visited.add(nb)
            result = dfs(graph, nb, goal, path + [nb], visited)
            if result:
                return result
    return None

# 1-c  UCS – Uniform Cost Search  (Uninformed)
def ucs(graph, start, goal):
    pq = [(0, start, [start])]
    visited = {}
    while pq:
        cost, node, path = heapq.heappop(pq)
        if node in visited:
            continue
        visited[node] = cost
        if node == goal:
            return path, cost
        for nb, w in graph.get(node, {}).items():
            if nb not in visited:
                heapq.heappush(pq, (cost + w, nb, path + [nb]))
    return None, float('inf')

# 1-d  Greedy Best-First  (Informed)
def greedy_bfs(graph, start, goal, heuristic):
    pq = [(heuristic[start], start, [start])]
    visited = {start}
    while pq:
        _, node, path = heapq.heappop(pq)
        if node == goal:
            return path
        for nb in graph.get(node, {}):
            if nb not in visited:
                visited.add(nb)
                heapq.heappush(pq, (heuristic[nb], nb, path + [nb]))
    return None

# 1-e  A*  (Informed)
def astar(graph, start, goal, heuristic):
    pq = [(heuristic[start], 0, start, [start])]
    best_cost = {start: 0}
    while pq:
        f, g, node, path = heapq.heappop(pq)
        if node == goal:
            return path, g
        if g > best_cost.get(node, float('inf')):
            continue
        for nb, w in graph.get(node, {}).items():
            ng = g + w
            if ng < best_cost.get(nb, float('inf')):
                best_cost[nb] = ng
                heapq.heappush(pq, (ng + heuristic[nb], ng, nb, path + [nb]))
    return None, float('inf')

bfs_path    = bfs(HOSPITAL_GRAPH, 'Reception', 'Discharge')
dfs_path    = dfs(HOSPITAL_GRAPH, 'Reception', 'Discharge')
ucs_path, ucs_cost   = ucs(HOSPITAL_GRAPH, 'Reception', 'Discharge')
greedy_path = greedy_bfs(HOSPITAL_GRAPH, 'Reception', 'Discharge', HEURISTIC)
astar_path, astar_cost = astar(HOSPITAL_GRAPH, 'Reception', 'Discharge', HEURISTIC)

print(f"\n  Route: Reception → Discharge")
print(f"  BFS    path  : {' → '.join(bfs_path)}")
print(f"  DFS    path  : {' → '.join(dfs_path)}")
print(f"  UCS    path  : {' → '.join(ucs_path)} (cost={ucs_cost})")
print(f"  Greedy path  : {' → '.join(greedy_path)}")
print(f"  A*     path  : {' → '.join(astar_path)} (cost={astar_cost})")

# ============================================================================
#  PART 2 — ADVERSARIAL SEARCH (Minimax + Alpha-Beta Pruning)
# ============================================================================
section_header("PART 2 — ADVERSARIAL SEARCH")

# Medical Resource Allocation Game:
# MAX player = Hospital (wants max patient coverage)
# MIN player = Budget Committee (wants to minimise allocation)
# States encode allocated beds and equipment (simplified game tree)

class MedResourceGame:
    """Minimax game over resource-allocation decisions."""

    SCENARIOS = {
        # (beds, equipment): score
        (3, 3): 10, (3, 2): 7,  (3, 1): 4,
        (2, 3): 6,  (2, 2): 5,  (2, 1): 2,
        (1, 3): 3,  (1, 2): 1,  (1, 1): -2,
    }

    def __init__(self):
        self.nodes_explored = 0

    def terminal(self, depth): return depth == 0

    def evaluate(self, state):
        return self.SCENARIOS.get(state, 0)

    def children(self, state, maximising):
        beds, equip = state
        moves = []
        if maximising:
            for db in [0, 1]:
                for de in [0, 1]:
                    ns = (min(beds + db, 3), min(equip + de, 3))
                    if ns != state:
                        moves.append(ns)
        else:
            for db in [0, -1]:
                for de in [0, -1]:
                    ns = (max(beds + db, 1), max(equip + de, 1))
                    if ns != state:
                        moves.append(ns)
        return moves or [state]

    def minimax(self, state, depth, maximising, alpha, beta):
        self.nodes_explored += 1
        if self.terminal(depth) or not self.children(state, maximising):
            return self.evaluate(state), state

        if maximising:
            best_val, best_state = -math.inf, state
            for child in self.children(state, True):
                val, _ = self.minimax(child, depth - 1, False, alpha, beta)
                if val > best_val:
                    best_val, best_state = val, child
                alpha = max(alpha, val)
                if beta <= alpha:
                    break
            return best_val, best_state
        else:
            best_val, best_state = math.inf, state
            for child in self.children(state, False):
                val, _ = self.minimax(child, depth - 1, True, alpha, beta)
                if val < best_val:
                    best_val, best_state = val, child
                beta = min(beta, val)
                if beta <= alpha:
                    break
            return best_val, best_state

game = MedResourceGame()
initial_state = (2, 2)   # 2 beds, 2 equipment units
best_val, best_action = game.minimax(initial_state, depth=4,
                                     maximising=True,
                                     alpha=-math.inf, beta=math.inf)
print(f"\n  Initial State   : {initial_state[0]} beds, {initial_state[1]} equipment")
print(f"  Best Action     : {best_action[0]} beds, {best_action[1]} equipment")
print(f"  Game Value      : {best_val}")
print(f"  Nodes Explored  : {game.nodes_explored}")

# ============================================================================
#  PART 3 — LOCAL SEARCH ALGORITHMS
# ============================================================================
section_header("PART 3 — LOCAL SEARCH ALGORITHMS")

# Objective: Optimise patient scheduling (maximise throughput given constraints)
# State: sequence of 8 patients, each needing 1–4 time-slots
# Fitness: higher throughput = better

def schedule_fitness(schedule):
    """Score a patient schedule (higher = better)."""
    total, penalty = 0, 0
    for i, s in enumerate(schedule):
        total += (s + 1) * (i + 1) * 0.1          # reward early high-need patients
        if i > 0 and schedule[i - 1] > s:
            penalty += 0.5                          # penalise descending priority
    return total - penalty

def random_schedule(n=8):
    return [random.randint(1, 4) for _ in range(n)]

def neighbour(schedule):
    s = schedule[:]
    i = random.randint(0, len(s) - 1)
    s[i] = random.randint(1, 4)
    return s

# 3-a  Hill Climbing
def hill_climbing(n_iter=1000):
    state = random_schedule()
    score = schedule_fitness(state)
    history = [score]
    for _ in range(n_iter):
        nb = neighbour(state)
        ns = schedule_fitness(nb)
        if ns > score:
            state, score = nb, ns
        history.append(score)
    return state, score, history

# 3-b  Simulated Annealing
def simulated_annealing(T_start=10.0, T_end=0.01, cooling=0.995, n_iter=1500):
    state = random_schedule()
    score = schedule_fitness(state)
    best_state, best_score = state[:], score
    T = T_start
    history = [score]
    for _ in range(n_iter):
        nb = neighbour(state)
        ns = schedule_fitness(nb)
        delta = ns - score
        if delta > 0 or random.random() < math.exp(delta / T):
            state, score = nb, ns
            if score > best_score:
                best_state, best_score = state[:], score
        T = max(T * cooling, T_end)
        history.append(score)
    return best_state, best_score, history

# 3-c  Genetic Algorithm
def genetic_algorithm(pop_size=30, n_gen=100, mut_rate=0.1):
    pop = [random_schedule() for _ in range(pop_size)]
    history = []
    for _ in range(n_gen):
        fitness   = [schedule_fitness(s) for s in pop]
        best_idx  = int(np.argmax(fitness))
        history.append(fitness[best_idx])
        # Selection (tournament)
        new_pop = [pop[best_idx]]               # elitism
        while len(new_pop) < pop_size:
            a, b = random.sample(range(pop_size), 2)
            parent1 = pop[a] if fitness[a] >= fitness[b] else pop[b]
            c, d = random.sample(range(pop_size), 2)
            parent2 = pop[c] if fitness[c] >= fitness[d] else pop[d]
            # Single-point crossover
            cp = random.randint(1, len(parent1) - 1)
            child = parent1[:cp] + parent2[cp:]
            # Mutation
            if random.random() < mut_rate:
                child = neighbour(child)
            new_pop.append(child)
        pop = new_pop
    best = max(pop, key=schedule_fitness)
    return best, schedule_fitness(best), history

hc_sched,  hc_score,  hc_hist  = hill_climbing()
sa_sched,  sa_score,  sa_hist  = simulated_annealing()
ga_sched,  ga_score,  ga_hist  = genetic_algorithm()

print(f"\n  Hill Climbing      best score: {hc_score:.3f}  schedule: {hc_sched}")
print(f"  Simulated Annealing best score: {sa_score:.3f}  schedule: {sa_sched}")
print(f"  Genetic Algorithm  best score: {ga_score:.3f}  schedule: {ga_sched}")


# ============================================================================
#  PART 4 — KNOWLEDGE REPRESENTATION
# ============================================================================
section_header("PART 4 — KNOWLEDGE REPRESENTATION")

# ---- 4-a  Propositional Logic KB ----------------------------------------
print("\n  [4-a] Propositional Logic — Medical Diagnosis Rules")

class PropKB:
    """Simple propositional knowledge base with forward chaining."""

    def __init__(self):
        self.facts = set()
        self.rules = []   # list of (premises_set, conclusion)

    def tell_fact(self, fact): self.facts.add(fact)

    def tell_rule(self, premises, conclusion):
        self.rules.append((set(premises), conclusion))

    def ask(self, query):
        """Forward-chain until fixpoint."""
        inferred = set(self.facts)
        changed = True
        while changed:
            changed = False
            for prem, conc in self.rules:
                if prem.issubset(inferred) and conc not in inferred:
                    inferred.add(conc)
                    changed = True
        return query in inferred

kb = PropKB()
# Facts about a patient
kb.tell_fact('high_bp')
kb.tell_fact('high_cholesterol')
kb.tell_fact('age_over_50')

# Medical rules
kb.tell_rule(['high_bp', 'high_cholesterol'],         'cardiovascular_risk')
kb.tell_rule(['cardiovascular_risk', 'age_over_50'],  'high_priority_triage')
kb.tell_rule(['high_priority_triage'],                'admit_immediately')

for query in ['cardiovascular_risk', 'high_priority_triage', 'admit_immediately']:
    print(f"    KB ⊢ {query:<30} → {kb.ask(query)}")

# ---- 4-b  First-Order Predicate Logic (FOPL) Interpreter ----------------
print("\n  [4-b] First-Order Predicate Logic")

class FOPLEngine:
    """Minimal FOPL engine with ground-term resolution."""

    def __init__(self):
        self.facts   = set()   # (predicate, tuple_of_args)
        self.rules   = []      # (head, body_list)  — body = list of (pred, args)

    def assert_fact(self, pred, *args):
        self.facts.add((pred, args))

    def add_rule(self, head, body):
        self.rules.append((head, body))

    def query(self, pred, *args):
        if (pred, args) in self.facts:
            return True
        for head, body in self.rules:
            hp, ha = head
            if hp == pred and len(ha) == len(args):
                bindings = {}
                ok = True
                for h_arg, q_arg in zip(ha, args):
                    if h_arg.startswith('?'):
                        bindings[h_arg] = q_arg
                    elif h_arg != q_arg:
                        ok = False; break
                if not ok:
                    continue
                body_ok = all(
                    self.query(bp, *(bindings.get(a, a) for a in ba))
                    for bp, ba in body)
                if body_ok:
                    return True
        return False

engine = FOPLEngine()
# Facts:  HasSymptom(patient, symptom),  Age(patient, age_group)
engine.assert_fact('HasSymptom', 'Alice', 'chest_pain')
engine.assert_fact('HasSymptom', 'Alice', 'high_bp')
engine.assert_fact('AgeGroup',   'Alice', 'senior')
engine.assert_fact('HasSymptom', 'Bob',   'fatigue')
engine.assert_fact('AgeGroup',   'Bob',   'adult')

# Rules
engine.add_rule(('CardiacRisk', ('?p',)),
                [('HasSymptom', ('?p', 'chest_pain')),
                 ('HasSymptom', ('?p', 'high_bp'))])

engine.add_rule(('HighPriority', ('?p',)),
                [('CardiacRisk', ('?p',)),
                 ('AgeGroup',    ('?p', 'senior'))])

for patient in ['Alice', 'Bob']:
    cr = engine.query('CardiacRisk',  patient)
    hp = engine.query('HighPriority', patient)
    print(f"    Patient {patient:<6}: CardiacRisk={cr}  HighPriority={hp}")


# ============================================================================
#  PART 5 — PROBABILITY THEORY
# ============================================================================
section_header("PART 5 — PROBABILITY THEORY")

# ---- 5-a  Axioms & Basic Calculations
print("\n  [5-a] Kolmogorov Axioms & Basic Probability")
total_patients = 1000
high_risk      = 350
has_symptom    = 420
both           = 200

P_H  = high_risk   / total_patients
P_S  = has_symptom / total_patients
P_HS = both        / total_patients

print(f"    P(HighRisk)            = {P_H:.3f}")
print(f"    P(Symptom)             = {P_S:.3f}")
print(f"    P(H∩S)                 = {P_HS:.3f}")
print(f"    P(H∪S)                 = {P_H + P_S - P_HS:.3f}")
print(f"    P(H|S)  Conditional    = {P_HS/P_S:.3f}")
print(f"    P(S|H)  Conditional    = {P_HS/P_H:.3f}")

# ---- 5-b  Bayes' Theorem
print("\n  [5-b] Bayes' Theorem — Diagnostic Update")
P_test_pos_given_risk    = 0.90   # sensitivity
P_test_pos_given_no_risk = 0.05   # 1 - specificity
P_no_risk = 1 - P_H

P_test_pos = (P_test_pos_given_risk    * P_H
            + P_test_pos_given_no_risk * P_no_risk)

P_risk_given_pos = (P_test_pos_given_risk * P_H) / P_test_pos
print(f"    Sensitivity             = {P_test_pos_given_risk}")
print(f"    Specificity             = {1 - P_test_pos_given_no_risk}")
print(f"    P(Positive test)        = {P_test_pos:.3f}")
print(f"    P(HighRisk | Positive)  = {P_risk_given_pos:.3f}")

# ---- 5-c  Common Distributions
print("\n  [5-c] Common Distributions (Parameters)")
mu_age, sigma_age = X_raw[:,0].mean(), X_raw[:,0].std()
print(f"    Age  — Normal  μ={mu_age:.1f}  σ={sigma_age:.1f}")

rate_emergency = 5   # avg ER arrivals per hour
print(f"    ER arrivals/hr — Poisson  λ={rate_emergency}"
      f"  P(X=5)={math.exp(-rate_emergency)*rate_emergency**5/math.factorial(5):.4f}")

p_recovery = 0.85
print(f"    Recovery — Bernoulli  p={p_recovery}")

# ---- 5-d  Mean, Variance, Joint & Conditional
print("\n  [5-d] Statistics of Features")
for i, name in enumerate(feature_names):
    mu  = X_raw[:, i].mean()
    var = X_raw[:, i].var()
    print(f"    {name:<15}  μ={mu:7.2f}  σ²={var:8.2f}")

print(f"\n    Cov(Age, BP):         {np.cov(X_raw[:,0], X_raw[:,1])[0,1]:.3f}")
print(f"    Corr(Age, BP):        {np.corrcoef(X_raw[:,0], X_raw[:,1])[0,1]:.3f}")


# ============================================================================
#  PART 6 — LINEAR ALGEBRA
# ============================================================================
section_header("PART 6 — LINEAR ALGEBRA")

def z_score_normalise(X):
    mu = X.mean(axis=0)
    sigma = X.std(axis=0) + 1e-8
    return (X - mu) / sigma, mu, sigma

X_norm, mu_X, sigma_X = z_score_normalise(X_raw)

# ---- 6-a  Covariance Matrix & Eigendecomposition
print("\n  [6-a] Covariance Matrix Eigendecomposition")
C = np.cov(X_norm.T)
eigenvalues, eigenvectors = np.linalg.eigh(C)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues  = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]
explained    = eigenvalues / eigenvalues.sum()
print(f"    Eigenvalues  : {eigenvalues.round(3)}")
print(f"    Explained var: {explained.round(3)}")

# ---- 6-b  PCA (manual implementation)
print("\n  [6-b] PCA — Principal Component Analysis")

def pca(X, n_components=2):
    C = np.cov(X.T)
    vals, vecs = np.linalg.eigh(C)
    idx = np.argsort(vals)[::-1]
    components = vecs[:, idx[:n_components]]
    return X @ components, components, vals[idx] / vals.sum()

X_pca, pca_components, pca_explained = pca(X_norm, n_components=2)
print(f"    PC1 explained variance : {pca_explained[0]*100:.1f}%")
print(f"    PC2 explained variance : {pca_explained[1]*100:.1f}%")
print(f"    Total (2 PCs)          : {pca_explained[:2].sum()*100:.1f}%")

# ---- 6-c  SVD
print("\n  [6-c] SVD — Singular Value Decomposition")
U, S, Vt = np.linalg.svd(X_norm, full_matrices=False)
print(f"    Singular Values  : {S.round(2)}")
print(f"    Rank (approx.)   : {np.sum(S > 0.01)}")

# ============================================================================
#  PART 7 — CONVEX OPTIMIZATION
# ============================================================================
section_header("PART 7 — CONVEX OPTIMIZATION")

# Implement three optimisers from scratch for Logistic Regression

def sigmoid(z): return 1.0 / (1.0 + np.exp(-z.clip(-500, 500)))

def log_loss(y, y_pred):
    eps = 1e-9
    return -np.mean(y * np.log(y_pred + eps) + (1 - y) * np.log(1 - y_pred + eps))

# ---- 7-a  Batch Gradient Descent
def batch_gd(X, y, lr=0.05, n_epochs=300):
    w = np.zeros(X.shape[1])
    b = 0.0
    losses = []
    for _ in range(n_epochs):
        pred = sigmoid(X @ w + b)
        err  = pred - y
        w   -= lr * X.T @ err / len(y)
        b   -= lr * err.mean()
        losses.append(log_loss(y, pred))
    return w, b, losses

# ---- 7-b  SGD
def sgd(X, y, lr=0.01, n_epochs=300):
    w = np.zeros(X.shape[1])
    b = 0.0
    losses = []
    n = len(y)
    for _ in range(n_epochs):
        idx = np.random.permutation(n)
        for i in idx:
            pred = sigmoid(np.dot(X[i], w) + b)
            err  = pred - y[i]
            w   -= lr * X[i] * err
            b   -= lr * err
        losses.append(log_loss(y, sigmoid(X @ w + b)))
    return w, b, losses

# ---- 7-c  Adam Optimiser
def adam(X, y, lr=0.01, n_epochs=300, b1=0.9, b2=0.999, eps=1e-8):
    w  = np.zeros(X.shape[1])
    b  = 0.0
    mw = np.zeros_like(w);  mb = 0.0
    vw = np.zeros_like(w);  vb = 0.0
    losses = []
    for t in range(1, n_epochs + 1):
        pred = sigmoid(X @ w + b)
        err  = pred - y
        gw   = X.T @ err / len(y)
        gb   = err.mean()
        mw   = b1 * mw + (1 - b1) * gw
        mb   = b1 * mb + (1 - b1) * gb
        vw   = b2 * vw + (1 - b2) * gw ** 2
        vb   = b2 * vb + (1 - b2) * gb ** 2
        mw_h = mw / (1 - b1 ** t)
        mb_h = mb / (1 - b1 ** t)
        vw_h = vw / (1 - b2 ** t)
        vb_h = vb / (1 - b2 ** t)
        w   -= lr * mw_h / (np.sqrt(vw_h) + eps)
        b   -= lr * mb_h / (np.sqrt(vb_h) + eps)
        losses.append(log_loss(y, sigmoid(X @ w + b)))
    return w, b, losses

# Add bias column to X_norm for regression
X_aug = np.hstack([X_norm, np.ones((len(X_norm), 1))])

w_bgd, b_bgd, loss_bgd = batch_gd(X_norm, y.astype(float))
w_sgd, b_sgd, loss_sgd = sgd(X_norm, y.astype(float))
w_adm, b_adm, loss_adm = adam(X_norm, y.astype(float))

print(f"\n  Batch GD  — Final loss : {loss_bgd[-1]:.4f}")
print(f"  SGD       — Final loss : {loss_sgd[-1]:.4f}")
print(f"  Adam      — Final loss : {loss_adm[-1]:.4f}")


# ============================================================================
#  PART 8 — STATISTICAL DECISION THEORY
# ============================================================================
section_header("PART 8 — STATISTICAL DECISION THEORY")

# Decision Boundary & Loss Functions
print("\n  [8-a] Loss Functions")
y_pred_prob = sigmoid(X_norm @ w_adm + b_adm)
y_pred      = (y_pred_prob >= 0.5).astype(int)

TP = ((y_pred == 1) & (y == 1)).sum()
TN = ((y_pred == 0) & (y == 0)).sum()
FP = ((y_pred == 1) & (y == 0)).sum()
FN = ((y_pred == 0) & (y == 1)).sum()

accuracy    = (TP + TN) / len(y)
precision   = TP / (TP + FP + 1e-9)
recall      = TP / (TP + FN + 1e-9)
f1          = 2 * precision * recall / (precision + recall + 1e-9)

print(f"    Accuracy  : {accuracy:.4f}")
print(f"    Precision : {precision:.4f}")
print(f"    Recall    : {recall:.4f}")
print(f"    F1-Score  : {f1:.4f}")

print("\n  [8-b] Decision Thresholds & Expected Loss")
FP_cost, FN_cost = 1, 5          # FN is more costly (missed high-risk)
for thr in [0.3, 0.4, 0.5, 0.6]:
    yp = (y_pred_prob >= thr).astype(int)
    fp = ((yp == 1) & (y == 0)).sum()
    fn = ((yp == 0) & (y == 1)).sum()
    expected_loss = (fp * FP_cost + fn * FN_cost) / len(y)
    print(f"    Threshold={thr:.1f}  FP={fp:4d}  FN={fn:3d}  Expected Loss={expected_loss:.3f}")


# ============================================================================
#  PART 9 — MACHINE LEARNING FROM SCRATCH
# ============================================================================
section_header("PART 9 — MACHINE LEARNING ALGORITHMS")

# Train/Validation/Test split
def split_data(X, y, train=0.7, val=0.15):
    n = len(X)
    idx = np.random.permutation(n)
    t   = int(n * train)
    v   = int(n * (train + val))
    X_tr, y_tr = X[idx[:t]],   y[idx[:t]]
    X_va, y_va = X[idx[t:v]],  y[idx[t:v]]
    X_te, y_te = X[idx[v:]],   y[idx[v:]]
    return X_tr, y_tr, X_va, y_va, X_te, y_te

X_tr, y_tr, X_va, y_va, X_te, y_te = split_data(X_norm, y)

# ---- 9-a  LINEAR REGRESSION (for continuous risk score)
print("\n  [9-a] Linear Regression — Ordinary Least Squares")

class LinearRegression:
    def __init__(self):
        self.w = None

    def fit(self, X, y):
        X_b = np.hstack([X, np.ones((len(X), 1))])
        self.w = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y

    def predict(self, X):
        X_b = np.hstack([X, np.ones((len(X), 1))])
        return X_b @ self.w

    def mse(self, X, y):
        return np.mean((self.predict(X) - y) ** 2)

    def r2(self, X, y):
        ss_res = np.sum((y - self.predict(X)) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1 - ss_res / ss_tot

lr_model = LinearRegression()
lr_model.fit(X_tr, y_tr.astype(float))
print(f"    Train MSE : {lr_model.mse(X_tr, y_tr):.4f}  R²={lr_model.r2(X_tr, y_tr):.4f}")
print(f"    Test  MSE : {lr_model.mse(X_te, y_te):.4f}  R²={lr_model.r2(X_te, y_te):.4f}")

# ---- 9-b  LOGISTIC REGRESSION
print("\n  [9-b] Logistic Regression (Adam-trained)")

class LogisticRegression:
    def __init__(self, lr=0.01, epochs=400):
        self.lr = lr; self.epochs = epochs

    def fit(self, X, y):
        self.w, self.b, self.losses = adam(X, y.astype(float), lr=self.lr, n_epochs=self.epochs)

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, thr=0.5):
        return (self.predict_proba(X) >= thr).astype(int)

    def accuracy(self, X, y):
        return (self.predict(X) == y).mean()

log_reg = LogisticRegression()
log_reg.fit(X_tr, y_tr)
print(f"    Train Acc : {log_reg.accuracy(X_tr, y_tr):.4f}")
print(f"    Val   Acc : {log_reg.accuracy(X_va, y_va):.4f}")
print(f"    Test  Acc : {log_reg.accuracy(X_te, y_te):.4f}")

# ---- 9-c  k-NEAREST NEIGHBOURS
print("\n  [9-c] k-Nearest Neighbours")

class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_tr = X; self.y_tr = y

    def predict(self, X):
        preds = []
        for x in X:
            dists = np.linalg.norm(self.X_tr - x, axis=1)
            nn    = self.y_tr[np.argsort(dists)[:self.k]]
            preds.append(int(np.bincount(nn).argmax()))
        return np.array(preds)

    def accuracy(self, X, y):
        return (self.predict(X) == y).mean()

knn = KNN(k=7)
knn.fit(X_tr, y_tr)
print(f"    Test Accuracy (k=7): {knn.accuracy(X_te, y_te):.4f}")

# ---- 9-d  NAIVE BAYES (Gaussian)
print("\n  [9-d] Naive Bayes Classifier — Bayesian Statistics")

class GaussianNaiveBayes:
    def fit(self, X, y):
        self.classes  = np.unique(y)
        self.priors   = {c: (y == c).mean() for c in self.classes}
        self.means    = {c: X[y == c].mean(axis=0) for c in self.classes}
        self.stds     = {c: X[y == c].std(axis=0) + 1e-6 for c in self.classes}

    def _likelihood(self, X, c):
        mu, sigma = self.means[c], self.stds[c]
        return np.sum(
            -0.5 * ((X - mu) / sigma) ** 2 - np.log(sigma + 1e-9), axis=1)

    def predict(self, X):
        scores = {c: np.log(self.priors[c]) + self._likelihood(X, c)
                  for c in self.classes}
        return np.array([max(self.classes, key=lambda c: scores[c][i])
                         for i in range(len(X))])

    def accuracy(self, X, y):
        return (self.predict(X) == y).mean()

gnb = GaussianNaiveBayes()
gnb.fit(X_tr, y_tr)
print(f"    Class priors: {gnb.priors}")
print(f"    Test Accuracy: {gnb.accuracy(X_te, y_te):.4f}")

# ---- 9-e  DECISION TREE (Entropy / Information Gain)
print("\n  [9-e] Decision Tree Classifier")

class DecisionTree:
    def __init__(self, max_depth=5, min_samples=5):
        self.max_depth   = max_depth
        self.min_samples = min_samples
        self.tree        = None

    def _entropy(self, y):
        if len(y) == 0: return 0
        p = np.bincount(y, minlength=2) / len(y)
        return -np.sum(p * np.log2(p + 1e-9))

    def _best_split(self, X, y):
        best_ig, best_feat, best_thr = -1, None, None
        n = len(y)
        H = self._entropy(y)
        for feat in range(X.shape[1]):
            thresholds = np.percentile(X[:, feat], [25, 50, 75])
            for thr in thresholds:
                left  = y[X[:, feat] <= thr]
                right = y[X[:, feat] >  thr]
                if len(left) < self.min_samples or len(right) < self.min_samples:
                    continue
                ig = H - (len(left)/n * self._entropy(left)
                         + len(right)/n * self._entropy(right))
                if ig > best_ig:
                    best_ig, best_feat, best_thr = ig, feat, thr
        return best_feat, best_thr

    def _build(self, X, y, depth):
        if (depth == 0 or len(y) < self.min_samples
                       or len(np.unique(y)) == 1):
            return {'leaf': True, 'label': int(np.bincount(y).argmax())}
        feat, thr = self._best_split(X, y)
        if feat is None:
            return {'leaf': True, 'label': int(np.bincount(y).argmax())}
        mask  = X[:, feat] <= thr
        return {
            'leaf': False, 'feat': feat, 'thr': thr,
            'left':  self._build(X[mask],  y[mask],  depth - 1),
            'right': self._build(X[~mask], y[~mask], depth - 1),
        }

    def fit(self, X, y):
        self.tree = self._build(X, y, self.max_depth)

    def _predict_one(self, x, node):
        if node['leaf']:
            return node['label']
        if x[node['feat']] <= node['thr']:
            return self._predict_one(x, node['left'])
        return self._predict_one(x, node['right'])

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])

    def accuracy(self, X, y):
        return (self.predict(X) == y).mean()

dt = DecisionTree(max_depth=6)
dt.fit(X_tr, y_tr)
print(f"    Train Accuracy: {dt.accuracy(X_tr, y_tr):.4f}")
print(f"    Test  Accuracy: {dt.accuracy(X_te, y_te):.4f}")

# ============================================================================
#  PART 10 — UNSUPERVISED LEARNING
# ============================================================================
section_header("PART 10 — UNSUPERVISED LEARNING")

# ---- 10-a  K-Means Clustering
print("\n  [10-a] K-Means Clustering")

class KMeans:
    def __init__(self, k=3, max_iter=300, tol=1e-4):
        self.k = k; self.max_iter = max_iter; self.tol = tol

    def fit(self, X):
        idx = np.random.choice(len(X), self.k, replace=False)
        self.centroids = X[idx].copy()
        self.inertias  = []
        for _ in range(self.max_iter):
            labels = self._assign(X)
            new_c  = np.array([X[labels == c].mean(axis=0)
                                if (labels == c).any() else self.centroids[c]
                                for c in range(self.k)])
            self.inertias.append(self._inertia(X, labels))
            if np.linalg.norm(new_c - self.centroids) < self.tol:
                break
            self.centroids = new_c
        self.labels_ = labels

    def _assign(self, X):
        dists = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
        return np.argmin(dists, axis=1)

    def _inertia(self, X, labels):
        return sum(np.sum((X[labels == c] - self.centroids[c]) ** 2)
                   for c in range(self.k))

    def predict(self, X): return self._assign(X)

km = KMeans(k=3)
km.fit(X_norm)
print(f"    K=3 Clusters: {np.bincount(km.labels_)}")
print(f"    Final Inertia: {km.inertias[-1]:.2f}")

# Elbow Method
inertias = []
for k in range(1, 9):
    m = KMeans(k=k, max_iter=100)
    m.fit(X_norm)
    inertias.append(m.inertias[-1])

# ---- 10-b  Hierarchical Clustering (Agglomerative)
print("\n  [10-b] Agglomerative Hierarchical Clustering (Ward Linkage)")

def hierarchical_clustering(X, n_clusters=3):
    """Simple agglomerative clustering with complete linkage."""
    n = len(X)
    clusters = [{i} for i in range(n)]
    dists = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            dists[i, j] = dists[j, i] = np.linalg.norm(X[i] - X[j])

    while len(clusters) > n_clusters:
        min_d, mi, mj = np.inf, -1, -1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                cl_i = list(clusters[i])
                cl_j = list(clusters[j])
                d = max(dists[a, b] for a in cl_i for b in cl_j)
                if d < min_d:
                    min_d, mi, mj = d, i, j
        clusters[mi] = clusters[mi] | clusters[mj]
        clusters.pop(mj)
    return clusters

# Use a small sample for demo
hc_sample = X_norm[:50]
hc_clusters = hierarchical_clustering(hc_sample, n_clusters=3)
print(f"    Cluster sizes: {[len(c) for c in hc_clusters]}")

# ============================================================================
#  PART 11 — REINFORCEMENT LEARNING (Q-Learning)
# ============================================================================
section_header("PART 11 — REINFORCEMENT LEARNING")

print("\n  [11-a] Q-Learning — Patient Triage Policy")

# Environment: 5 states (severity levels 0–4), 3 actions (ward, ER, ICU)
# Reward: correct triage = +10, wrong = -5, neutral = -1

class TriageEnv:
    OPTIMAL = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2}   # state → optimal action
    REWARDS = {(s, a): (10 if a == TriageEnv.OPTIMAL[s] else -5)
               for s in range(5) for a in range(3)} if False else None

    def __init__(self):
        self.REWARDS = {(s, a): (10 if a == self.OPTIMAL[s] else -5)
                        for s in range(5) for a in range(3)}

    def step(self, state, action):
        reward     = self.REWARDS.get((state, action), -1)
        next_state = min(state + random.choice([-1, 0, 1]), 4)
        next_state = max(next_state, 0)
        done       = random.random() < 0.1
        return next_state, reward, done

def q_learning(env, n_episodes=2000, alpha=0.1, gamma=0.9,
               eps_start=1.0, eps_end=0.05, eps_decay=0.995):
    Q = np.zeros((5, 3))
    eps = eps_start
    rewards_per_ep = []
    for ep in range(n_episodes):
        state   = random.randint(0, 4)
        total_r = 0
        for _ in range(30):
            if random.random() < eps:
                action = random.randint(0, 2)
            else:
                action = int(np.argmax(Q[state]))
            ns, r, done = env.step(state, action)
            Q[state, action] += alpha * (r + gamma * np.max(Q[ns]) - Q[state, action])
            state    = ns
            total_r += r
            if done: break
        rewards_per_ep.append(total_r)
        eps = max(eps * eps_decay, eps_end)
    return Q, rewards_per_ep

env = TriageEnv()
Q_table, rl_rewards = q_learning(env)
print(f"\n  Q-Table (rows=severity, cols=action [ward,ER,ICU]):")
for s in range(5):
    best = int(np.argmax(Q_table[s]))
    acts = ['Ward', 'ER', 'ICU']
    print(f"    Severity {s}: {Q_table[s].round(2)}  → Optimal: {acts[best]}")

# ============================================================================
#  PART 12 — BIAS-VARIANCE, OVERFITTING, HYPERPARAMETER SEARCH
# ============================================================================
section_header("PART 12 — BIAS-VARIANCE & MODEL SELECTION")

print("\n  [12-a] Polynomial Regression — Overfitting / Underfitting Demo")

# Generate 1-D regression task: predict risk score from age only
age_norm  = X_norm[:, 0]
risk_cont = lr_model.predict(X_norm)   # use linear model predictions as targets

def poly_features(x, degree):
    return np.column_stack([x ** d for d in range(degree + 1)])

def poly_fit_eval(X_all, y_all, degree, frac_train=0.6):
    n     = len(X_all)
    idx   = np.random.permutation(n)
    t     = int(n * frac_train)
    Xtr   = X_all[idx[:t]]
    Xte   = X_all[idx[t:]]
    ytr   = y_all[idx[:t]]
    yte   = y_all[idx[t:]]

    Phi_tr = poly_features(Xtr, degree)
    Phi_te = poly_features(Xte, degree)
    w      = np.linalg.pinv(Phi_tr.T @ Phi_tr) @ Phi_tr.T @ ytr
    mse_tr = np.mean((Phi_tr @ w - ytr) ** 2)
    mse_te = np.mean((Phi_te @ w - yte) ** 2)
    return mse_tr, mse_te

degrees       = range(1, 12)
train_errors  = []
test_errors   = []
for d in degrees:
    tr, te = poly_fit_eval(age_norm, risk_cont, d)
    train_errors.append(tr)
    test_errors.append(te)

opt_d = int(np.argmin(test_errors)) + 1
print(f"    Best polynomial degree: {opt_d}  (test MSE={test_errors[opt_d-1]:.4f})")
print(f"    Degree 1  train/test MSE: {train_errors[0]:.4f} / {test_errors[0]:.4f}  ← Underfitting")
print(f"    Degree 10 train/test MSE: {train_errors[9]:.4f} / {test_errors[9]:.4f}  ← Overfitting")

# ---- 12-b  k-Fold Cross-Validation
print("\n  [12-b] k-Fold Cross-Validation")

def kfold_cv(X, y, k=5, C=1.0):
    n      = len(X)
    folds  = np.array_split(np.random.permutation(n), k)
    scores = []
    for i in range(k):
        val_idx   = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        Xtr, Xva  = X[train_idx], X[val_idx]
        ytr, yva  = y[train_idx], y[val_idx]
        w, b, _   = adam(Xtr, ytr.astype(float), lr=0.01 * C, n_epochs=200)
        pred      = (sigmoid(Xva @ w + b) >= 0.5).astype(int)
        scores.append((pred == yva).mean())
    return np.array(scores)

cv_scores = kfold_cv(X_norm, y, k=5)
print(f"    5-Fold CV Accuracies : {cv_scores.round(4)}")
print(f"    Mean ± Std           : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ---- 12-c  Bias-Variance Decomposition (Bootstrap)
print("\n  [12-c] Bias-Variance Decomposition (Bootstrap Estimate)")

def bias_variance_bootstrap(X_te, y_te, n_bootstrap=30):
    preds_all = []
    n_tr      = int(len(X_norm) * 0.7)
    for _ in range(n_bootstrap):
        idx   = np.random.choice(len(X_norm), n_tr, replace=True)
        Xb    = X_norm[idx];  yb = y[idx].astype(float)
        w, b, _ = adam(Xb, yb, lr=0.01, n_epochs=150)
        preds_all.append(sigmoid(X_te @ w + b))
    preds_all = np.array(preds_all)
    mean_pred = preds_all.mean(axis=0)
    bias_sq   = np.mean((mean_pred - y_te.astype(float)) ** 2)
    variance  = np.mean(preds_all.var(axis=0))
    noise     = 0.05   # estimated irreducible noise
    return bias_sq, variance, noise

bias_sq, variance, noise = bias_variance_bootstrap(X_te, y_te, n_bootstrap=20)
print(f"    Bias²    : {bias_sq:.4f}")
print(f"    Variance : {variance:.4f}")
print(f"    Noise    : {noise:.4f}")
print(f"    Total Err: {bias_sq + variance + noise:.4f}")

# ---- 12-d  Curse of Dimensionality
print("\n  [12-d] Curse of Dimensionality — KNN Distance Growth")

for dim in [2, 5, 10, 20, 50, 100]:
    data    = np.random.randn(500, dim)
    query   = np.random.randn(1, dim)
    dists   = np.linalg.norm(data - query, axis=1)
    nearest = dists.min()
    furthest = dists.max()
    ratio   = nearest / (furthest + 1e-9)
    print(f"    Dim={dim:3d}  Near={nearest:.3f}  Far={furthest:.3f}  "
          f"Ratio={ratio:.3f} {'← distances converge!' if ratio > 0.5 else ''}")

# ============================================================================
#  PART 13 — HYPERPARAMETER SEARCH (Grid + Random)
# ============================================================================
section_header("PART 13 — HYPERPARAMETER SEARCH & ESTIMATORS")

print("\n  [13-a] Grid Search for KNN Hyperparameter k")

best_k, best_acc = 1, 0.0
results_k = []
for k in [1, 3, 5, 7, 9, 11, 15, 21]:
    model = KNN(k=k)
    model.fit(X_tr, y_tr)
    acc = model.accuracy(X_va, y_va)
    results_k.append((k, acc))
    if acc > best_acc:
        best_k, best_acc = k, acc
    print(f"    k={k:2d}  Val Accuracy={acc:.4f}")
print(f"  → Best k={best_k}  Val Acc={best_acc:.4f}")

print("\n  [13-b] Random Search for Logistic Regression (lr, epochs)")
best_cfg, best_acc_rs = None, 0.0
for _ in range(10):
    lr_val  = 10 ** np.random.uniform(-3, -1)
    ep_val  = np.random.randint(100, 500)
    w, b, _ = adam(X_tr, y_tr.astype(float), lr=lr_val, n_epochs=ep_val)
    pred    = (sigmoid(X_va @ w + b) >= 0.5).astype(int)
    acc     = (pred == y_va).mean()
    if acc > best_acc_rs:
        best_acc_rs = acc
        best_cfg    = (lr_val, ep_val)

print(f"  → Best config: lr={best_cfg[0]:.5f}  epochs={best_cfg[1]}  "
      f"Val Acc={best_acc_rs:.4f}")


# ============================================================================
#  PART 14 — DATA REPRESENTATIONS & FEATURE LEARNING
# ============================================================================
section_header("PART 14 — DATA REPRESENTATIONS & FEATURE LEARNING")

# ---- 14-a  Feature Importance via Mutual Information
print("\n  [14-a] Feature Importance — Variance & Correlation")

feature_importance = []
for i, name in enumerate(feature_names):
    corr = abs(np.corrcoef(X_norm[:, i], y.astype(float))[0, 1])
    feature_importance.append((name, corr))
feature_importance.sort(key=lambda x: -x[1])
print(f"    {'Feature':<18} Correlation with Label")
for name, corr in feature_importance:
    bar = '█' * int(corr * 40)
    print(f"    {name:<18} {corr:.4f}  {bar}")

# ---- 14-b  Feature Engineering
print("\n  [14-b] Feature Engineering — Interaction Terms")
age_bp_interaction = X_norm[:, 0] * X_norm[:, 1]
X_engineered = np.hstack([X_norm, age_bp_interaction.reshape(-1, 1)])
X_tr_e, _, _, _, X_te_e, _ = split_data(X_engineered, y)
w_e, b_e, _ = adam(X_tr_e[:len(X_tr)], y_tr.astype(float),
                   lr=0.01, n_epochs=300)
acc_e = (sigmoid(X_te_e[:len(X_te)] @ w_e + b_e) >= 0.5).astype(int)
acc_e = (acc_e == y_te).mean()
print(f"    Test Acc with interaction feature: {acc_e:.4f}")
print(f"    Test Acc baseline:                 {log_reg.accuracy(X_te, y_te):.4f}")


# ============================================================================
#  PART 15 — FINAL SUMMARY
# ============================================================================
section_header("PART 15 — FINAL MODEL COMPARISON")

models = {
    'Linear Regression':   lr_model.r2(X_te, y_te),
    'Logistic Regression': log_reg.accuracy(X_te, y_te),
    'KNN (k=7)':           knn.accuracy(X_te, y_te),
    'Naive Bayes':         gnb.accuracy(X_te, y_te),
    'Decision Tree':       dt.accuracy(X_te, y_te),
}
print(f"\n  {'Model':<25} {'Metric':>12}")
print(f"  {'-'*40}")
for m, s in sorted(models.items(), key=lambda x: -x[1]):
    bar = '▓' * int(s * 30)
    print(f"  {m:<25} {s:>8.4f}  {bar}")


# ============================================================================
#  PART 16 — VISUALISATIONS
# ============================================================================
section_header("PART 16 — GENERATING VISUALISATIONS")

plt.style.use('seaborn-v0_8-darkgrid')
COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']

# ----  Figure 1: Data Overview
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle('IMRATS — Feature Distributions by Risk Class', fontsize=16, fontweight='bold')
for i, (ax, name) in enumerate(zip(axes.flat, feature_names)):
    ax.hist(X_raw[y == 0, i], bins=30, alpha=0.7, color=COLORS[0], label='Low Risk', density=True)
    ax.hist(X_raw[y == 1, i], bins=30, alpha=0.7, color=COLORS[2], label='High Risk', density=True)
    ax.set_title(name, fontweight='bold')
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig('outputs/01_feature_distributions.png', dpi=100)
plt.close()

# ----  Figure 2: Search Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Search Strategies', fontsize=14, fontweight='bold')
path_data = [
    ('BFS', bfs_path, COLORS[0]),
    ('DFS', dfs_path, COLORS[1]),
    ('UCS', ucs_path, COLORS[2]),
    ('Greedy', greedy_path, COLORS[3]),
    ('A*', astar_path, COLORS[4]),
]
for name, path, c in path_data:
    axes[0].plot(range(len(path)), [list(HOSPITAL_GRAPH.keys()).index(n) for n in path],
                 marker='o', label=f'{name} ({len(path)} steps)', color=c, linewidth=2)
axes[0].set_title('Path Comparison (node index vs step)', fontweight='bold')
axes[0].set_xlabel('Step')
axes[0].set_ylabel('Node Index')
axes[0].legend(fontsize=8)

scores_ls = [hc_score, sa_score, ga_score]
labels_ls = ['Hill Climbing', 'Simulated\nAnnealing', 'Genetic\nAlgorithm']
bars = axes[1].bar(labels_ls, scores_ls, color=COLORS[:3], edgecolor='white', linewidth=1.5)
axes[1].set_title('Local Search Comparison', fontweight='bold')
axes[1].set_ylabel('Best Schedule Score')
for bar, v in zip(bars, scores_ls):
    axes[1].text(bar.get_x() + bar.get_width()/2, v + 0.05, f'{v:.2f}',
                 ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/02_search_strategies.png', dpi=100)
plt.close()

# ----  Figure 3: Optimisation Convergence
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Optimisation & Probability', fontsize=14, fontweight='bold')
axes[0].plot(loss_bgd, label='Batch GD',  color=COLORS[0], linewidth=2)
axes[0].plot(loss_sgd, label='SGD',       color=COLORS[1], linewidth=2, alpha=0.8)
axes[0].plot(loss_adm, label='Adam',      color=COLORS[2], linewidth=2)
axes[0].set_title('Optimiser Convergence (Log-Loss)', fontweight='bold')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend()

# Gaussian distributions
x_grid = np.linspace(-4, 4, 300)
for i, name in enumerate(feature_names[:3]):
    mu  = X_norm[:, i].mean()
    std = X_norm[:, i].std()
    pdf = (1/(std * np.sqrt(2*np.pi))) * np.exp(-0.5 * ((x_grid - mu)/std)**2)
    axes[1].plot(x_grid, pdf, label=name, color=COLORS[i], linewidth=2)
axes[1].set_title('Gaussian PDFs of Normalised Features', fontweight='bold')
axes[1].set_xlabel('Value'); axes[1].set_ylabel('Density')
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig('outputs/03_optimisation.png', dpi=100)
plt.close()

# ----  Figure 4: PCA + Bias-Variance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PCA Projection & Bias-Variance Tradeoff', fontsize=14, fontweight='bold')
scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='RdYlBu',
                          alpha=0.6, edgecolors='k', linewidths=0.3)
axes[0].set_title(f'PCA 2D Projection '
                  f'({pca_explained[:2].sum()*100:.1f}% variance)', fontweight='bold')
axes[0].set_xlabel('PC1'); axes[0].set_ylabel('PC2')
plt.colorbar(scatter, ax=axes[0], label='Risk Class')

axes[1].plot(degrees, train_errors, 'o-', color=COLORS[0], label='Train Error', linewidth=2)
axes[1].plot(degrees, test_errors,  's-', color=COLORS[2], label='Test Error',  linewidth=2)
axes[1].axvline(opt_d, color='gray', linestyle='--', alpha=0.7, label=f'Optimal degree={opt_d}')
axes[1].set_title('Overfitting vs Underfitting', fontweight='bold')
axes[1].set_xlabel('Polynomial Degree'); axes[1].set_ylabel('MSE')
axes[1].legend()
plt.tight_layout()
plt.savefig('outputs/04_pca_bias_variance.png', dpi=100)
plt.close()

# ----  Figure 5: Clustering + RL
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Clustering & Reinforcement Learning', fontsize=14, fontweight='bold')
for c in range(3):
    mask = km.labels_ == c
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], alpha=0.5,
                    label=f'Cluster {c}', color=COLORS[c])
centers = X_norm[np.array([np.where(km.labels_ == c)[0][0] for c in range(3)])]
c_pca = centers @ pca_components
axes[0].scatter(c_pca[:, 0], c_pca[:, 1], c='black', marker='*', s=200, label='Centroids')
axes[0].set_title('K-Means Clustering (PCA space)', fontweight='bold')
axes[0].set_xlabel('PC1'); axes[0].set_ylabel('PC2')
axes[0].legend(fontsize=8)

window = 50
smooth_rl = [np.mean(rl_rewards[max(0, i-window):i+1]) for i in range(len(rl_rewards))]
axes[1].plot(rl_rewards, alpha=0.2, color=COLORS[0])
axes[1].plot(smooth_rl, color=COLORS[0], linewidth=2, label='Smoothed Reward')
axes[1].set_title('Q-Learning — Episode Rewards', fontweight='bold')
axes[1].set_xlabel('Episode'); axes[1].set_ylabel('Total Reward')
axes[1].legend()
plt.tight_layout()
plt.savefig('outputs/05_clustering_rl.png', dpi=100)
plt.close()

# ----  Figure 6: Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Model Comparison & Curse of Dimensionality', fontsize=14, fontweight='bold')
model_names = list(models.keys())
model_scores = list(models.values())
y_pos = range(len(model_names))
bars = axes[0].barh(y_pos, model_scores, color=COLORS[:len(models)], edgecolor='white')
axes[0].set_yticks(y_pos); axes[0].set_yticklabels(model_names)
axes[0].set_xlabel('Score (Test)')
axes[0].set_title('Model Performance Comparison', fontweight='bold')
for bar, v in zip(bars, model_scores):
    axes[0].text(v + 0.002, bar.get_y() + bar.get_height()/2,
                 f'{v:.4f}', va='center', fontsize=9)

dims_cod = [2, 5, 10, 20, 50, 100]
ratios   = []
for dim in dims_cod:
    data  = np.random.randn(500, dim)
    query = np.random.randn(1, dim)
    dists = np.linalg.norm(data - query, axis=1)
    ratios.append(dists.min() / dists.max())
axes[1].plot(dims_cod, ratios, 'o-', color=COLORS[2], linewidth=2, markersize=8)
axes[1].set_title('Curse of Dimensionality\n(nearest/furthest distance ratio)', fontweight='bold')
axes[1].set_xlabel('Dimensions'); axes[1].set_ylabel('Ratio (→1 = indistinguishable)')
axes[1].fill_between(dims_cod, ratios, alpha=0.2, color=COLORS[2])
plt.tight_layout()
plt.savefig('outputs/06_model_comparison.png', dpi=100)
plt.close()

print("\n  Visualisations saved to outputs/")

section_header("EXECUTION COMPLETE")
print("""
  All AI/ML topics demonstrated successfully:
  ✔ BFS, DFS, UCS, A*, Greedy Search
  ✔ Adversarial Search (Minimax + Alpha-Beta)
  ✔ Local Search (Hill Climbing, SA, Genetic Algorithm)
  ✔ Knowledge Representation (Prop. Logic, FOPL)
  ✔ Probability Theory (Axioms, Bayes, Distributions)
  ✔ Linear Algebra (PCA, SVD, Eigendecomposition)
  ✔ Convex Optimisation (Batch GD, SGD, Adam)
  ✔ Statistical Decision Theory (Loss, Thresholds)
  ✔ Supervised Learning (Linear Reg, Logistic Reg, KNN, NB, DT)
  ✔ Unsupervised Learning (K-Means, Hierarchical Clustering)
  ✔ Reinforcement Learning (Q-Learning)
  ✔ Bias-Variance Tradeoff
  ✔ Overfitting / Underfitting
  ✔ Hyperparameter Search (Grid, Random)
  ✔ k-Fold Cross-Validation
  ✔ Feature Learning & Engineering
  ✔ Curse of Dimensionality
  ✔ Bayesian Statistics
""")
