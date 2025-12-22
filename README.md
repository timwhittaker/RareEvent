# Rare Event Simulation

This repository provides a modular, JAX-based framework for estimating the probability of rare events in high-dimensional stochastic systems. 

---

## 1. Mathematical Foundations of Systems

We seek to estimate the probability $P(S(X) \geq \gamma)$ for a stochastic system with score function $S(X)$.

### System A: Ornstein-Uhlenbeck (OU) Process
A linear Stochastic Differential Equation (SDE) modeling mean-reverting behavior:
$$dx_t = -k x_t dt + \sigma dW_t$$
* **Rare Event**: The norm of the final state $\|x_T\|$ exceeds a threshold $\gamma$.
* **Distribution**: Multi-variate Gaussian $N(0, I)$ representing integrated noise.

### System B: Lorenz 96 (L96)
A chaotic dynamical system representing atmospheric variables:
$$\frac{dx_i}{dt} = (x_{i+1} - x_{i-2})x_{i-1} - x_i + F$$
* **Rare Event**: The mean energy at time $T$, $E = \frac{1}{D} \sum x_i^2$, exceeds $\gamma$.
* **Distribution**: Initial condition uncertainty $x_0 \sim N(\mu, \sigma^2 I)$.

### System C: Grid Shortest Path
A shortest-path problem on a 5x5 grid with stochastic edge weights:
* **Rare Event**: The shortest path distance $S$ from source to sink exceeds $\gamma$.
* **Distribution**: Independent Exponential distributions $Exp(v)$ for each edge.

---

## 2. Implemented Sampling Methods

The framework compares four primary variations of the Cross-Entropy method:

| Method | Approach | Core Logic |
| :--- | :--- | :--- |
| **Differentiable CE** | Gradient-based | Maximizes a soft sigmoid indicator $\sigma(k(S(X) - \gamma))$. |
| **Likelihood-Neural** | Score-based | Fits parameters to "elite" samples by maximizing log-likelihood. |
| **Pathwise-Neural** | Variance Min | Minimizes the second moment of the weighted indicator $\mathbb{E}_{q}[(W \cdot I)^2]$. |
| **Standard CE** | Analytic | Uses closed-form updates (e.g., sample mean) for the distribution parameters. |

---

## 3. Project Structure

* `physics_systems.py`: Contains the `StochasticSystem` interface and concrete physics implementations.
* `sampling_methods.py`: Contains the `CESolvers` class with the four optimization algorithms.
* `main.py`: The entry point for running benchmarks, generating tables, and plotting results.

---

## 4. Usage

To run the full suite of benchmarks and generate the comparison figures:

```bash
python main.py
