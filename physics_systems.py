import jax
import jax.numpy as jnp

class StochasticSystem:
    def __init__(self, dim, nominal_params, name):
        self.dim = dim
        self.nominal_params = nominal_params
        self.name = name

    def evaluate_score(self, X):
        raise NotImplementedError

    def get_config(self):
        """Returns (initial_g, rho, sigmoid_k, alpha)."""
        raise NotImplementedError

class OUSystem(StochasticSystem):
    def __init__(self, dim=20, steps=50):
        super().__init__(dim, jnp.zeros((steps, dim)), "OU")
        self.steps, self.dt, self.k_sys, self.sigma = steps, 0.1, 0.3, 0.2

    def evaluate_score(self, noise_eps):
        def step(x, eps):
            x_next = x - self.k_sys * x * self.dt + self.sigma * jnp.sqrt(self.dt) * eps
            return x_next, x_next
        _, trajectory = jax.lax.scan(step, jnp.zeros(self.dim), noise_eps)
        return jnp.linalg.norm(trajectory[-1])

    def get_config(self): return 0.2, 0.2, 5.0, 0.7

class L96System(StochasticSystem):
    def __init__(self, d=32, f=8.0, steps=100):
        self.f, self.dt, self.steps, self.sigma_nom = f, 0.05, steps, 0.5
        def deriv(x):
            im2, im1, ip1 = jnp.roll(x, 2), jnp.roll(x, 1), jnp.roll(x, -1)
            return (ip1 - im2) * im1 - x + f
        def rk4(x, h):
            k1 = deriv(x); k2 = deriv(x + 0.5*h*k1); k3 = deriv(x + 0.5*h*k2); k4 = deriv(x + h*k3)
            return x + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        x_start = f + jax.random.normal(jax.random.PRNGKey(42), (d,)) * 0.1
        self.x_nom = jax.lax.fori_loop(0, 400, lambda i, v: rk4(v, 0.05), x_start)
        super().__init__(d, self.x_nom, "L96")
        self.rk4_step = rk4

    def evaluate_score(self, x0):
        xf = jax.lax.fori_loop(0, self.steps, lambda i, v: self.rk4_step(v, self.dt), x0)
        return jnp.mean(xf**2)

    def get_config(self): return 10.0, 0.1, 2.0, 0.7

class GridSystem(StochasticSystem):
    def __init__(self, size=5):
        edges = []
        for r in range(size):
            for c in range(size-1): edges.append([r*size+c, r*size+c+1])
        for r in range(size-1):
            for c in range(size): edges.append([r*size+c, (r+1)*size+c])
        self.edges_idx = jnp.array(edges)
        super().__init__(len(self.edges_idx), jnp.ones(len(self.edges_idx)) * 0.55, "Grid")
        self.u_nom = jnp.ones(len(self.edges_idx))

    def evaluate_score(self, weights):
        dists = jnp.ones(25) * 1e6; dists = dists.at[0].set(0.0)
        def bf(i, d):
            u, v = self.edges_idx[:, 0], self.edges_idx[:, 1]
            return d.at[v].min(d[u] + weights).at[u].min(d[v] + weights)
        return jax.lax.fori_loop(0, 24, bf, dists)[-1]

    def get_config(self): return 4.0, 0.1, 1.2, 0.8
