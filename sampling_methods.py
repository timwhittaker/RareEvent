import jax; import jax.numpy as jnp; import optax; import numpy as np

class CESolvers:
    @staticmethod
    def calculate_re(ind, log_W, l, N):
        if l <= 1e-18 or jnp.isnan(l): return float('nan')
        W = jnp.exp(jnp.clip(log_W, -20, 20))
        return float(jnp.sqrt(jnp.maximum(0, jnp.sum((ind * W)**2) / N - l**2) / N) / l)

    @staticmethod
    def init_realnvp(key, dim):
        """
        Initializes Deep RealNVP parameters.
        Output layers (w4, b4) must be ZERO for Identity Start.
        """
        k1, k2, k3, k4 = jax.random.split(key, 4)
        WIDTH = 256
        
        def init_deep_mlp(k, in_d, out_d):
            ks = jax.random.split(k, 4)
            return {

                'w1': jax.random.normal(ks[0], (in_d, WIDTH)) * 0.01, 'b1': jnp.zeros(WIDTH),
                'w2': jax.random.normal(ks[1], (WIDTH, WIDTH)) * 0.01, 'b2': jnp.zeros(WIDTH),
                'w3': jax.random.normal(ks[2], (WIDTH, WIDTH)) * 0.01, 'b3': jnp.zeros(WIDTH),
                

                'w4': jnp.zeros((WIDTH, out_d)), 'b4': jnp.zeros(out_d)
            }
            
        return {
            'l1_s': init_deep_mlp(k1, dim, dim), 'l1_t': init_deep_mlp(k2, dim, dim),
            'l2_s': init_deep_mlp(k3, dim, dim), 'l2_t': init_deep_mlp(k4, dim, dim)
        }

    @staticmethod
    def apply_realnvp(p, eps):
        dim = eps.shape[0]
        mask = jnp.arange(dim) % 2 
        
        def deep_mlp(params, x):
            # 3-Layer Deep MLP with Tanh activations
            h = jax.nn.tanh(jnp.dot(x, params['w1']) + params['b1'])
            h = jax.nn.tanh(jnp.dot(h, params['w2']) + params['b2'])
            h = jax.nn.tanh(jnp.dot(h, params['w3']) + params['b3'])
            return jnp.dot(h, params['w4']) + params['b4']

        # Layer 1: Update Evens (mask=0) based on Odds (mask=1)
        x_masked = eps * mask
        s1 = deep_mlp(p['l1_s'], x_masked) * (1 - mask)
        t1 = deep_mlp(p['l1_t'], x_masked) * (1 - mask)
        z1 = x_masked + (1 - mask) * (eps * jnp.exp(s1) + t1)
        log_det1 = jnp.sum(s1)

        # Layer 2: Update Odds (mask=1) based on Evens (mask=0)
        z1_masked = z1 * (1 - mask)
        s2 = deep_mlp(p['l2_s'], z1_masked) * mask
        t2 = deep_mlp(p['l2_t'], z1_masked) * mask
        z2 = z1_masked + mask * (z1 * jnp.exp(s2) + t2)
        log_det2 = jnp.sum(s2)

        return z2, log_det1 + log_det2

    @staticmethod
    def _sample(system, key, n, p, is_neural=False, is_exp=False):
        f_dim = system.nominal_params.size
        eps = jax.random.normal(key, (n, f_dim))
        
        if is_neural:
            z, log_det = jax.vmap(lambda e: CESolvers.apply_realnvp(p, e))(eps)
            X_flat = system.nominal_params.flatten() + z
            log_w = 0.5 * jnp.sum(eps**2 - z**2, axis=1) + log_det
            
        elif is_exp:
            v = jax.nn.softplus(p) + 0.01
            X_flat = -v * jnp.log(jnp.maximum(jax.random.uniform(key, (n, f_dim)), 1e-10))
            log_w = jnp.sum(-jnp.log(1.0) - X_flat/1.0, 1) - jnp.sum(-jnp.log(v) - X_flat/v, 1)
        else:
            X_flat = p.flatten() + eps
            tilt = p.flatten() - system.nominal_params.flatten()
            log_w = jnp.sum(-tilt * eps - 0.5 * tilt**2, axis=1)

        X = X_flat.reshape((n,) + system.nominal_params.shape)
        return X, log_w

    @staticmethod
    def _chunked_est(system, key, p, n, is_neural=False, is_exp=False):
        S_list, LW_list, bs = [], [], 5000
        for i in range(0, n, bs):
            key, sk = jax.random.split(key); count = min(bs, n - i)
            X, lw = CESolvers._sample(system, sk, count, p, is_neural, is_exp)
            S_list.append(jax.vmap(system.evaluate_score)(X)); LW_list.append(lw)
        return jnp.concatenate(S_list), jnp.concatenate(LW_list)

    @staticmethod
    def run_neural_pathwise_ce(system, target_gamma, n_final, key):
        # Settings
        lr = 1e-8
        epochs = 300
        
        f_dim = system.nominal_params.size
        nn_p = CESolvers.init_realnvp(jax.random.split(key)[0], f_dim)
        opt = optax.adam(lr); state = opt.init(nn_p); curr_g, rho, sig_k, _ = system.get_config()
        
        for _ in range(15):
            key, sk = jax.random.split(key); X, _ = CESolvers._sample(system, sk, 500, nn_p, True, False)
            S = jax.vmap(system.evaluate_score)(X); curr_g = min(max(curr_g, float(jnp.sort(S)[int((1-rho)*500)])), target_gamma)
            
            @jax.jit
            def update(p, s, ku):
                def loss(params):
                    Xi, lwi = CESolvers._sample(system, ku, 128, params, True, False)
                    Si = jax.vmap(system.evaluate_score)(Xi)
                    var_loss = jnp.mean((jnp.exp(jnp.clip(lwi, -15, 15)) * jax.nn.sigmoid(sig_k * (Si - curr_g)))**2)
                    reg_loss = sum(jnp.sum(w**2) for k, w in jax.tree_util.tree_leaves_with_path(params) if 'w4' not in str(k))
                    return var_loss + 0.0001 * reg_loss
                grads = jax.grad(loss)(p); upd, ns = opt.update(grads, s, p)
                return optax.apply_updates(p, upd), ns
            
            for _ in range(epochs):
                key, sk = jax.random.split(key); nn_p, state = update(nn_p, state, sk)
            if curr_g >= target_gamma: break

        return CESolvers._chunked_est(system, key, nn_p, n_final, True, False)

    @staticmethod
    def run_diff_ce(system, target_gamma, n_final, key):
        p = system.nominal_params; opt = optax.adam(0.001); curr_g, rho, sig_k, _ = system.get_config(); is_exp = system.name == "Grid"
        for _ in range(20):
            key, sk = jax.random.split(key); X, _ = CESolvers._sample(system, sk, 500, p, False, is_exp)
            S = jax.vmap(system.evaluate_score)(X); curr_g = min(max(curr_g, float(jnp.sort(S)[int((1-rho)*500)])), target_gamma)
            state = opt.init(p)
            @jax.jit
            def update(pi, s, ku):
                Xi, _ = CESolvers._sample(system, ku, 128, pi, False, is_exp); Si = jax.vmap(system.evaluate_score)(Xi)
                loss = -jnp.mean(jax.nn.sigmoid(sig_k * (Si - curr_g))) + (0.01*jnp.sum((pi-system.nominal_params)**2) if not is_exp else 0.0)
                upd, ns = opt.update(jax.grad(lambda x: loss)(pi), s, pi); return optax.apply_updates(pi, upd), ns
            for _ in range(200): key, sk = jax.random.split(key); p, state = update(p, state, sk)
            if curr_g >= target_gamma: break
        return CESolvers._chunked_est(system, key, p, n_final, False, is_exp)

    @staticmethod
    def run_likelihood_ce(system, target_gamma, n_final, key):
        p = system.nominal_params; opt = optax.adam(0.001); _, rho, _, _ = system.get_config(); is_exp = system.name == "Grid"
        for _ in range(20):
            key, sk = jax.random.split(key); X, _ = CESolvers._sample(system, sk, 500, p, False, is_exp)
            S = jax.vmap(system.evaluate_score)(X); g_hat = min(float(jnp.sort(S)[int((1-rho)*500)]), target_gamma); elite = X[S >= g_hat]
            if len(elite) > 5:
                state = opt.init(p)
                for _ in range(200):
                    def lw_fn(pi): return -jnp.mean(CESolvers._sample(system, jax.random.PRNGKey(0), elite.shape[0], pi, False, is_exp)[1])
                    grads = jax.grad(lw_fn)(p); upd, state = opt.update(grads, state, p); p = optax.apply_updates(p, upd)
            if g_hat >= target_gamma: break
        return CESolvers._chunked_est(system, key, p, n_final, False, is_exp)

    @staticmethod
    def run_pathwise_ce(system, target_gamma, n_final, key):
        p = system.nominal_params; opt = optax.adam(0.001); curr_g, rho, sig_k, _ = system.get_config(); is_exp = system.name == "Grid"
        for _ in range(20):
            key, sk = jax.random.split(key); X, _ = CESolvers._sample(system, sk, 500, p, False, is_exp); S = jax.vmap(system.evaluate_score)(X)
            curr_g = min(max(curr_g, float(jnp.sort(S)[int((1-rho)*500)])), target_gamma)
            state = opt.init(p)
            @jax.jit
            def update(pi, s, ku):
                Xi, lw = CESolvers._sample(system, ku, 128, pi, False, is_exp); Si = jax.vmap(system.evaluate_score)(Xi)
                loss = jnp.mean((jnp.exp(jnp.clip(lw, -15, 15)) * jax.nn.sigmoid(sig_k * (Si - curr_g)))**2) + (0.01*jnp.sum((pi-system.nominal_params)**2) if not is_exp else 0.0)
                upd, ns = opt.update(jax.grad(lambda x: loss)(pi), s, pi); return optax.apply_updates(pi, upd), ns
            for _ in range(200): key, sk = jax.random.split(key); p, state = update(p, state, sk)
            if curr_g >= target_gamma: break
        return CESolvers._chunked_est(system, key, p, n_final, False, is_exp)

    @staticmethod
    def run_std_ce(system, target_gamma, n_final, key):
        p = system.nominal_params; _, rho, _, alpha = system.get_config(); is_exp = system.name == "Grid"
        for _ in range(20):
            key, sk = jax.random.split(key); X, lw = CESolvers._sample(system, sk, 500, p, False, is_exp); S = jax.vmap(system.evaluate_score)(X)
            g_hat = min(float(jnp.sort(S)[int((1-rho)*500)]), target_gamma)
            if jnp.sum(S >= g_hat) > 5:
                W = jnp.exp(jnp.clip(lw[S>=g_hat], -15, 15)); X_e = X[S>=g_hat]
                w_shape = (W.shape[0],) + (1,) * (X_e.ndim - 1)
                p = alpha * (jnp.sum(W.reshape(w_shape) * X_e, axis=0) / (jnp.sum(W) + 1e-10)) + (1-alpha) * p
            if g_hat >= target_gamma: break
        return CESolvers._chunked_est(system, key, p, n_final, False, is_exp)

    @staticmethod
    def run_ensemble(system, target_gamma, n_total, key):
        bs, hits = 10000, 0
        for _ in range(n_total // bs):
            key, sk = jax.random.split(key); X, _ = CESolvers._sample(system, sk, bs, system.nominal_params, False, system.name=="Grid")
            hits += jnp.sum(jax.vmap(system.evaluate_score)(X) >= target_gamma)
        l = float(hits) / n_total; return l, (np.sqrt(l*(1-l)/n_total)/l if l > 0 else float('nan'))
