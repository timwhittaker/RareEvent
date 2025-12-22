import jax; import jax.numpy as jnp; import numpy as np; import matplotlib.pyplot as plt
from physics_systems import OUSystem, L96System, GridSystem; from sampling_methods import CESolvers

def run_bench(system, targets, dense_grid, name, n_final):
    methods = ['diff', 'lik', 'path', 'std', 'n_path']; results = {m:{'l':[],'re':[]} for m in methods+['ens']}
    data = {m:{} for m in methods}; key = jax.random.PRNGKey(1234)
    print(f"\n{name} Benchmark\n{'Gam':<5} | {'Diff':<9} (RE) | {'Lik':<9} (RE) | {'Path':<9} (RE) | {'Std':<9} (RE) | {'N-Path':<9} (RE) | {'Ens':<9} (RE)\n" + "-"*130)
    for g in targets:
        key, *s = jax.random.split(key, 7)
        res_list = [CESolvers.run_diff_ce(system, g, n_final, s[0]), CESolvers.run_likelihood_ce(system, g, n_final, s[1]),
                    CESolvers.run_pathwise_ce(system, g, n_final, s[2]), CESolvers.run_std_ce(system, g, n_final, s[3]),
                    CESolvers.run_neural_pathwise_ce(system, g, n_final, s[4])]
        el, er = CESolvers.run_ensemble(system, g, 10**6, s[5]); results['ens']['l'].append(el); results['ens']['re'].append(er)
        row = f"{g:<5.1f} | "
        for m, (S, lw) in zip(methods, res_list):
            data[m][g] = (S, lw); W = jnp.exp(jnp.clip(lw, -20, 20))
            l = float(jnp.sum((S>=g)*W)/n_final); re = CESolvers.calculate_re(S>=g, lw, l, n_final)
            results[m]['l'].append(l); results[m]['re'].append(re); row += f"{l:<9.2e} ({re:.1%}) | "
        print(row + f"{el:<9.2e} ({er:.1%})")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    colors = {'diff':'r','lik':'b','path':'m','std':'g','n_path':'c'}
    for m in methods:
        l_c = []; re_c = []
        for ge in dense_grid:
            target = min([t for t in targets if t>=ge] or [max(targets)])
            S, lw = data[m][target]; W = jnp.exp(jnp.clip(lw, -20, 20))
            l = float(jnp.sum((S>=ge)*W)/n_final); l_c.append(l)
            re_c.append(CESolvers.calculate_re(S>=ge, lw, l, n_final))
        ax1.plot(dense_grid, l_c, color=colors[m], alpha=0.5); ax1.scatter(targets, results[m]['l'], color=colors[m], label=m.upper())
        ax2.plot(dense_grid, re_c, color=colors[m], alpha=0.5); ax2.scatter(targets, results[m]['re'], color=colors[m])
    ax1.plot(targets, results['ens']['l'], 'k-x', label='ENS'); ax1.set_yscale('log'); ax1.set_ylabel("P(S >= gamma)"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.set_yscale('log'); ax2.set_ylabel("Relative Error"); ax2.set_xlabel("gamma"); plt.suptitle(f"Benchmark: {name}"); plt.tight_layout()
    plt.savefig(f"{name.lower().replace(' ', '_')}_benchmark.png")

if __name__ == "__main__":
    # Parameters matching your uploaded main.py exactly
    run_bench(OUSystem(), [0.6, 1.0, 1.2, 1.3, 1.4, 1.6, 1.8, 1.9, 2.0], np.linspace(0.4, 2.0, 150), "OU", 100000)
    run_bench(L96System(), [15.0, 17.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0], np.linspace(12.0, 26.0, 100), "L96", 5000)
    run_bench(GridSystem(), [8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5], np.linspace(4.0, 14.0, 150), "Grid", 10000)
