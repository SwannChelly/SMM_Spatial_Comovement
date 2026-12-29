"""Gate for `step_comparison.ipynb` (mu_1 against mu_2).

Builds the synthetic run tree of `test_analysis_granular.py` and runs every code cell of
the notebook on it twice:
  1. as written: the planted Step-1 and Step-3 estimates differ, and the tables must
     report the gaps, the block-5 residuals and the criteria that the tree implies;
  2. with Step 3 overwritten by Step 1 (estimate, moments, diagnostics, fake worlds):
     the gaps must be exactly zero and the verdict CLOSE.
"""
import contextlib, io, json, os, shutil, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import test_analysis_granular as fixture                              # noqa: E402

NOTEBOOK = os.path.join(ROOT, "step_comparison.ipynb")


def run_notebook(base):
    cells = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert 'BASE = ".."' in source and 'INDUSTRY = "auto"' in source
    source = source.replace('BASE = ".."', f"BASE = {base!r}").replace('INDUSTRY = "auto"', 'INDUSTRY = "test"')
    source = source.replace('REGRESSION = "ppml"', 'REGRESSION = "cloglog"')
    namespace = {"display": lambda table: None}
    printed = io.StringIO()
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile(source, NOTEBOOK, "exec"), namespace)
    finally:
        os.chdir(cwd)
    return namespace, printed.getvalue()


base = tempfile.mkdtemp(prefix="step_comparison_")
try:
    with contextlib.redirect_stdout(io.StringIO()):
        fixture.build_synthetic_tree(base)
    run = os.path.join(base, "reporting_test_profiled_aa_gran_kappa_nlo1_pso")

    # 1. The planted tree: the tables are what the files imply.
    ns, out = run_notebook(base)
    S, R_D = fixture.S, fixture.R_D
    offset = 1 + S + R_D
    for step, folder in ((1, "step1"), (2, "step3")):
        params = np.load(f"{run}/{folder}/best_parameters_list.npy")[:, -1]
        column = "step_1" if step == 1 else "step_3"
        assert np.allclose(ns["estimates"].loc[["alpha[1]", "kappa"], column], params[offset:offset + 2])
    emp = ns["first_run"]["empirical_moments_full"]; mask = ns["first_run"]["moment_mask"]
    sim3 = np.load(f"{run}/step3/best_simulated_moments.npy")[:, -1]
    regression = np.repeat(np.arange(1, 7), ns["first_run"]["moment_block_sizes"]) == 5
    residual3 = (emp - sim3)[mask][regression]
    assert np.allclose(ns["regression_block"]["residual_step_3"], residual3)
    W = np.load(f"{run}/step2/W_world.npy")
    assert np.isclose(ns["criteria"].loc["Q_3 = block 5, W = Omega^-1", "at_mu_3"], residual3 @ W @ residual3)
    world_draws = np.load(f"{run}/step3/inference_world/world_inference_draws.npz")["params"]
    assert np.isclose(ns["gaps"].loc["kappa", "sd_worlds_step_3"], np.std(world_draws[:, 1], ddof=1))
    print("1 ok  estimates, block-5 residuals, Q_3 and fake-world sd match the run files")

    # 2. Step 3 equal to Step 1: no gap, verdict CLOSE.
    for name in ("best_parameters_list.npy", "best_simulated_moments.npy", "granular_diagnostics.npz"):
        shutil.copy(f"{run}/step1/{name}", f"{run}/step3/{name}")
    for name in ("world_inference_draws.npz", "world_inference_labels.txt"):
        shutil.copy(f"{run}/step2/inference_world/{name}", f"{run}/step3/inference_world/{name}")
    ns, out = run_notebook(base)
    assert (ns["estimates"]["gap"] == 0).all()
    assert ns["gaps"].loc[["alpha[1]", "kappa"], "close"].all()
    assert "CLOSE:" in out and "WARNING" not in out, out
    print("2 ok  with Step 3 = Step 1 every gap is zero and the verdict is CLOSE")
finally:
    shutil.rmtree(base, ignore_errors=True)
print("ALL STEP-COMPARISON GATES PASS")
