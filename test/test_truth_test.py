"""Gate for the display of the truth test (`report_lib.load_truth_test`, `plot_truth_test`,
the truth-test cells of `model_report.ipynb`). Reads files in the format of `truth_test.jl`; Julia is not run.
"""
import contextlib, io, json, os, shutil, sys, tempfile
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
import report_lib                                                     # noqa: E402
from utils import reporting_folder                                    # noqa: E402
matplotlib.rcParams["text.usetex"] = False

failures = 0


def check(name, passed):
    global failures
    failures += not passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")


with tempfile.TemporaryDirectory() as base:
    folder = reporting_folder("test", base=base) / "step3" / "truth_test"
    check("a test not computed yet is returned as None", report_lib.load_truth_test("test", base=base) is None)
    os.makedirs(folder)
    estimates = {"alpha": 0.2, "kappa": 1.0}
    rows = [("estimate", 0.0, np.nan, 1.0)] + [(p, x, estimate * (1 + x / 100), max(1 - abs(x) / 50, 0.001))
                                               for p, estimate in estimates.items() for x in (-60.0, -30.0, 30.0, 60.0)]
    points = pd.DataFrame(rows, columns=["parameter", "deviation_pct", "value", "p_value"])
    points.loc[points.index[-1], "p_value"] = np.nan
    points.to_csv(folder / "truth_test_points.csv", index=False)
    pd.DataFrame([{"parameter": p, "estimate": estimate, "lower_pct": -47.5, "upper_pct": 47.5,
                   "lower": 0.525 * estimate, "upper": 1.475 * estimate,
                   "lower_status": "ok", "upper_status": "beyond_grid", "level": 0.05}
                  for p, estimate in estimates.items()]).to_csv(folder / "truth_test_intervals.csv", index=False)

    # The local share falls by one point per 10% deviation; equalising T removes five points at each candidate.
    pd.DataFrame([{"parameter": p, "deviation_pct": x, "p_value": p_value, "regime": regime, "buyer": buyer,
                   "outcome": outcome, "value": 0.2 - x / 1000 - 0.05 * (regime == "equal_T")}
                  for p, x, _, p_value in points.itertuples(index=False) for regime in ("estimate", "equal_T")
                  for buyer in ("average", "Toulouse", "Brest")
                  for outcome in ("amplification", "distance_km", "local_share_200km")]
                 ).to_csv(folder / "truth_test_outcomes.csv", index=False)

    truth_test = report_lib.load_truth_test("test", base=base)
    curve = report_lib.truth_test_curve(truth_test, "alpha")
    check("a curve has its own points and the shared estimate, in order",
          curve["deviation_pct"].tolist() == [-60, -30, 0, 30, 60] and curve["value"].iloc[2] == 0.2)
    check("a value without a p-value is left out", len(report_lib.truth_test_curve(truth_test, "kappa")) == 4)
    worlds = {"world_inference": {"labels": ["alpha[1]", "kappa"], "estimate": [0.2, 1.0],
                                  "params": np.column_stack([np.linspace(0.1, 0.3, 101), np.linspace(0.9, 1.1, 101)])}}
    table = report_lib.truth_interval_table(truth_test, worlds)
    check("the table sets the interval beside the Step-4 range",
          np.allclose(table.loc["alpha", ["lower", "upper", "worlds_lower", "worlds_upper"]].astype(float),
                      [0.105, 0.295, 0.105, 0.295]) and table["upper_beyond_grid"].all())

    average = report_lib.outcome_range_over_truths(truth_test).loc[("local_share_200km", "equal_T", "average")]
    check("the range covers the candidates that are not rejected, and only those",
          np.allclose(average[["value", "value_min", "value_max"]], [0.15, 0.12, 0.18]))
    check("the change is taken candidate by candidate",
          np.allclose(average[["change", "change_min", "change_max"]], -0.05))

    cells = json.load(open(os.path.join(ROOT, "model_report.ipynb"), encoding="utf-8"))["cells"]
    launch_cell, figure_cell = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
                                and ("RUN_JULIA" in "".join(cell["source"]) or "load_truth_test" in "".join(cell["source"]))]
    figures = ("p_values_alpha", "p_values_kappa", "outcome_curves", "amplification", "distance_km", "local_share_200km")

    def run_cell(source):
        namespace = {**vars(report_lib), "display": print, "out_folder": base,
                     "RUN_KWARGS": dict(base=base, relax_n_lo=True, regression="ppml", parts=("core", "inference")),
                     "load_granular_data": lambda industry, **kwargs: worlds,
                     "INDUSTRIES": [{"industry": "auto", "display_name": "Motor Vehicles"},
                                    {"industry": "aero", "display_name": "Aerospace"}]}
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            exec(compile(source, "model_report.ipynb", "exec"), namespace)
        return printed.getvalue()

    def saved_figures(industry):
        return sum(os.path.exists(os.path.join(base, f"truth_test_{name}_{industry}.pdf")) for name in figures)

    industry_folders = {industry: reporting_folder(industry, base=base) / "step3" / "truth_test"
                        for industry in ("auto", "aero")}
    shutil.copytree(folder, industry_folders["auto"])
    printed = run_cell(figure_cell)
    check("with one industry computed, the section plots it and names the other",
          saved_figures("auto") == len(figures) and "Aerospace: test not computed" in printed)
    shutil.copytree(folder, industry_folders["aero"])
    printed = run_cell(figure_cell)
    check("with both computed, every figure for each", saved_figures("aero") == len(figures) and "not computed" not in printed)
    check("by default the launch cell runs nothing", run_cell(launch_cell) == "")

    # A stand-in for Julia that prints its industry and fails on the first one.
    fake_julia = os.path.join(base, "julia")
    with open(fake_julia, "w") as script:
        script.write('#!/bin/sh\necho "computing $2"\n[ "$2" = aero ]\n')
    os.chmod(fake_julia, 0o755)
    os.environ["PATH"] = base + os.pathsep + os.environ["PATH"]
    printed = run_cell(launch_cell.replace("RUN_JULIA = []", 'RUN_JULIA = ["auto", "aero"]'))
    check("both industries are launched in order, and a failure of the first is reported at the end",
          0 <= printed.find("computing auto") < printed.find("computing aero") < printed.find("stopped on auto"))


print("ALL GATES PASS" if failures == 0 else f"{failures} GATE(S) FAILED")
sys.exit(failures > 0)
