"""Gate for the display of the truth test (`report_lib.load_truth_test`, `plot_truth_test`,
`truth_test.ipynb`). Reads files in the format of `truth_test.jl`; Julia is not run.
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


julia_lines = ["Using 4 processes\n", "  progress | observed network | 30/300 | 0.1 min\n",
               "  progress | observed network | 300/300 | 1.0 min\n",
               "  progress | simulated networks | 5/10 | 0.5 min\n", "Done.\n"]
with contextlib.redirect_stdout(io.StringIO()) as shown:
    report_lib.show_julia_progress(iter(julia_lines))
shown = shown.getvalue()
check("progress lines become one bar per stage, the other lines are printed",
      all(text in shown for text in ("Using 4 processes", "observed network: 100%", "simulated networks:  50%", "Done."))
      and "progress |" not in shown)

with tempfile.TemporaryDirectory() as base:
    folder = reporting_folder("test", base=base) / "step3" / "truth_test"
    try:
        report_lib.load_truth_test("test", base=base)
        check("a missing test names the script to run", False)
    except FileNotFoundError as error:
        check("a missing test names the script to run", "main_truth_test.jl" in str(error))
    os.makedirs(folder)
    parameters = ["alpha_1", "alpha_2", "alpha_3", "kappa"]
    rows = [("estimate", 0.0, 0.8)] + [(p, x, max(0.8 - abs(x) / 50, 0.001))
                                       for p in parameters for x in (-60.0, -30.0, 30.0, 60.0)]
    points = pd.DataFrame(rows, columns=["parameter", "deviation_pct", "p_value"])
    points.loc[points.index[-1], "p_value"] = np.nan
    points.to_csv(folder / "truth_test_points.csv", index=False)
    pd.DataFrame({"parameter": parameters, "estimate": 0.2, "lower_pct": -37.5, "upper_pct": 37.5,
                  "lower_status": "ok", "upper_status": "beyond_grid", "level": 0.05,
                  "p_at_estimate": [0.9, 0.8, 0.7, 0.6]}).to_csv(folder / "truth_test_intervals.csv", index=False)

    # The local share falls by one point per 10% deviation; equalising T removes five points at each candidate.
    pd.DataFrame([{"parameter": p, "deviation_pct": x, "p_value": p_value, "regime": regime, "buyer": buyer,
                   "outcome": outcome, "value": 0.2 - x / 1000 - 0.05 * (regime == "equal_T")}
                  for p, x, p_value in points.itertuples(index=False) for regime in ("estimate", "equal_T")
                  for buyer in ("average", "Toulouse", "Brest")
                  for outcome in ("amplification", "distance_km", "local_share_200km")]
                 ).to_csv(folder / "truth_test_outcomes.csv", index=False)

    truth_test = report_lib.load_truth_test("test", base=base)
    curve = report_lib.truth_test_curve(truth_test, "alpha_2")
    check("a curve has its own points and the shared estimate, in order",
          curve["deviation_pct"].tolist() == [-60, -30, 0, 30, 60])
    check("each curve has its own p-value at the estimate",
          report_lib.truth_test_curve(truth_test, "kappa").set_index("deviation_pct").loc[0, "p_value"] == 0.6)
    check("a candidate without a p-value is left out",
          len(report_lib.truth_test_curve(truth_test, "kappa")) == 4)

    average = report_lib.outcome_range_over_truths(truth_test).loc[("local_share_200km", "equal_T", "average")]
    check("the range covers the candidates that are not rejected, and only those",
          np.allclose(average[["value", "value_min", "value_max"]], [0.15, 0.12, 0.18]))
    check("the change is taken candidate by candidate",
          np.allclose(average[["change", "change_min", "change_max"]], -0.05))

    cells = json.load(open(os.path.join(ROOT, "truth_test.ipynb"), encoding="utf-8"))["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    source = source.replace('BASE = ".."', f"BASE = {base!r}")
    figures = ("p_values", "intervals", "outcome_curves", "amplification", "distance_km", "local_share_200km")


    def run_notebook(notebook_source):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            try:
                exec(compile(notebook_source, "truth_test.ipynb", "exec"), {})
            except AssertionError as error:
                print(error)
        return printed.getvalue()


    def saved_figures(industry):
        return sum((industry_folders[industry] / f"truth_test_{name}_{industry}.pdf").exists() for name in figures)


    industry_folders = {industry: reporting_folder(industry, base=base) / "step3" / "truth_test"
                        for industry in ("auto", "aero")}
    shutil.copytree(folder, industry_folders["auto"])
    printed = run_notebook(source)
    check("with one industry computed, the notebook plots it and names the other",
          saved_figures("auto") == 6 and "Aerospace left out" in printed)
    shutil.copytree(folder, industry_folders["aero"])
    printed = run_notebook(source)
    check("with both computed, six figures for each", saved_figures("aero") == 6 and "left out" not in printed)

    # A stand-in for Julia that prints its industry and fails on the first one.
    fake_julia = os.path.join(base, "julia")
    with open(fake_julia, "w") as script:
        script.write('#!/bin/sh\necho "computing $2"\n[ "$2" = aero ]\n')
    os.chmod(fake_julia, 0o755)
    os.environ["PATH"] = base + os.pathsep + os.environ["PATH"]
    printed = run_notebook(source.replace("RUN_JULIA = []", 'RUN_JULIA = ["auto", "aero"]'))
    check("both industries are launched in order, and a failure of the first is reported at the end",
          0 <= printed.find("computing auto") < printed.find("computing aero") < printed.find("stopped on ['auto']"))


print("ALL GATES PASS" if failures == 0 else f"{failures} GATE(S) FAILED")
sys.exit(failures > 0)
