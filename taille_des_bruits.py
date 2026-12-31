# Taille du bruit de simulation et du bruit granulaire sur les coefficients de la regression.
# Rien n'est recalcule : tout est lu dans les sorties de Step 2 et Step 4.
import os
import numpy as np
import pandas as pd
from utils import reporting_folder


def noise_sizes(run_folder):
    sensitivity = os.path.join(run_folder, "step3", "sensitivity")
    labels = open(os.path.join(sensitivity, "jacobian_moment_labels.txt")).read().splitlines()
    regression = [i for i, label in enumerate(labels) if label.startswith("beta_")]
    # Memes parametres (theta_2), K jeux de tirages independants : bruit de simulation seul.
    simulated_moments = np.load(os.path.join(sensitivity, "jacobian.npz"))["m_base_draws"][:, regression]
    # Un reseau par monde : bruit granulaire (beta_world) ; ecart avec le modele recalibre (e).
    worlds = np.load(os.path.join(run_folder, "step2", "world_residuals.npz"))
    table = pd.DataFrame({
        "sd_simulation": simulated_moments.std(axis=0, ddof=1),
        "sd_granular": worlds["beta_world"].std(axis=0, ddof=1),
        "sd_gap": worlds["e"].std(axis=0, ddof=1),
    }, index=[labels[i] for i in regression])
    table["simulation_share_of_gap_variance"] = (table["sd_simulation"] / table["sd_gap"]) ** 2
    table.attrs["n_draw_sets"] = len(simulated_moments)
    return table


if __name__ == "__main__":
    for industry in ["auto", "aero"]:
        table = noise_sizes(reporting_folder(industry, base=".."))
        print(industry, "| jeux de tirages :", table.attrs["n_draw_sets"])
        print(table.round(4).to_string(), "\n")
