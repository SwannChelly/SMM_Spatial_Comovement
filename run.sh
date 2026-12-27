#!/bin/bash
#
# run.sh — three-step SMM, main specification (granular varieties, attraction-area
# comparative advantage T_a n^κ, cell-level Poisson on the number of suppliers, T profiled). Run from the parent
# directory of the repository, next to baseline_<industry>/.
#
#   ./run.sh aero
#   ./run.sh aero --n_tau=4                  # one α per distance segment instead of τ = d^α
#   ./run.sh aero --relax_n_lo=false         # impose the lower bound N^obs_s/R_d on N_s
#   ./run.sh aero --n_max=3000               # N_s ≤ 3000 (data bound N^obs_s/q_s dropped), 3000 draws
#   ./run.sh aero --inference_theta1=true    # also the fake-world inference at θ̂_1 (Step 2b)
#   ./run.sh both                            # auto, then aero once auto has finished
#
# The previous, multi-specification code is in old_version/.

set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <industry> [--n_coef=N] [--n_tau=N] [--n_rho_inf=N] [--relax_n_lo=true|false] [--n_max=N] [--regression=ppml|cloglog] [--inference_theta1=true|false]"
    echo "  industry    : aero, auto, car, or both (auto, then aero, one after the other)"
    echo "  --n_coef    : block-5 specification: 1 (ln d) or 4 (categories ]0,50], ]50,100], >100 km against the
                downstream ZE of the area: 3 coefficients; files beta_d_4.npy, ...) (default 4)"
    echo "  --n_tau     : trade costs: 1 (τ = d^α, the main spec) or n_coef (one α per distance segment) (default 1)"
    echo "  --n_rho_inf : UNUSED since inference moved to fake worlds (kept so old calls still parse)"
    echo "  --relax_n_lo: true drops the lower bound on the variety count (N_LO = 1 instead of"
    echo "                ceil(N_supplier_s / R_downstream)); outputs → ..._nlo1_pso/ (default true)"
    echo "  --n_max     : upper bound on N_s replacing the data bound N^obs_s/q_s, and draw count N_rho"
    echo "                (default 0: automatic, N^obs_s/(1 − f̂_s) clamped at 2000)"
    echo "  --regression: regression targeted by (alpha, kappa): ppml (number of suppliers, → ..._ppml_pso/)"
    echo "                or cloglog (presence of a supplier, robustness, → ..._pso/) (default ppml)"
    echo "  --inference_theta1: true also runs the inference from fake worlds at the Step-1 estimate (Step 2b);"
    echo "                Step 3 and the inference at the final estimate do not use it (default false)"
    exit 1
fi

INDUSTRY="$1"; shift
N_COEF="4"; N_TAU="1"; N_RHO_INF="10000"; RELAX_N_LO="true"; N_MAX="0"; REGRESSION="ppml"; INFERENCE_THETA1="false"
for arg in "$@"; do
    case "$arg" in
        --n_coef=*)     N_COEF="${arg#--n_coef=}" ;;
        --n_tau=*)      N_TAU="${arg#--n_tau=}" ;;
        --n_rho_inf=*)  N_RHO_INF="${arg#--n_rho_inf=}" ;;
        --relax_n_lo=*) RELAX_N_LO="${arg#--relax_n_lo=}" ;;
        --n_max=*)      N_MAX="${arg#--n_max=}" ;;
        --regression=*) REGRESSION="${arg#--regression=}" ;;
        --inference_theta1=*) INFERENCE_THETA1="${arg#--inference_theta1=}" ;;
        *) echo "Error: unknown argument '$arg'"; exit 1 ;;
    esac
done

case "$N_COEF" in 1|4) ;; *) echo "Error: --n_coef must be 1 or 4 (got $N_COEF)"; exit 1 ;; esac
if [ "$N_TAU" != "1" ] && [ "$N_TAU" != "$N_COEF" ]; then
    echo "Error: --n_tau must be 1 or equal to --n_coef (got $N_TAU)"; exit 1
fi
[[ "$N_RHO_INF" =~ ^[0-9]+$ ]] || { echo "Error: --n_rho_inf must be a positive integer"; exit 1; }
[[ "$N_MAX" =~ ^[0-9]+$ ]] || { echo "Error: --n_max must be a non-negative integer (0: automatic)"; exit 1; }
case "$REGRESSION" in ppml|cloglog) ;; *) echo "Error: --regression must be ppml or cloglog"; exit 1 ;; esac
case "$RELAX_N_LO" in true|false) ;; *) echo "Error: --relax_n_lo must be true or false"; exit 1 ;; esac

case "$INFERENCE_THETA1" in true) RUN_THETA1=1 ;; false) RUN_THETA1=0 ;; *) echo "Error: --inference_theta1 must be true or false"; exit 1 ;; esac

JULIA_SCRIPT="SMM_Spatial_Comovement/main.jl"
[ -f "$JULIA_SCRIPT" ] || { echo "Error: $JULIA_SCRIPT not found (run from the repository's parent directory)"; exit 1; }

# Prepares the output folder of one industry and prints the shell command that runs it,
# with every line of the Julia output time-stamped into <out>/logs.log.
industry_command() {
    local ind="$1"
    local out="reporting_${ind}_profiled_aa_gran_kappa"
    [ "$RELAX_N_LO" = "true" ] && out="${out}_nlo1"
    [ "$REGRESSION" = "ppml" ] && out="${out}_ppml"
    out="${out}_pso"
    [ -d "baseline_${ind}" ] || { echo "Error: baseline_${ind} not found" >&2; return 1; }
    mkdir -p "$out"
    echo "Prepared SMM: $ind (n_coef=$N_COEF, n_tau=$N_TAU, n_rho_inf=$N_RHO_INF, relax_n_lo=$RELAX_N_LO, n_max=$N_MAX, regression=$REGRESSION, inference_theta1=$INFERENCE_THETA1). Logs: $out/logs.log" >&2
    echo "echo \"[\$(date '+%Y-%m-%d %H:%M:%S')] Starting SMM: $ind\" >> '$out/logs.log'; N_MAX=$N_MAX INFERENCE_THETA1=$RUN_THETA1 julia $JULIA_SCRIPT $ind $N_COEF $N_TAU $N_RHO_INF $RELAX_N_LO $REGRESSION 2>&1 | while IFS= read -r line; do echo \"[\$(date '+%Y-%m-%d %H:%M:%S')] \$line\"; done >> '$out/logs.log'"
}

# "both" runs auto, then aero once auto has finished (whatever its outcome), in ONE
# background chain: closing the terminal does not stop it.
case "$INDUSTRY" in
    both) INDUSTRIES="auto aero" ;;
    *)    INDUSTRIES="$INDUSTRY" ;;
esac
CHAIN=""
for ind in $INDUSTRIES; do
    command_of_industry=$(industry_command "$ind")
    CHAIN="${CHAIN:+$CHAIN; }$command_of_industry"
done

echo "Stopping existing Julia processes..."
ps aux | grep '[j]ulia' | awk '{print $2}' | xargs kill -9 2>/dev/null || true
sleep 1

nohup bash -c "$CHAIN" > /dev/null 2>&1 &
echo "Running: $INDUSTRIES (in this order). PID: $!"
echo "Monitor: tail -f reporting_<industry>_*_pso/logs.log   Stop: kill $! && pkill -f 'julia.*main'"
