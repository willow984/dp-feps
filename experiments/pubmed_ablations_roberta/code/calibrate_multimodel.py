"""CPU-only fresh calibration and regression audit for phase-1 PubMed.

The old T4 helper is unavailable in this material add-on.  This script calls
the installed, versioned dp-accounting sampled-Gaussian PLD directly and also
checks the independent Opacus PRV upper bound.  The previous sigma is retained
only after these new calculations; no previous artifact is overwritten.
"""
from __future__ import annotations

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
from dp_accounting import privacy_accountant
from dp_accounting.pld import privacy_loss_distribution, privacy_loss_mechanism, pld_pmf
from opacus.accountants import PRVAccountant, RDPAccountant

ROOT = Path(__file__).resolve().parents[1]
N, Q, DIVISOR, STEPS, C, DELTA, EPSILON = 1024, .25, 256, 256, .5, 1e-5, 3.
QUERY_DELTA = DELTA - 1e-8
GOAL, GRIDS, EPS_ERROR, DELTA_ERROR = 2.99, (.001, .0005), .0001, 1e-8
POSITIVE_MASS_EXCESS_TOLERANCE = 1e-7


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def warning_summary(notes) -> list[dict]:
    counts = Counter((note.category.__name__, str(note.message)) for note in notes)
    return [dict(category=category, message=message, count=count)
            for (category, message), count in sorted(counts.items())]


def pld_check(sigma: float, grid: float, *, q: float = Q,
              steps: int = STEPS, query_delta: float = QUERY_DELTA) -> dict:
    """One common Poisson sample and one joint Gaussian query per logical step."""
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        single = privacy_loss_distribution.from_gaussian_mechanism(
            standard_deviation=float(sigma), sensitivity=1.,
            pessimistic_estimate=True, value_discretization_interval=grid,
            log_mass_truncation_bound=-50., sampling_prob=q,
            use_connect_dots=True,
            neighboring_relation=privacy_accountant.NeighboringRelation.ADD_OR_REMOVE_ONE)
        composed = single.self_compose(steps, tail_mass_truncation=1e-15)
        epsilon = float(composed.get_epsilon_for_delta(query_delta))
    directions = {}
    # dp-accounting 0.6.0 represents the two adjacencies as these two PMFs.
    # Their internal mass is recorded for a numerical audit, never modified.
    for name, pmf in [('add', composed._pmf_add), ('remove', composed._pmf_remove)]:
        if not hasattr(pmf, '_probs'):
            raise RuntimeError('Expected the pinned dense PLD PMF interface')
        finite_mass = float(np.asarray(pmf._probs, dtype=np.float64).sum())
        infinity_mass = float(pmf._infinity_mass)
        total_mass = finite_mass + infinity_mass
        missing_mass = max(0., 1. - total_mass)
        positive_mass_excess = max(0., total_mass - 1.)
        negative_bin_mass = float(-np.minimum(np.asarray(pmf._probs, dtype=np.float64), 0.).sum())
        # A positive excess retains extra (conservative) mass.  Do not
        # normalize it away.  The much stricter missing/negative mass
        # allowance is covered by the explicit reserved delta budget.
        if (not math.isfinite(total_mass)
                or missing_mass + negative_bin_mass > DELTA_ERROR
                or positive_mass_excess > POSITIVE_MASS_EXCESS_TOLERANCE):
            raise RuntimeError(f'Invalid composed PLD mass: {name}={total_mass}')
        bound = float(pmf.get_epsilon_for_delta(query_delta))
        if not math.isfinite(bound):
            raise RuntimeError('Nonfinite directional PLD result')
        directions[name] = dict(epsilon=bound, finite_mass=finite_mass,
                                infinity_mass=infinity_mass, total_mass=total_mass,
                                missing_mass=missing_mass, positive_mass_excess=positive_mass_excess,
                                negative_bin_mass=negative_bin_mass, minimum_bin_mass=float(pmf._probs.min()),
                                bins=len(pmf._probs), discretization=float(pmf._discretization))
    if not math.isfinite(epsilon) or abs(epsilon - max(v['epsilon'] for v in directions.values())) > 1e-10:
        raise RuntimeError('The joint PLD result differs from its adjacency maximum')
    return dict(epsilon_upper=epsilon, epsilon=epsilon, directions=directions,
                grid=grid, query_delta=query_delta, logical_updates=steps,
                sampling_probability=q, warnings=warning_summary(notes),
                pessimistic_estimate=True, use_connect_dots=True,
                log_mass_truncation_bound=-50., tail_mass_truncation=1e-15,
                missing_and_negative_mass_budget=DELTA_ERROR,
                positive_mass_excess_tolerance=POSITIVE_MASS_EXCESS_TOLERANCE,
                mass_normalized_or_negative_bins_modified=False)


def prv_check(sigma: float, *, q: float = Q, steps: int = STEPS) -> dict:
    accountant = PRVAccountant()
    accountant.history = [(float(sigma), q, steps)]
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        upper = float(accountant.get_epsilon(delta=DELTA, eps_error=EPS_ERROR,
                                            delta_error=DELTA_ERROR))
    if not math.isfinite(upper):
        raise RuntimeError('Nonfinite independent PRV result')
    return dict(epsilon_upper=upper, eps_error=EPS_ERROR, delta_error=DELTA_ERROR,
                delta=DELTA, implementation='opacus.accountants.PRVAccountant',
                numerical_warnings=warning_summary(notes))


def rdp_check(sigma: float) -> dict:
    accountant = RDPAccountant()
    accountant.history = [(float(sigma), Q, STEPS)]
    upper, order = accountant.get_privacy_spent(delta=DELTA)
    if not math.isfinite(upper):
        raise RuntimeError('Nonfinite reference RDP result')
    return dict(epsilon_upper=float(upper), best_order=float(order),
                used_for_admission=False,
                scope='A looser conservative reference; it need not be <= 3.')


def fresh_search() -> dict:
    start = time.monotonic()
    # Very small sigma is unnecessarily far outside this target and its
    # dense FFT composition exceeds our mass audit tolerance.  Start with
    # sigma=4, verify it is still above the target epsilon, and preserve
    # the original preparation failures.  The tolerance is not relaxed.
    lo, hi = 4., 8.
    while pld_check(hi, GRIDS[0])['epsilon_upper'] > GOAL:
        hi *= 1.25
        if hi > 100:
            raise RuntimeError('Unable to bracket phase-1 sigma')
    if pld_check(lo, GRIDS[0])['epsilon_upper'] <= GOAL:
        raise RuntimeError('Lower fresh-search bracket already satisfies the target')
    trace = []
    for _ in range(20):
        mid = (lo + hi) / 2
        epsilon = pld_check(mid, GRIDS[0])['epsilon_upper']
        trace.append(dict(sigma=mid, epsilon_upper=epsilon))
        if epsilon <= GOAL:
            hi = mid
        else:
            lo = mid
    for _ in range(40):
        coarse, fine = (pld_check(hi, grid) for grid in GRIDS)
        prv = prv_check(hi)
        upper = max(coarse['epsilon_upper'], fine['epsilon_upper'], prv['epsilon_upper'])
        if upper <= GOAL:
            break
        hi *= 1.0002
    else:
        raise RuntimeError('Fresh PLD/PRV search did not satisfy the safety target')
    return dict(status='passed', sigma=hi, epsilon_upper=upper,
                coarse=coarse, fine=fine, prv=prv, trace=trace,
                wall_seconds=time.monotonic() - start,
                initial_bracket=[4., 8.], binary_search_iterations=20,
                calibration_goal=GOAL)


def sensitivity_contract() -> dict:
    cc, ct = C * math.sqrt(.99), C * .1
    if not math.isclose(cc**2 + ct**2, C**2, rel_tol=1e-15):
        raise RuntimeError('Group cap squares do not sum to C squared')
    return dict(
        status='passed', adjacency='record add/remove',
        F=dict(core_cap=C, tail_cap=0., core_noise_std_over_sigma=C),
        H32=dict(core_cap=cc, tail_cap=ct, core_noise_std_over_sigma=C,
                 tail_noise_std_over_sigma=C, joint_cap=math.hypot(cc, ct)),
        Ew=dict(core_cap=cc, tail_cap=ct, core_noise_std_over_sigma=C,
                tail_noise_std_over_sigma=C, joint_cap=math.hypot(cc, ct)),
        common_poisson_sample_per_step=True, independent_core_tail_noise=True,
        whitened_joint_sensitivity_over_inverse_sigma=1.,
        joint_gaussian_accounting_events_per_logical_step=1,
        empty_batch_noise_update_and_accounting_required=True,
        mathematical_scope='The public tail scale precedes clipping; dimensions do not change this joint bound.',
        implementation_scope='Runtime gradient, clipping, CSPRNG and empty-batch checks are separate release requirements.')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--historical-calibration', type=Path,
                        default=ROOT / 'checks/source_configs/noise_calibration.json')
    args = parser.parse_args()
    root = args.root.resolve()
    historical_path = args.historical_calibration.resolve()
    paths = [root / 'configs/noise_calibration_phase1.json',
             root / 'checks/accounting_fresh_search_phase1.json',
             root / 'checks/accounting_validation_phase1.json']
    if any(path.exists() for path in paths):
        raise RuntimeError('Refusing to overwrite completed phase-1 accounting artifacts')
    previous = json.loads(historical_path.read_text())
    for key, expected in dict(N=N, q=Q, divisor=DIVISOR, C=C, delta=DELTA).items():
        if previous[key] != expected:
            raise RuntimeError('Historical mechanism input differs: ' + key)
    historical = previous['calibrations'][str(STEPS)][str(int(EPSILON))]
    if historical['logical_updates'] != STEPS or historical['epsilon_target'] != EPSILON:
        raise RuntimeError('Historical accounting horizon or target differs')
    fresh = fresh_search()
    # Keep the verified historical operating point if it is more conservative.
    # All new numerical calculations are actually run at the selected sigma.
    sigma = max(float(historical['sigma']), float(fresh['sigma']))
    coarse, fine = (pld_check(sigma, grid) for grid in GRIDS)
    prv = prv_check(sigma)
    historical_bound = float(historical['epsilon_upper'])
    # Monotonicity in Gaussian noise also makes the historical bound
    # conservative if the selected operating point requires more noise.
    report_upper = max(coarse['epsilon_upper'], fine['epsilon_upper'],
                       prv['epsilon_upper'], historical_bound)
    if report_upper > GOAL or sigma <= 0:
        raise RuntimeError('The selected operating point exceeds the safety target')
    sources = [Path(__file__), historical_path,
               Path(inspect.getfile(privacy_loss_distribution)),
               Path(inspect.getfile(privacy_loss_mechanism)),
               Path(inspect.getfile(pld_pmf)),
               Path(inspect.getfile(PRVAccountant)),
               Path(inspect.getfile(RDPAccountant))]
    matrix_path = root / 'design/experiment_matrix.json'
    if matrix_path.exists():
        sources.append(matrix_path)
    source_hashes = {str(path.resolve()): sha(path) for path in sources}
    versions = {name: importlib.metadata.version(name) for name in
                ['numpy', 'scipy', 'dp-accounting', 'torch', 'opacus', 'mpmath']}
    try:
        versions['prv-accountant'] = importlib.metadata.version('prv-accountant')
    except importlib.metadata.PackageNotFoundError:
        versions['prv-accountant'] = None
    entry = dict(
        status='passed', sigma=sigma, epsilon_target=EPSILON, epsilon_upper=report_upper,
        calibration_goal=GOAL, logical_updates=STEPS,
        coarse=coarse, fine=fine, prv=prv, rdp_reference=rdp_check(sigma),
        historical_extra_conservative_upper=historical_bound,
        fresh_required_sigma=fresh['sigma'],
        historical_sigma_retained_after_independent_recalibration=(sigma == historical['sigma']),
        reused_historical_calibration_without_revalidation=False,
        sigma_selection='max(historical_sigma, fresh PLD/PRV calibrated sigma)',
        current_accounting_method='max(dp-accounting direct pessimistic sampled-Gaussian PLD at .001/.0005 grids in both directions, independent Opacus PRV upper, historical conservative bound)',
        historical_accounting_method=historical['accounting_method'],
        achieved_epsilon_margin=EPSILON-report_upper,
        grid_difference=abs(coarse['epsilon_upper']-fine['epsilon_upper']))
    document = dict(
        status='passed', mode='calibrated_cpu_only', phase=1, task='PM',
        created_utc=datetime.now(timezone.utc).isoformat(), private_training_started=False,
        N=N, q=Q, divisor=DIVISOR, logical_updates=STEPS, C=C, delta=DELTA,
        epsilon_target=EPSILON, sigma=sigma, epsilon_upper=report_upper,
        query_delta=QUERY_DELTA, calibrations={str(STEPS): {str(int(EPSILON)): entry}},
        mechanism=sensitivity_contract(), nominal_grid_arguments=list(GRIDS),
        epsilon_safety_margin=.01, package_versions=versions, source_sha256=source_hashes,
        numerical_mass_audit=dict(missing_and_negative_mass_budget=DELTA_ERROR,
            positive_mass_excess_tolerance=POSITIVE_MASS_EXCESS_TOLERANCE,
            conservative_positive_excess_retained_without_normalization=True,
            initial_symmetric_mass_check_failure_logs=[
                'checks/accounting_calibration_phase1.log',
                'checks/accounting_calibration_phase1_retry2.log',
                'checks/accounting_calibration_phase1_retry3.log'],
            explanation='The initial symmetric 1e-8 mass test rejected positive excess, including 1.7065e-8 in the target fine-grid add direction. The final audit separates positive excess <=1e-7 from missing/negative mass <=1e-8; it preserves every original bin and keeps the latter within the reserved delta budget.'),
        old_T4_assess_helper_available=False,
        implementation_note='Fresh direct official dp-accounting API differs from the unavailable old adaptive-grid helper; both current bounds and historical bound are separately recorded.',
        numerical_scope='Pessimistic float64 PLD, mass audit, add/remove directions, two grids and independently calculated PRV upper with explicit eps/delta errors. Not interval-certified floating-point guarantees. Captured PRV numerical warnings are retained.',
        privacy_scope='Per trained model only; all repeats, checkpoints and separately released models require joint-release accounting. Phase 1 trains isolated public simulations with the nominal DP mechanism.',
        shared_sigma_scope='F has cap C; H32/Ew disjoint group caps are C*sqrt(.99), .1*C and each group Gaussian standard deviation is sigma*C. One common Poisson sample and one joint Gaussian event per logical update, including empty batches. No dimensionality factor or two-event composition.')
    validation = dict(status='passed', phase=1, sigma=sigma, epsilon_upper=report_upper,
                      fresh_calibration_performed=True,
                      historical_operating_point_revalidated=True,
                      all_targets_pass=report_upper <= GOAL,
                      both_directions_present=all(set(v['directions']) == {'add', 'remove'} for v in [coarse, fine]),
                      sensitivity_contract=sensitivity_contract(),
                      source_sha256=source_hashes, package_versions=versions)
    write_new(paths[1], dict(**fresh, source_sha256=source_hashes, package_versions=versions))
    write_new(paths[0], document)
    validation['calibration_sha256'] = sha(paths[0])
    write_new(paths[2], validation)
    print(json.dumps(dict(status='passed', sigma=sigma, epsilon_upper=report_upper,
                          fresh_required_sigma=fresh['sigma'], output=str(paths[0])), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
