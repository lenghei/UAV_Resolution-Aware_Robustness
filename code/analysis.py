"""Grouped measured-data analysis primitives; no detector training."""
import numpy as np


def grouped_split(groups, seed=42, test_fraction=.2):
    unique = sorted(set(groups))
    if len(unique) < 3 or not 0 < test_fraction < 1:
        raise ValueError('At least three groups and a proper holdout fraction required')
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    test = set(unique[:max(1, round(len(unique)*test_fraction))])
    mask = np.array([g in test for g in groups])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def paired_group_bootstrap(groups, metric_difference, repeats=2000, seed=42):
    """Callback rebuilds BOTH condition metrics for repeated image indices.

    For AP it must recompute dataset AP, not average image AP. Input rows are
    image identities, not condition rows or independent object instances.
    """
    if repeats < 2:
        raise ValueError('At least two replicates required')
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError('At least two independent groups required')
    members = {g: np.flatnonzero(np.array(groups) == g) for g in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        ids = np.concatenate([members[g] for g in rng.choice(unique, len(unique), replace=True)])
        values.append(float(metric_difference(ids)))
    if not np.isfinite(values).all():
        raise ValueError('Undefined bootstrap metrics must be handled explicitly')
    return {'percentile_95': np.quantile(values,[.025,.975]).tolist(), 'replicates': values}


def fit_surrogate(rows, features, seed=42):
    """Fixed ridge baseline with train-only normalization and grouped holdout.

    Caller supplies continuous targets from verified measured image/group
    aggregates. This is not a conditional dataset AP estimator or a deployment
    router. Hyperparameter selection and calibration require nested validation.
    """
    if not rows or any(r.get('status') != 'measured' or not r.get('evidence_sha256') for r in rows):
        raise ValueError('Measured rows and evidence hashes required')
    train, test = grouped_split([r['group_id'] for r in rows], seed)
    x = np.asarray([[r[f] for f in features] for r in rows],dtype=float)
    y = np.asarray([r['target'] for r in rows],dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite observations required')
    mean, scale = x[train].mean(0), x[train].std(0)
    scale[scale == 0] = 1
    z = np.column_stack([np.ones(len(x)), (x-mean)/scale])
    penalty = np.eye(z.shape[1]); penalty[0,0] = 0
    coef = np.linalg.solve(z[train].T@z[train]+penalty,z[train].T@y[train])
    predicted = z[test]@coef
    return {'holdout_mae':float(np.mean(abs(predicted-y[test]))),
            'constant_baseline_mae':float(np.mean(abs(y[train].mean()-y[test]))),
            'train_groups':sorted(set(rows[i]['group_id'] for i in train)),
            'test_groups':sorted(set(rows[i]['group_id'] for i in test)),
            'coefficients':coef.tolist(), 'normalization_mean':mean.tolist(),
            'normalization_scale':scale.tolist()}


def boundary_state(accuracy_ci, latency_ci, memory_bytes, min_accuracy, max_latency, max_memory):
    if accuracy_ci[0] > accuracy_ci[1] or latency_ci[0] > latency_ci[1]:
        raise ValueError('Confidence bounds reversed')
    if memory_bytes > max_memory or accuracy_ci[1] < min_accuracy or latency_ci[0] > max_latency:
        return 'supported_fail'
    if accuracy_ci[0] >= min_accuracy and latency_ci[1] <= max_latency:
        return 'supported_pass'
    return 'uncertain'
