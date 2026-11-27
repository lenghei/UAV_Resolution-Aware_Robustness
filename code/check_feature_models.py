"""Validate actual UVL models with the installed FlamaPy SAT backend."""
import hashlib
import importlib.metadata as metadata
import itertools
import json
from pathlib import Path
from flamapy.metamodels.fm_metamodel.transformations.uvl_reader import UVLReader
from flamapy.metamodels.pysat_metamodel.transformations.fm_to_pysat import FmToPysat
from flamapy.metamodels.pysat_metamodel.operations.pysat_configurations import PySATConfigurations
from flamapy.metamodels.pysat_metamodel.operations.pysat_configurations_number import PySATConfigurationsNumber
from flamapy.metamodels.pysat_metamodel.operations.pysat_satisfiable import PySATSatisfiable
from flamapy.metamodels.pysat_metamodel.operations.pysat_twise_sampling import PySATTWiseSampling


def pair_targets(configurations, features):
    targets = set()
    for c in configurations:
        selected = {str(k) for k, v in c.elements.items() if v}
        for a, b in itertools.combinations(features, 2):
            targets.add((a, a in selected, b, b in selected))
    return targets


def main():
    result = {'versions': {n: metadata.version(n) for n in ['flamapy-fw', 'flamapy-fm', 'flamapy-sat']}, 'models': {}}
    base = Path(__file__).resolve().parent / 'feature_models'
    # Rebuild the expected joint tree text and verify the committed copy cannot drift.
    parts = []
    constraints = []
    for name in ['fm_env', 'fm_det']:
        text = (base / (name + '.uvl')).read_text(encoding='utf-8')
        tree, _, rules = text.partition('\nconstraints\n')
        body = tree.split('features\n', 1)[1].strip('\n')
        parts.extend('\t\t' + line for line in body.splitlines() if line.strip())
        constraints.extend(line for line in rules.splitlines() if line.strip())
    joint = 'features\n\tUAVRes\n\t\tmandatory\n' + '\n'.join(parts) + '\n\nconstraints\n' + '\n'.join(constraints) + '\n'
    assert (base / 'fm_joint.uvl').read_text(encoding='utf-8') == joint, 'Joint model is stale'
    for name, expected in [('fm_env', 9), ('fm_det', 13), ('fm_joint', 117)]:
        path = Path(__file__).resolve().parent / 'feature_models' / (name + '.uvl')
        fm = UVLReader(str(path)).transform()
        sat = FmToPysat(fm).transform()
        assert PySATSatisfiable().execute(sat).get_result()
        all_configs = PySATConfigurations().execute(sat).get_result()
        count = PySATConfigurationsNumber().execute(sat).get_result()
        assert count == len(all_configs) == expected
        sample = PySATTWiseSampling(2).execute(sat).get_result()
        features = sorted(f.name for f in fm.get_features())
        legal = pair_targets(all_configs, features)
        covered = pair_targets(sample, features)
        assert legal == covered
        valid = {frozenset(str(k) for k,v in c.elements.items() if v) for c in all_configs}
        assert all(frozenset(str(k) for k,v in c.elements.items() if v) in valid for c in sample)
        result['models'][name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'satisfiable': True,
                                  'valid_count': count, 'pairwise_samples': len(sample),
                                  'signed_pair_targets': len(legal), 'coverage': 1.0,
                                  'valid_configurations': [sorted(str(k) for k,v in c.elements.items() if v) for c in all_configs],
                                  'sample': [sorted(str(k) for k,v in c.elements.items() if v) for c in sample]}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
