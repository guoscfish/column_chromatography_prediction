"""Verify actual retraining evidence; a frozen-checkpoint forward is insufficient.

Generation requires explicit scientific training authorization. This regression
reads only completed independent readonly fit snapshots declared by the external
manifest. It never trains, reveals labels, falls back to main, or calls a provider.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

import numpy as np
import pandas as pd
import pytest
import torch

pytestmark = pytest.mark.frozen_regression
ENVIRONMENT = 'QGEOGNN_TRAINING_EQUIVALENCE_MANIFEST'
SOURCE_COMMIT = 'b1a6ed7a7bdca05487eb13ddd7b62c8a70870b28'
SEEDS = (157, 887, 2357, 6101, 12203)
REQUIRED_CASES = (
    [("numerical", seed, 333, 0) for seed in SEEDS]
    + [("freecw", seed, 365, 0) for seed in SEEDS]
    + [("numerical", 157, 333, member) for member in (1, 2)]
    + [("scientist", 157, budget, 0) for budget in (333, 365, 397)]
)
# Immutable original checkpoint/history identities fixed before retraining.
HISTORICAL_IDENTITIES = {
    ('numerical', 157, 333, 0): ('87e92ccdabc1dd64ecf89a3061624450ce125906c4cbb988d7263b190991b1c0', '993b919837685573e12b7f19fa88406e0954a1cdfe69eb6fd7b7ed513124ec99'),
    ('freecw', 157, 365, 0): ('6852a404ce4f80591938bbc7f7d9037dbdf4ddb8ac1cb62982f7cdad386f8e95', '299413da43091a13e9f332aaf5b70cbdb605177697697e80d3d8be261b7cf34e'),
    ('numerical', 887, 333, 0): ('8a9c26efc0e8fd25420e56177f8becc8d12ddec204e564c6037fe58c12587059', '97cd6fc5f99c5f3638eb6019834c582cb5f1b3d86de4bd27358b318f8e0be59e'),
    ('freecw', 887, 365, 0): ('d44617ca9058428c2f3385bb1cdd5a4e81324d7e8a2fe28e2a143a184563a42d', 'e26a5a38e3c94db89c19f44d75a151ceac2e5cc356cc3351425e6f93da25181b'),
    ('numerical', 2357, 333, 0): ('ac34c895d573510f86f9aa1dd0b7b0c565dbf3fd80fa3763acab92c787de6731', '493b208e468c59c2d6e2facae3e6b1976383b782accf3832a2b9ae48e3729bca'),
    ('freecw', 2357, 365, 0): ('856c1a13ea6e67a5f77627882ee712540b0092fc89e7d0da6dc2f41fee3ac076', 'eb95bc8358b5634a8b15b19c4e9f62ac9d63ae980e48a97f1f5770e7a8c9def1'),
    ('numerical', 6101, 333, 0): ('bcfffa247c3d24c8c74993ddb66cb59741ae14b1e67e8ed9543a8d1af7c6c494', '89ee3dfd2fc417158596c4b67525d2ee8cb89a56af615bbbd4a0f8fc08665a3a'),
    ('freecw', 6101, 365, 0): ('4cd34bdc0eed0ce5a94be72f36987861be80a50a1f35e17ac5d09244582544b2', '3192dbe0be642b5731e1a08c6609a21a7f1999203bad861999c2fcc7d0302465'),
    ('numerical', 12203, 333, 0): ('114ba06d0fde3bce6c05f7ec2c642ed2b1c9b50a0a235c9bce06530d7bc9be5a', '51e38e924f313eab978c452a1fac9b38d9884ca3c8ee17d94d29de0075f01de3'),
    ('freecw', 12203, 365, 0): ('c4e817b214c35b7cc95beeefbe6f42e0d348be7d667c99d1537741b55ca58e60', 'd53b2a4be81447f5636eb2435eda1fce563371985a69d611c66fe1f517497ee5'),
    ('numerical', 157, 333, 1): ('1bc15eeca32757b8fb63ce0a4ce39bc36825164c09f61bd5ca47197594e85571', '9562319fcef4ee384acc28ee8175bcf2eaa4cc0e82179c4e12e1544b02424595'),
    ('numerical', 157, 333, 2): ('acdc7d0eba8f6df6b7cc61a04c5a3f1fb0e958a77704398a9c7830e96a974a04', 'fc8f496da2ba8ff6a2e708d7572bb178001590f703f9fccdb9528d58d7529b5c'),
    ('scientist', 157, 333, 0): ('87e92ccdabc1dd64ecf89a3061624450ce125906c4cbb988d7263b190991b1c0', '993b919837685573e12b7f19fa88406e0954a1cdfe69eb6fd7b7ed513124ec99'),
    ('scientist', 157, 365, 0): ('ecae96913244cf3df5a6234f6bea937cc1c788a0938976e8dddd008eb8f51dc9', 'bac8fa1a0043eeb7e1c354b266fa058b1ded338abc0f0e8f499880b09b82aeb7'),
    ('scientist', 157, 397, 0): ('b207a0ef561480ac37a4a8af74d7fd63822a155a7f870c793478530b10692cf0', 'bc02ca5c1c9ccd2fb2ab1c8b8f42c2094803e6d22f766aa4e6e546a14ed52b4c'),
}

AUDIT_FIELDS = ('initialization_seed', 'initialization_hash', 'train_ids_hash',
                'validation_ids_hash', 'train_rows', 'validation_rows',
                'best_epoch', 'epochs_run',
                'best_validation_combined_normalized_rmse', 'checkpoint_state_hash')


def external_file(path):
    path = Path(path)
    if not path.is_absolute() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('training snapshots require absolute paths without symlinks')
    if any((parent / '.git').exists() for parent in path.parents):
        raise ValueError('training regression cannot fall back to a Git worktree')
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o222:
        raise ValueError('training snapshots must be independent readonly regular files')
    return path


def resource(record):
    path = external_file(record['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
    return path


@pytest.fixture(scope='module')
def training_manifest():
    value = os.getenv(ENVIRONMENT)
    if not value:
        pytest.skip('BLOCKED_EXTERNAL_NOT_CONFIGURED: ' + ENVIRONMENT)
    manifest = json.loads(external_file(value).read_text())
    assert manifest['schema'] == 'actual_training_equivalence_v1'
    assert manifest['source_commit'] == SOURCE_COMMIT
    assert manifest['tolerance'] == {'rtol': 0, 'atol': 0}
    assert manifest['new_U_test_truth_values_read'] == 0
    assert manifest['provider_calls'] == 0
    repository = Path(__file__).resolve().parents[1]
    expected_paths = {str(p.relative_to(repository)) for p in (repository / 'src/qgeognn_al/predictor').glob('*.py')}
    expected_paths |= {'application/QGeoGNN.py', 'application/utils.py',
                      'src/qgeognn_al/al/evaluation/point.py', 'src/qgeognn_al/al/evaluation/curves.py'}
    assert set(manifest['scientific_source_sha256']) == expected_paths
    for relative, expected in manifest['scientific_source_sha256'].items():
        assert hashlib.sha256((repository / relative).read_bytes()).hexdigest() == expected, (
            'ACTUAL_TRAINING_EVIDENCE_SOURCE_CHANGED: rerun authorized regression', relative)
    assert len({(c['trajectory'], c['seed'], c['budget'], c['member'])
                for c in manifest['cases']}) == len(manifest['cases'])
    return manifest


@pytest.mark.parametrize('identity', REQUIRED_CASES,
                         ids=lambda v: f'{v[0]}-seed{v[1]}-L{v[2]}-member{v[3]}')
def test_actual_from_scratch_training_all_epochs_and_checkpoint_exact(training_manifest, identity):
    cases = [c for c in training_manifest['cases']
             if (c['trajectory'], c['seed'], c['budget'], c['member']) == identity]
    if not cases:
        pytest.skip('BLOCKED_ACTUAL_TRAINING_NOT_EXECUTED: ' + repr(identity))
    case = cases[0]
    assert case['training_executed'] is True
    assert case['status'] == 'PASS'
    files = {name: resource(record) for name, record in case['files'].items()}
    expected_checkpoint, expected_history = HISTORICAL_IDENTITIES[identity]
    assert case['files']['historic_checkpoint']['sha256'] == expected_checkpoint
    assert case['files']['historic_history']['sha256'] == expected_history
    original = json.loads(files['historic_audit'].read_text())
    actual = json.loads(files['new_audit'].read_text())
    for field in AUDIT_FIELDS:
        assert actual[field] == original[field], (identity, field)
    assert actual['train_rows'] == identity[2]
    assert actual['validation_rows'] == 416
    assert actual['epochs_run'] > actual['best_epoch'] > 0
    assert actual['test_labels_used_for_fit_or_checkpoint_selection'] == 0
    assert (hashlib.sha256(files['new_predictions'].read_bytes()).hexdigest()
            == actual['prediction_sha256'])
    if 'input_identity' in files:
        identity_audit = json.loads(files['input_identity'].read_text())
        assert identity_audit['status'] == 'PASS'
        assert identity_audit['reconstructed_contract_hash'] == actual['fit_contract_hash']
        assert len(identity_audit['ordered_train_ids']) == identity[2]
        assert len(identity_audit['ordered_validation_ids']) == 416
        assert len(identity_audit['epoch_order_sha256']) == actual['epochs_run']
    first = json.loads(files['started'].read_text())
    assert first['training_authorized'] is True
    assert first['fit_contract_hash'] == actual['fit_contract_hash']
    assert (hashlib.sha256(files['new_checkpoint'].read_bytes()).hexdigest()
            == actual['checkpoint_sha256'])
    assert (hashlib.sha256(files['historic_checkpoint'].read_bytes()).hexdigest()
            == original['checkpoint_sha256'])
    old_history = pd.read_csv(files['historic_history'], float_precision='round_trip')
    new_history = pd.read_csv(files['new_history'], float_precision='round_trip')
    pd.testing.assert_frame_equal(old_history, new_history, check_exact=True)
    assert new_history.epoch.tolist() == list(range(1, actual['epochs_run'] + 1))
    assert int(new_history.loc[new_history.validation_selection_score.idxmin(), 'epoch']) == actual['best_epoch']
    old = torch.load(files['historic_checkpoint'], map_location='cpu', weights_only=False)
    new = torch.load(files['new_checkpoint'], map_location='cpu', weights_only=False)
    assert list(old) == list(new)
    for key in old:
        if key != 'model_state_dict':
            assert old[key] == new[key], (identity, key)
    assert list(old['model_state_dict']) == list(new['model_state_dict'])
    for name, expected in old['model_state_dict'].items():
        observed = new['model_state_dict'][name]
        assert expected.dtype == observed.dtype
        assert expected.shape == observed.shape
        assert torch.equal(expected, observed), (identity, name)
    # Compare the actually saved validation predictions to a fresh original-
    # checkpoint forward; equal state dictionaries alone cannot validate CSV IO.
    from src.qgeognn_al.predictor.model import load_predictor_checkpoint
    from src.qgeognn_al.predictor.inference import predict_outputs
    inputs = training_manifest['validation_inputs'][str(identity[1])]
    metadata = pd.read_csv(resource(inputs['metadata']), usecols=['sample_id', 'canonical_index', 'role'])
    assert len(metadata) == 749 and set(metadata.role) == {'l0', 'validation'}
    validation = metadata.loc[metadata.role.eq('validation')].sort_values('canonical_index')
    assert len(validation) == 416
    atom, angle = torch.load(resource(inputs['graphs']), map_location='cpu', weights_only=False)
    assert all('y' in a and not bool(torch.count_nonzero(a.y)) and 'y' not in b for a, b in zip(atom, angle))
    val_atom, val_angle = [], []
    for local, canonical in enumerate(validation.canonical_index.astype(int)):
        a = atom[canonical].clone()
        del a.y
        a.canonical_position = torch.tensor(local)
        val_atom.append(a)
        val_angle.append(angle[canonical].clone())
    saved = pd.read_csv(files['new_predictions'], float_precision='round_trip')
    columns = [f'{target}_{quantile}' for target in ('V1', 'V2') for quantile in ('q10', 'q50', 'q90')]
    assert saved.columns.tolist() == ['sample_id'] + columns and not saved.sample_id.duplicated().any()
    saved = saved.set_index('sample_id').loc[validation.sample_id.astype(str), columns].to_numpy(dtype=np.float32)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        expected = predict_outputs(load_predictor_checkpoint(files['historic_checkpoint']), val_atom,
                                   val_angle, list(range(416)), 2048)
    finally:
        torch.set_num_threads(previous_threads)
    np.testing.assert_array_equal(saved, expected)


def test_original_and_migrated_first_step_rng_loss_gradient_and_adam_trace_exact(training_manifest):
    trace = json.loads(resource(training_manifest['first_step_trace']).read_text())
    assert trace['status'] == 'PASS' and trace['first_divergence'] is None
    assert trace['cpu_threads'] == 2 and trace['dtype'] == 'float32'
    assert trace['tolerance'] == {'rtol': 0, 'atol': 0}
    assert trace['original_function_ast_sha256'] == trace['candidate_function_ast_sha256']
    assert trace['original_trace'] == trace['candidate_trace']
    assert trace['first_epoch_historical_history_exact'] is True
    assert {event['event'] for event in trace['original_trace']} >= {
        'post_initialization', 'loader_pair', 'forward_begin', 'forward_end',
        'target_loss', 'adam_before', 'adam_after', 'training_end'}


def test_actually_retrained_k3_full_pool_forward_latent_and_hybrid32(training_manifest):
    """Execute new checkpoint inference/selection; identical weights alone is insufficient."""
    if 'trained_k3' not in training_manifest:
        pytest.skip('BLOCKED_ACTUAL_TRAINED_K3_SELECTION_NOT_EXECUTED')
    from src.qgeognn_al.al.representations import Authorization
    from src.qgeognn_al.al.representations.ensemble import FrozenEnsembleMember, infer_frozen_graph_ensemble
    from src.qgeognn_al.al.representations.latent import GraphRow
    from src.qgeognn_al.al.numerical_profiles import select_numerical_profile
    from src.qgeognn_al.infra.contracts import BaselineProvenance
    from src.qgeognn_al.infra.resources import SnapshotFile
    bundle = training_manifest['trained_k3']
    report = json.loads(resource(bundle['report']).read_text())
    assert report['status'] == 'PASS'
    assert report['training_executed_all_3_members'] is True
    assert report['actual_forward_executed_all_3_members'] is True
    assert report['actual_numerical_hybrid_selection_executed'] is True
    case = json.loads(resource(bundle['historical_case']).read_text())
    assert (case['seed'], case['budget'], case['round_index']) == (157, 333, 0)
    source_root = Path(bundle['source_root'])
    def source_file(record):
        return resource({'path': str(source_root / record['path']), 'sha256': record['sha256']})
    members = []
    for spec, trained in zip(case['members'], bundle['members']):
        assert spec['member'] == trained['member']
        path = resource(trained['resource'])
        values = {k: v for k, v in spec.items() if k != 'resource'}
        members.append(FrozenEnsembleMember(resource=SnapshotFile(path, trained['resource']['sha256'], path.parent), **values))
    first = members[0]
    authorization = Authorization(first.train_ids, first.candidate_ids)
    provenance = BaselineProvenance(case['source_code_commit'], first.dataset_hash,
        first.split_hash, first.resource.sha256, first.protocol_hash, 'authorized_snapshot')
    atom, angle = torch.load(source_file(case['graphs']), map_location='cpu', weights_only=False)
    assert len(atom) == len(angle) == 4163
    assert all('y' in a and not bool(torch.count_nonzero(a.y)) and 'y' not in b for a, b in zip(atom, angle))
    indices = []
    for role in ('labeled', 'candidates'):
        indices += np.load(source_file(case['graph_indices'][role]), allow_pickle=False).tolist()
    rows = []
    for identity, index in zip(authorization.train_ids + authorization.candidate_ids, indices):
        a = atom[index].clone()
        del a.y
        rows.append(GraphRow(identity, a, angle[index].clone()))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        ensemble, latent = infer_frozen_graph_ensemble(members, authorization=authorization, rows=rows, provenance=provenance)
        with np.load(source_file(case['inputs']), allow_pickle=False) as expected:
            np.testing.assert_array_equal(np.vstack([latent.train, latent.candidates]), expected['latent'])
            np.testing.assert_array_equal(ensemble.predictions.astype(np.float32), expected['ensemble_predictions'].astype(np.float32))
        result = select_numerical_profile(latent, profile='numerical_hybrid32', outer_seed=157,
            round_index=0, ensemble=ensemble, target_scales=case['target_scales'])
    finally:
        torch.set_num_threads(previous_threads)
    assert result.selected_ids == tuple(case['expected_selected_ids'])
    assert result.audit['uncertainty_ranking'] == case['expected_uncertainty_ranking']
    assert result.audit['shortlist_positions'] == case['expected_shortlist_positions']
