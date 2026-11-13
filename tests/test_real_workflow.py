"""Readonly regression of actual three-fit, two-batch Row AL execution.

The producer must run the sole RoundWorkflow with separately authorized historical
labels/training. This consumer only checks frozen receipts and forwards the newly
trained weights on the 416 already approved validation rows. It cannot train,
reveal another label, call a provider, or borrow live main resources.
"""
from __future__ import annotations
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat

import pytest

pytestmark = pytest.mark.frozen_regression
ENVIRONMENT = 'QGEOGNN_END_TO_END_MANIFEST'
SOURCE_COMMIT = 'b1a6ed7a7bdca05487eb13ddd7b62c8a70870b28'
PROFILE = 'cw16_llm16_scientist_v2'
BUDGETS = [333, 365, 397]
BUNDLE_SHA256 = '88acf5925945f59c5938391c864ffb3c43aea73a6d5da6e51dbb05c205aa1c11'
FEEDBACK_SHA256 = ['c7bad773bbb54e788d20b8feefe19d8c5d932b910a733dd997625130aec00193',
                   '43ae60748d949aeb6364333d01ec644de7202c9178e4bceb8171f88b2847e8b6']
VALIDATION_SHA256 = '285e609b6f265d7b1eb298087cce14d35222910e8a99476fb6e1d1d8a6307b85'
GRAPHS_SHA256 = '29c2d4c5d9b4b0165c7ef5d400c0d7a5ae53795e10aea67318f68705ec9d9239'
HISTORIC_CHECKPOINT_SHA256 = ['87e92ccdabc1dd64ecf89a3061624450ce125906c4cbb988d7263b190991b1c0',
    'ecae96913244cf3df5a6234f6bea937cc1c788a0938976e8dddd008eb8f51dc9',
    'b207a0ef561480ac37a4a8af74d7fd63822a155a7f870c793478530b10692cf0']


def external_file(path):
    path = Path(path)
    if not path.is_absolute() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('end-to-end snapshots require absolute paths without symlinks')
    if any((p / '.git').exists() for p in path.parents):
        raise ValueError('end-to-end regression cannot fall back to a Git worktree')
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o222:
        raise ValueError('end-to-end snapshots must be independent readonly regular files')
    return path


def resource(record):
    path = external_file(record['path'])
    assert re.fullmatch('[0-9a-f]{64}', record['sha256'])
    before = path.stat()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
    after = path.stat()
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_nlink, value.st_mode)
    assert identity(before) == identity(after)
    return path


def ledger(bundle, name):
    from src.qgeognn_al.al.workflow.state import read_envelope
    matches = [record for relative, record in bundle['files'].items()
               if relative == name or relative.endswith('/' + name)]
    assert len(matches) == 1, ('missing or ambiguous actual workflow receipt', name)
    return read_envelope(resource(matches[0]))


@pytest.fixture(scope='module')
def actual_run():
    configured = os.getenv(ENVIRONMENT)
    if not configured:
        pytest.skip('BLOCKED_EXTERNAL_NOT_CONFIGURED: ' + ENVIRONMENT)
    if not Path(configured).is_file():
        pytest.skip('BLOCKED_EXTERNAL_NOT_FOUND: ' + ENVIRONMENT)
    bundle = json.loads(external_file(configured).read_text())
    assert bundle['schema'] == 'actual_row_end_to_end_v1'
    assert bundle['source_commit'] == SOURCE_COMMIT
    assert bundle['seed'] == 157 and bundle['profile'] == PROFILE and bundle['budgets'] == BUDGETS
    assert bundle['tolerance'] == {'rtol': 0, 'atol': 0}
    assert bundle['provider_calls'] == bundle['new_U_test_truth_values_read'] == 0
    repository = Path(__file__).resolve().parents[1]
    required_sources = {'src/qgeognn_al/al/workflow/' + name for name in ('state.py', 'row_backend.py', 'agent_data.py')}
    required_sources |= {'src/qgeognn_al/predictor/' + name for name in ('row_fit.py', 'training.py', 'inference.py', 'model.py')}
    required_sources |= {'src/qgeognn_al/al/agents/service.py', 'src/qgeognn_al/al/evaluation/point.py',
                         'src/qgeognn_al/al/evaluation/curves.py', 'application/QGeoGNN.py', 'application/utils.py'}
    assert required_sources <= set(bundle['scientific_source_sha256'])
    for relative, expected in bundle['scientific_source_sha256'].items():
        assert not Path(relative).is_absolute() and '..' not in Path(relative).parts
        assert hashlib.sha256((repository / relative).read_bytes()).hexdigest() == expected, (
            'ACTUAL_END_TO_END_EVIDENCE_SOURCE_CHANGED: rerun authorized workflow', relative)
    for relative, record in bundle['files'].items():
        assert relative and not Path(relative).is_absolute() and '..' not in Path(relative).parts
        resource(record)
    raw = (repository / 'tests/fixtures/llm_recorded_replay.json.gz').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BUNDLE_SHA256
    cases = [case for case in json.loads(gzip.decompress(raw))['cases']
             if case['profile'] == PROFILE and case['seed'] == 157]
    assert [case['round'] for case in cases] == [0, 1]
    bundle['_cases'] = cases
    return bundle


def test_actual_three_fits_two_whole_batch_freezes_and_authorized_feedback(actual_run):
    from src.qgeognn_al.al.workflow.state import RunSpec
    from src.qgeognn_al.infra.contracts import content_hash
    from src.qgeognn_al.infra.identity import ids_hash
    spec = RunSpec(**actual_run['spec'])
    assert spec.seed == 157 and spec.target_budget == 397 and spec.batch_size == 32
    initial = json.loads(actual_run['_cases'][0]['files']['contract.json']['text'])
    labeled, candidates = list(spec.initial_ids), list(spec.candidate_ids)
    assert labeled == initial['L_t_ids'] and candidates == initial['U_t_ids']
    assert not (set(spec.validation_ids) & set(labeled + candidates))
    assert len(actual_run['source_freezes']) == len(actual_run['source_feedback']) == 2
    expected_labels = None
    for number in range(3):
        receipt = ledger(actual_run, f'fit_{number:04d}.json')['payload']
        fit = receipt['fit']
        assert receipt['scope'] == spec.scope
        assert receipt['labeled_ids_hash'] == fit['labeled_ids_hash'] == content_hash(labeled)
        assert fit['seed'] == 157 and fit['initial_state_hash'] == spec.initial_state_hash
        assert fit['training_performed'] is True
        item = actual_run['fits'][number]
        assert (item['round'], item['budget']) == (number, BUDGETS[number])
        audit = json.loads(resource(item['audit']).read_text())
        old = json.loads(resource(item['historic_audit']).read_text())
        assert audit['train_rows'] == len(labeled) and audit['validation_rows'] == 416
        assert audit['train_ids_hash'] == ids_hash(labeled)
        assert audit['validation_ids_hash'] == ids_hash(spec.validation_ids)
        assert old['checkpoint_sha256'] == HISTORIC_CHECKPOINT_SHA256[number]
        assert resource(item['checkpoint']).read_bytes()
        assert item['checkpoint']['sha256'] == fit['checkpoint_hash'] == audit['checkpoint_sha256']
        for key in ('initialization_seed', 'initialization_hash', 'train_ids_hash', 'validation_ids_hash', 'best_epoch', 'epochs_run',
                    'checkpoint_state_hash', 'best_validation_combined_normalized_rmse'):
            assert audit[key] == old[key], (number, key)
        assert ledger(actual_run, f'feedback_{number:04d}.json')['payload']['budget'] == BUDGETS[number]
        if number == 2:
            break
        source = actual_run['_cases'][number]['files']['batch_freeze.json']
        freeze_path = resource(actual_run['source_freezes'][number])
        assert freeze_path.read_bytes() == source['text'].encode()
        assert actual_run['source_freezes'][number]['sha256'] == source['sha256']
        original = json.loads(source['text'])
        frozen = ledger(actual_run, f'round_{number:04d}.freeze.json')
        payload = frozen['payload']
        ids = payload['selected_ids']
        assert payload['scope'] == spec.scope and payload['outer_seed'] == 157 and payload['round'] == number
        assert payload['acquisition'] == PROFILE and payload['budget'] == 32
        assert payload['labeled_ids_hash'] == content_hash(labeled)
        assert payload['candidate_ids_hash'] == content_hash(candidates)
        assert ids == original['batch_ids'] and len(ids) == len(set(ids)) == 32
        assert ids[:16] == original['pending_ids'] and set(ids) <= set(candidates)
        # Only after proving the complete frozen batch do historical feedback
        # values enter this test. No U/test target table is opened.
        assert actual_run['source_feedback'][number]['sha256'] == FEEDBACK_SHA256[number]
        feedback = json.loads(resource(actual_run['source_feedback'][number]).read_text())
        assert (feedback['seed'], feedback['method'], feedback['round']) == (157, PROFILE, number)
        assert feedback['batch_freeze_sha256'] == source['sha256']
        assert [row['candidate_id'] for row in feedback['records']] == ids
        revealed = ledger(actual_run, f'round_{number:04d}.labels.json')['payload']
        assert revealed['scope'] == spec.scope and revealed['freeze_hash'] == frozen['sha256']
        expected = {row['candidate_id']: [row['true_V1_ml'], row['true_V2_ml']] for row in feedback['records']}
        assert revealed['labels'] == expected
        predictions = payload['audit']['agent_record']['premeasurement_predictions']
        assert predictions == original['premeasurement_predictions']
        for row, prediction in zip(feedback['records'], predictions):
            assert row['source'] == ('CW' if row['candidate_id'] in ids[:16] else 'LLM')
            for target in ('V1', 'V2'):
                assert row[f'pred_{target}_ml'] == prediction[f'pred_{target}_ml']
                assert row[f'error_{target}_ml'] == row[f'pred_{target}_ml'] - row[f'true_{target}_ml']
        if expected_labels is None:
            from src.qgeognn_al.al.agents.catalog import decode_table
            packet = json.loads(actual_run['_cases'][0]['files']['input.json']['text'])
            expected_labels = {row['id']: [row['V1_ml'], row['V2_ml']] for row in decode_table(packet, 'observed')}
        expected_labels.update(expected)
        labeled += ids
        candidates = [identity for identity in candidates if identity not in set(ids)]
    state = ledger(actual_run, 'state.json')['payload']
    assert (state['scope'], state['phase'], state['round']) == (spec.scope, 'complete', 2)
    assert state['labeled_ids'] == labeled and state['candidate_ids'] == candidates
    assert state['labels'] == expected_labels


def test_actual_original_full_requests_correction_and_response_receipts(actual_run):
    from src.qgeognn_al.al.agents.profiles import get_profile
    from src.qgeognn_al.al.agents.replay_packets import (build_messages, correction_messages, replay_recorded_case, stable_hash)
    from src.qgeognn_al.al.agents.validation import validate_response
    from src.qgeognn_al.al.agents.transport import ProviderConfig, request_hash
    profile = get_profile(PROFILE)
    turns_seen = 0
    for case in actual_run['_cases']:
        assert replay_recorded_case(case)['status'] == 'EXACT_REPLAY_PASS'
        packet = json.loads(case['files']['input.json']['text'])
        messages = build_messages(profile, packet)
        pending = json.loads(case['files']['batch_freeze.json']['text'])['pending_ids']
        for turn_index, name in enumerate(sorted(name for name in case['files'] if re.fullmatch(r'turn_\d+\.json', name))):
            original = json.loads(case['files'][name]['text'])
            assert original['request_sha256'] == stable_hash({'messages': messages, 'config': case['transport']})
            suffix = f'round_{case["round"]:04d}/turn_{turn_index:02d}'
            matches = [relative for relative in actual_run['files'] if relative.endswith(suffix + '.started.json')]
            assert len(matches) == 1
            relative = matches[0]
            marker = ledger(actual_run, relative)['payload']
            config = ProviderConfig(**marker['config'])
            assert marker['messages'] == messages
            assert marker['request_sha256'] == request_hash(messages, config)
            assert (config.model, config.reasoning_effort, config.base_url) == (
                case['transport']['model'], case['transport']['reasoning_effort'], case['transport']['base_url'])
            answer = ledger(actual_run, relative.replace('.started.json', '.json'))['payload']
            assert answer['request_sha256'] == marker['request_sha256'] and answer['answer'] == original['answer']
            provenance = answer['provenance']
            assert provenance['source_kind'] == 'recorded' and provenance['paid_request'] is False
            assert provenance['original_provenance']['served_model'] == original['provenance']['served_model']
            try:
                validate_response(profile, original['answer'], packet, pending_ids=pending)
            except ValueError as error:
                messages += correction_messages(profile, original['answer'], error)
            turns_seen += 1
    assert turns_seen == 3  # r0 one accepted turn; r1 invalid evidence then correction.


def test_actual_forward_new_weights_float32_validation_and_aulc(actual_run):
    import numpy as np
    import pandas as pd
    import torch
    from src.qgeognn_al.predictor.model import load_predictor_checkpoint
    from src.qgeognn_al.predictor.inference import predict_outputs
    from src.qgeognn_al.predictor.row_fit import legacy_row_state_hash
    from src.qgeognn_al.al.evaluation.point import point_metrics
    from src.qgeognn_al.al.evaluation.curves import normalized_aulc
    from src.qgeognn_al.al.representations.latent import predictor_state_hash
    from src.qgeognn_al.al.workflow.state import RunSpec
    spec = RunSpec(**actual_run['spec'])
    partition = pd.read_csv(resource(actual_run['partition']), usecols=['sample_id', 'canonical_index', 'role', 'outer_seed'])
    assert partition.outer_seed.unique().tolist() == [157]
    assert partition.canonical_index.tolist() == list(range(4163)) and partition.sample_id.is_unique
    assert partition.role.value_counts().to_dict() == {'u0': 2997, 'test': 417, 'validation': 416, 'l0': 333}
    assert actual_run['validation']['sha256'] == VALIDATION_SHA256
    validation_file = resource(actual_run['validation'])
    metadata = pd.read_csv(validation_file, usecols=['sample_id', 'role', 'canonical_index'])
    assert metadata.role.value_counts().to_dict() == {'validation': 416, 'l0': 333}
    assert len(metadata) == 749 and metadata.sample_id.is_unique
    for role, expected in [('l0', spec.initial_ids), ('validation', spec.validation_ids)]:
        assert set(metadata.loc[metadata.role.eq(role), 'sample_id']) == set(expected)
    expected_positions = partition.set_index('sample_id').canonical_index
    assert all(expected_positions[row.sample_id] == row.canonical_index for row in metadata.itertuples())
    # Identity/role checks precede parsing either approved target column.
    approved = pd.read_csv(validation_file, usecols=['sample_id', 'V1_ml', 'V2_ml'],
                           dtype={'sample_id': str, 'V1_ml': np.float32, 'V2_ml': np.float32}).set_index('sample_id')
    truth = np.ascontiguousarray(approved.loc[list(spec.validation_ids),
        ['V1_ml', 'V2_ml']].to_numpy(dtype=np.float32), dtype=np.float32)
    assert truth.flags.c_contiguous
    assert actual_run['graphs']['sha256'] == GRAPHS_SHA256
    atom, angle = torch.load(resource(actual_run['graphs']), map_location='cpu', weights_only=False)
    assert len(atom) == len(angle) == 4163
    assert all('y' in a and not bool(torch.count_nonzero(a.y)) and 'y' not in b for a, b in zip(atom, angle))
    atoms, angles = [], []
    for position, identity in enumerate(spec.validation_ids):
        index = int(expected_positions[identity]);a = atom[index].clone();del a.y
        a.canonical_position = torch.tensor(position)
        atoms.append(a);angles.append(angle[index].clone())
    scaler = json.loads(resource(actual_run['preprocessing']).read_text())
    observed, historical = [], []
    previous_threads = torch.get_num_threads();torch.set_num_threads(2)
    try:
        for number, item in enumerate(actual_run['fits']):
            path = resource(item['checkpoint'])
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            assert checkpoint['preprocessing']['scaler'] == scaler
            model = load_predictor_checkpoint(path)
            before = predictor_state_hash(model)
            prediction = predict_outputs(model, atoms, angles, list(range(416)), 2048)
            assert prediction.dtype == truth.dtype == np.float32
            assert predictor_state_hash(model) == before
            metrics = point_metrics(truth, prediction, checkpoint['preprocessing']['target_scales'])
            old = json.loads(resource(item['historic_audit']).read_text())
            assert legacy_row_state_hash(model) == old['checkpoint_state_hash']
            expected = old['best_validation_combined_normalized_rmse']
            assert metrics['combined_normalized_rmse'] == expected
            feedback = ledger(actual_run, f'feedback_{number:04d}.json')['payload']
            assert feedback['validation'] == metrics
            observed.append(metrics['combined_normalized_rmse']);historical.append(expected)
    finally:
        torch.set_num_threads(previous_threads)
    assert normalized_aulc(BUDGETS, observed, expected_budgets=BUDGETS) == normalized_aulc(BUDGETS, historical, expected_budgets=BUDGETS)


def test_actual_trace_whole_batch_before_reveal_and_resume_is_noop(actual_run):
    execution = json.loads(resource(actual_run['execution']).read_text())
    expected = []
    for number, budget in enumerate(BUDGETS):
        for before, after in [('fit_pending', 'validate_pending'), ('validate_pending', 'feedback_pending'),
                              ('feedback_pending', 'complete' if number == 2 else 'ready')]:
            expected.append((number, before, number, after, budget))
        if number < 2:
            expected += [(number, 'ready', number, 'frozen', budget),
                         (number, 'frozen', number + 1, 'fit_pending', budget + 32)]
    assert [(item['round_before'], item['phase_before'], item['round_after'], item['phase_after'], item['budget_after'])
            for item in execution['advance_trace']] == expected
    assert execution['fit_calls'] == execution['executed_training_fits'] == 3
    assert execution['recorded_transport_calls'] == 3 and execution['provider_calls'] == 0
    assert len(execution['reveal_calls']) == 2
    for number, call in enumerate(execution['reveal_calls']):
        frozen = ledger(actual_run, f'round_{number:04d}.freeze.json')
        assert call['round'] == number and call['freeze_exists_before_read'] is True
        assert call['selected_ids'] == frozen['payload']['selected_ids']
        assert len(call['selected_ids']) == len(set(call['selected_ids'])) == 32
        assert call['freeze_hash'] == frozen['sha256']
    resume = execution['resume']
    assert resume['artifact_hashes_before'] == resume['artifact_hashes_after']
    assert resume['state_before_sha256'] == resume['state_after_sha256']
    assert all(resume[name] == 0 for name in ('fit_calls', 'provider_calls', 'reveal_calls', 'recorded_transport_calls'))
    for relative, digest in resume['artifact_hashes_after'].items():
        assert relative in actual_run['files'] and actual_run['files'][relative]['sha256'] == digest
