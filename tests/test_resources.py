"""Candidate maintenance surface and explicit resource ownership boundaries."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import pytest
from src.qgeognn_al.infra.resources import SnapshotFile

ROOT=Path(__file__).resolve().parents[1]


def test_one_stable_tree_and_one_user_runner():
    package=ROOT/'src/qgeognn_al'
    assert {p.name for p in package.iterdir() if p.is_dir() and p.name!='__pycache__'}=={'predictor','al','infra'}
    assert {p.name for p in (ROOT/'scripts').glob('*.py')}=={'__init__.py','run_al.py'}
    assert not list(package.rglob('legacy'))


def test_stable_imports_have_no_historical_protocol_or_old_prototype_dependencies():
    forbidden={'active_learning_v2','active_learning_v3','active_learning_v3_2','models','training','schemas',
               'representations','acquisitions','agents','workflows','evaluation','transfer','historical','data','t1_formal','t1b1'}
    violations=[]
    for file in (ROOT/'src/qgeognn_al').rglob('*.py'):
        relative=file.relative_to(ROOT).with_suffix('');package='.'.join(relative.parts[:-1])
        for node in ast.walk(ast.parse(file.read_text())):
            modules=[]
            if isinstance(node,ast.Import):modules=[n.name for n in node.names]
            elif isinstance(node,ast.ImportFrom):
                modules=[importlib.util.resolve_name('.'*node.level+(node.module or ''),package) if node.level else (node.module or '')]
            for module in modules:
                parts=module.split('.')
                if parts[:2]==['src','qgeognn_al'] and len(parts)>2 and parts[2] in forbidden:violations.append((str(relative),module))
    assert not violations,violations


def test_snapshot_resource_rejects_writes_symlinks_and_hardlinks(tmp_path):
    file=tmp_path/'resource';file.write_text('synthetic fixture')
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='read-only'):SnapshotFile(file,digest,tmp_path).verify()
    file.chmod(0o444);assert SnapshotFile(file,digest,tmp_path).verify()==file
    link=tmp_path/'link';link.symlink_to(file)
    with pytest.raises(ValueError,match='symlink'):SnapshotFile(link,digest,tmp_path).verify()
    import os
    hard=tmp_path/'hard';os.link(file,hard)
    with pytest.raises(ValueError,match='independent'):SnapshotFile(hard,digest,tmp_path).verify()


def resource_manifest():
    import json
    return json.loads((ROOT/'resources/manifest.json').read_text())


def test_controlled_resources_are_original_regular_bytes_and_all_protected():
    import json
    manifest=resource_manifest()
    protected=json.loads((ROOT/'configs/protected_artifacts.json').read_text())
    registry={row['path']:row for row in protected['artifacts']}
    resources=manifest['resources']
    assert len(resources)==13 and len({row['id'] for row in resources})==13
    assert sum(row['bytes'] for row in resources)==26_443_974
    for row in resources:
        relative=Path(row['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        file=ROOT/relative
        assert file.is_file() and not file.is_symlink() and file.stat().st_nlink==1
        raw=file.read_bytes()
        assert len(raw)==row['bytes']==row['source']['bytes']
        assert hashlib.sha256(raw).hexdigest()==row['sha256']==row['source']['sha256']
        git_blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        assert git_blob==row['git_blob']==row['source']['git_blob']
        assert registry[row['path']]['sha256']==row['sha256']
        assert registry[row['path']]['bytes']==row['bytes']
    original_inputs={f'dataset/{name}' for name in ['Compounds.csv','dataset_4g.csv','dataset_8g.csv',
        'dataset_25g.csv','dataset_40g.csv','dataset_C18.csv','dataset_CN.csv','dataset_NH2.csv','dataset_DCM.csv']}
    assert set(registry)=={row['path'] for row in resources}|original_inputs
    for path in original_inputs:
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==registry[path]['sha256']


def test_current_row_partitions_are_frozen_identity_only_files_for_all_five_seeds():
    import csv
    import pandas as pd
    from src.qgeognn_al.predictor.row import FEATURE_COLUMNS, make_row_protocol
    manifest=resource_manifest();resources={r['id']:r for r in manifest['resources']}
    # The canonical resource contains historical targets; only public X are parsed.
    frame=pd.read_csv(ROOT/resources['canonical_4g']['path'],usecols=list(FEATURE_COLUMNS))
    for seed in [157,887,2357,6101,12203]:
        file=ROOT/resources[f'row_partition_{seed}']['path']
        with file.open(newline='') as stream:
            assert next(csv.reader(stream))==manifest['row_protocol']['columns']
        partition=pd.read_csv(file)
        assert partition.role.value_counts().to_dict()=={'u0':2997,'test':417,'validation':416,'l0':333}
        assert partition.outer_seed.eq(seed).all()
        expected=make_row_protocol(frame,seed)
        assert partition.study.eq('qgeognn_v2_row_small_batch_benchmark').all()
        assert expected.study.eq('qgeognn_v2_row_lcmd').all()
        # Preserve original study provenance; identity/order/role/seed match the
        # current protocol exactly without relabelling the original CSV.
        columns=[column for column in expected.columns if column!='study']
        pd.testing.assert_frame_equal(partition.loc[:,columns],expected.loc[:,columns],check_exact=True)


def test_source_anchors_keep_three_original_identities_without_claiming_current_L_K3():
    manifest=resource_manifest();resources={r['id']:r for r in manifest['resources']}
    anchors=[resources[f'source_anchor_seed{seed}'] for seed in [42,525,1101]]
    assert len({r['sha256'] for r in anchors})==3
    assert all(r['role']=='protected_frozen_source_anchor_not_row_AL' for r in anchors)
    scalers=[r for r in manifest['retired_experiments'] if r['path'].endswith('/scaler.json')]
    assert len(scalers)==3
    assert {r['sha256'] for r in scalers}=={resources['source_anchor_scaler']['sha256']}
    assert {r['current_path'] for r in scalers}=={'resources/4g/source_anchors/scaler.json'}
    assert resources['source_anchor_split']['role']=='protected_frozen_source_anchor_row42_split_not_row_AL'


def test_resource_migration_retains_all_47_recovery_identities_and_consumption_facts():
    import json
    manifest=resource_manifest()
    rows=manifest['retired_experiments']
    assert len(rows)==47 and len({r['path'] for r in rows})==47
    assert sum(r['bytes'] for r in rows)==28_366_568
    assert sum(r['disposition']=='moved_same_bytes' for r in rows)==10
    assert sum(r['disposition']=='archive_only' for r in rows)==37
    groups={r['path'].split('/')[1] for r in rows}
    assert groups=={'e0_4g_baseline','e1_signal_qualification','d28_al_engineering','data_audit',
                    'e0_8g_transfer','e4_a2a_low_budget_preregistration','g0_3_threshold_sensitivity'}
    for row in rows:
        assert row['commit']=='973ccaf8cb436e129ba3facc79d42853263923ce'
        assert len(row['sha256'])==64 and len(row['git_blob'])==40
        if row['disposition']=='moved_same_bytes':
            assert hashlib.sha256((ROOT/row['current_path']).read_bytes()).hexdigest()==row['sha256']
    consumption=json.loads((ROOT/'configs/data_consumption_register.json').read_text())
    canonical=lambda value:json.dumps(value,sort_keys=True,separators=(',',':')).encode()
    # Full historical dataset records and interpretation are byte-semantically
    # frozen even when the active directory layout changes.
    assert hashlib.sha256(canonical(consumption['datasets'])).hexdigest()=='6cf36b5612a916a6d844636f175b43d4fe5010fa3a1fc669eb818d2464928529'
    assert hashlib.sha256(canonical(consumption['interpretation'])).hexdigest()=='4b83601976272f70577dadfdfea1aecfcf49ad50171034787dec86f46b044e37'
    expected={r['current_path']:r['historical'] for r in manifest['historical_contracts']}
    for name in ['protected_artifacts','data_consumption_register']:
        path=f'configs/{name}.json'
        assert json.loads((ROOT/path).read_text())['historical_contract']==expected[path]


@pytest.mark.historical_archive
def test_resource_recovery_paths_match_pinned_archive_tree_without_live_fallback():
    import os
    import subprocess
    manifest=resource_manifest()
    repository=Path(os.getenv('QGEOGNN_HISTORY_REPOSITORY',ROOT))
    rows=manifest['retired_experiments']+[r['source'] for r in manifest['resources']]+[
        r['historical'] for r in manifest['historical_contracts']]
    paths=sorted({r['path'] for r in rows})
    command=['git','--no-optional-locks','-C',str(repository),'ls-tree','-r','-z',manifest['archive_commit'],'--',*paths]
    result=subprocess.run(command,capture_output=True,env={**os.environ,'GIT_NO_LAZY_FETCH':'1',
        'GIT_NO_REPLACE_OBJECTS':'1','GIT_OPTIONAL_LOCKS':'0','GIT_TERMINAL_PROMPT':'0'})
    if result.returncode:
        pytest.skip('BLOCKED: pinned resource archive is absent; explicitly fetch declared archive tag; no live fallback')
    tree={}
    for record in result.stdout.split(b'\0'):
        if record:
            meta,path=record.split(b'\t',1);mode,kind,oid=meta.decode().split()
            assert kind=='blob' and mode=='100644'
            tree[path.decode()]=oid
    assert set(tree)==set(paths)
    assert all(tree[r['path']]==r['git_blob'] for r in rows)
