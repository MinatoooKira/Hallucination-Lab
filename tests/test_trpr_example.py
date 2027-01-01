"""Numerical and integration checks for the real TrpR example, without model weights."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from examples.trpr import loss, workflow, refold


def test_inputs_four_way_binding_and_readonly_check(tmp_path, monkeypatch):
    cfg, d, wt = workflow.inputs()
    task = workflow.build_task(cfg, d, wt)
    states = task.options['problem']['states']
    bindings = [b for s in states for b in s['design_bindings']]
    for state in states:
        code = '3WRP' if state['state_id'] == 'apo' else '1WRP'
        for c in state['chains'][:2]:
            assert c['paired_msa'] == c['unpaired_msa'] == ''
            assert c['templates'][0]['mmcif'].startswith('data_' + code)
    assert len(bindings) == 4 and all(b['residue_indices'] == bindings[0]['residue_indices'] for b in bindings)
    assert all(b['var_id'] == 'pocket' for b in bindings)
    assert len(bindings[0]['residue_indices']) == 10
    assert [len(s['chains']) for s in states] == [2, 4]
    assert all(c['sequence'] == wt for s in states for c in s['chains'] if c['kind'] == 'protein')
    monkeypatch.chdir(tmp_path)
    plan = workflow.check()
    assert plan['backend'] == 'native' and plan['total_steps'] == 1
    assert not list(tmp_path.iterdir())


def tensors(d):
    """Synthetic tensors for arithmetic regression, never model predictions."""
    a = np.ones((214, 214, 64), np.float32) / 64
    b = a.copy()
    for key in ['pair', 'f0', 'f1', 'f2']:
        for pairs, values, destination in [(d[key], d['a_'+key], a), (d[key], d['t_'+key], b)]:
            i, k = pairs.T
            destination[i, k] = values
            destination[(i+107)%214, (k+107)%214] = values
    return jnp.asarray(a), jnp.asarray(b)


def test_reference_and_reverse_motion():
    d = loss.load_targets()
    a, b = tensors(d)
    normal = loss.protein(d, lambda i,k:a[i,k], lambda i,k:b[i,k])
    reverse = loss.protein(d, lambda i,k:b[i,k], lambda i,k:a[i,k])
    static = loss.protein(d, lambda i,k:a[i,k], lambda i,k:a[i,k])
    assert float(normal['protein_subtotal']) < 1e-7
    assert float(normal['amplitude']) == pytest.approx(1., abs=1e-6)
    assert float(normal['expanding']) == pytest.approx(1., abs=1e-6)
    assert float(normal['contracting']) == pytest.approx(1., abs=1e-6)
    assert float(reverse['amplitude']) == pytest.approx(-1., abs=1e-6)
    assert float(static['amplitude']) == pytest.approx(0., abs=1e-6)
    assert float(reverse['motion']) > float(static['motion']) > float(normal['motion'])


def test_jax_gradient_matches_finite_difference():
    d = loss.load_targets()
    a, b = tensors(d)
    def objective(t):
        c = a + t * (b-a)
        return loss.protein(d, lambda i,k:a[i,k], lambda i,k:c[i,k])['protein_subtotal']
    derivative = float(jax.jit(jax.grad(objective))(0.6))
    finite = float((objective(.601)-objective(.599))/.002)
    assert np.isfinite(derivative) and abs(derivative) > 1e-4
    assert derivative == pytest.approx(finite, rel=.005)


def test_invalid_reference_fails():
    d = loss.load_targets()
    d['w_motion'] = np.zeros_like(d['w_motion'])
    with pytest.raises(ValueError, match='motion weights'):
        loss.check_reference(d)


def test_direction_is_prediction_derived():
    d = loss.load_targets()
    selected = d['motion_support'].astype(bool)
    assert np.sum(selected & (d['motion_direction'] < 0)) == 15
    assert np.sum(selected & (d['motion_direction'] > 0)) == 89
    d['motion_direction'] = -d['motion_direction']
    with pytest.raises(ValueError, match='direction'):
        loss.check_reference(d)


def test_prepare_af3_inputs_and_reject_incomplete_predictions(tmp_path):
    cfg, _, wt = workflow.inputs()
    (tmp_path/'summary.json').write_text(json.dumps({'config': cfg}))
    (tmp_path/'selected.json').write_text(json.dumps(dict(wt=dict(name='WT', sequence=wt), selected=[dict(name='TEST', sequence=wt)])))
    out = refold.prepare(tmp_path)
    assert len(list(out.glob('*.json'))) == 6
    for file in out.glob('*.json'):
        record = json.loads(file.read_text())
        assert record['modelSeeds'] == cfg['af3_seeds']
        p = record['sequences'][0]['protein']
        assert p['id'] == ['A','B'] and len(p['templates']) == 1
        assert p['unpairedMsa'] == p['pairedMsa'] == ''
        t = p['templates'][0]
        offset = int(record['name'].endswith('_apo'))
        assert t['mmcif'].startswith('data_3WRP' if offset else 'data_1WRP')
        assert t['queryIndices'] == list(range(107))
        assert t['templateIndices'] == list(range(offset, 107+offset))
        if not file.stem.endswith('apo'):
            assert record['sequences'][1]['ligand']['id'] == ['C','D']
    with pytest.raises(ValueError, match='Incomplete samples'):
        refold.evaluate(tmp_path, tmp_path/'empty_predictions')
    assert not (tmp_path/'af3_evaluation').exists()


def test_geometry_self_reference_and_global_rotation_invariance():
    # A synthetic arm rotation exercises the metric without inventing prediction evidence.
    rng = np.random.default_rng(17)
    a = rng.normal(size=(1,214,3)) * 4
    b = a.copy().reshape(1,2,107,3)
    r = np.array([[np.cos(.2),-np.sin(.2),0],[np.sin(.2),np.cos(.2),0],[0,0,1]])
    b[:,:,refold.ARMS] = b[:,:,refold.ARMS] @ r
    b = b.reshape(1,214,3)
    self_result = refold.measure(a,b,a,b)
    assert self_result['error_3d'] < 1e-12
    assert self_result['q'] == pytest.approx(1.)
    transformed = refold.measure(a@r+100,b@r+100,a,b)
    assert transformed['error_3d'] < 1e-12
    reverse = refold.measure(b,a,a,b)
    assert reverse['q'] == pytest.approx(-1.)
    assert reverse['error_3d'] > 1


def test_gate_capture_preserves_parameters_and_requires_finite_gradients():
    capture = workflow.Capture()
    params = {'pocket': np.zeros((10,20))}
    grads = {'pocket': np.ones((10,20))}
    after, state = capture.step(params,grads,0)
    assert after is params and state == 1 and len(capture.records) == 1
    with pytest.raises(ValueError):
        capture.step(params,{'pocket':np.full((10,20),np.nan)},1)


def test_ligand_atom_names_reorder_both_copies_and_reject_missing_atoms():
    d = loss.load_targets()
    atom_order = d['atom_order']
    features = SimpleNamespace(ref_mask=np.zeros((248,24),bool), ref_atom_name_chars=np.zeros((248,24,4),np.int32))
    desired = np.array([[ord(x)-32 for x in str(a).ljust(4)] for a in atom_order])
    for offset in [214,231]:
        features.ref_mask[offset:offset+17,0] = True
        features.ref_atom_name_chars[offset:offset+17,0] = desired[::-1]
    view = SimpleNamespace(atom_map=SimpleNamespace(af3_atom_features=features))
    order, valid = loss._ordering(view,atom_order)
    assert bool(valid)
    np.testing.assert_array_equal(np.asarray(order)[214:231],np.arange(214,231)[::-1])
    np.testing.assert_array_equal(np.asarray(order)[231:],np.arange(231,248)[::-1])
    features.ref_mask[214,0]=False
    assert not bool(loss._ordering(view,atom_order)[1])


def test_ligand_kernel_finite_and_joint_assignment_invariant():
    d=loss.load_targets()
    a,b=tensors(d)
    p=jax.nn.softmax(jnp.asarray(np.random.default_rng(31).normal(size=(248,248,64)),jnp.float32),-1)
    p=p.at[:214,:214].set(b)
    value, terms=loss.kernel(d,lambda i,k:a[i,k],lambda i,k:p[i,k],.1)
    perm=jnp.r_[jnp.arange(214),jnp.arange(231,248),jnp.arange(214,231)]
    swapped,_=loss.kernel(d,lambda i,k:a[i,k],lambda i,k:p[perm[i],perm[k]],.1)
    assert np.isfinite(float(value))
    assert float(value)==pytest.approx(float(swapped),abs=1e-6)
    expected=sum(loss.WEIGHTS[k]*float(terms[k]) for k in loss.WEIGHTS)
    assert float(value)==pytest.approx(expected,rel=1e-6)


@pytest.mark.parametrize('gradient_only',[False,True])
def test_workflow_exports_and_status_with_model_fixture(tmp_path,monkeypatch,gradient_only):
    # This fake backend tests orchestration only. Every output remains under tmp_path.
    cfg,d,wt=workflow.inputs()
    ix=np.asarray(d['editable_pool'],int)
    x=np.zeros((10,20),np.float32)
    x[np.arange(10),d['wt_index'][ix]]=3.
    probabilities=np.exp(x.astype(float));probabilities/=probabilities.sum(-1,keepdims=True)
    target=np.eye(20)[d['wt_index'][ix]]
    direct=.05*(probabilities-target)*(probabilities*target).sum(-1,keepdims=True)/10
    class FakeTask:
        def __init__(self,suffix):self.suffix=suffix
        def check(self,**kwargs):return dict(ready=True,message='Synthetic software fixture')
        def run(self,**kwargs):
            g=np.full((10,20),.002)
            if self.suffix=='full':g+=direct
            kwargs['optimizer'].step({'pocket':x},{'pocket':g},0)
            return SimpleNamespace(status='COMPLETED',actual_implementation='native',actual_backend='jax',
                                   final=SimpleNamespace(score=.2,terms={'layout_ok':1.,'prior':0.}))
        def score(self,sequence,**kwargs):
            seq=list(wt)
            for i,aa in zip(ix,sequence['pocket']):seq[i]=aa
            seq=''.join(seq)
            changes=sum(a!=b for a,b in zip(seq,wt))
            return SimpleNamespace(score=.2+.01*changes,
              terms={**{key:0. for key in workflow.WEIGHTS},'prior':changes/10,'layout_ok':1.},
              sequences={key:seq for key in ['apo:A','apo:B','holo:A','holo:B']})
    monkeypatch.setattr(workflow,'build_task',lambda cfg,d,wt,suffix='gradient':FakeTask(suffix))
    monkeypatch.setattr(workflow.jax,'default_backend',lambda:'gpu')
    monkeypatch.setattr(workflow.jax,'devices',lambda:[SimpleNamespace(device_kind='Synthetic software fixture')])
    output=workflow.run(tmp_path/'run',gradient_only=gradient_only)
    status=json.loads((output/'summary.json').read_text())
    assert status['status']=='COMPLETED'
    assert status['candidate_count']==(0 if gradient_only else 13)
    assert (output/'gradient_check.json').is_file()
    if gradient_only:
        assert not (output/'af3_inputs').exists()
        assert 'Both matched backward checks' in (output/'report.md').read_text()
    else:
        assert len(json.loads((output/'scores.json').read_text()))==14
        assert len(list((output/'af3_inputs').glob('*.json')))==42
        assert len(json.loads((output/'selected.json').read_text())['selected'])==13
        assert (output/'sequences.fasta').read_text().count('>')==13
    with pytest.raises(FileExistsError):workflow.run(output,gradient_only=gradient_only)
