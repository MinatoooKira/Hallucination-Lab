"""Native two-state gradient proposal and discrete screening for the TrpR example."""
from __future__ import annotations

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import tomllib

import jax
import jax.numpy as jnp
import numpy as np
import hallucination_lab as hl
from hallucination_lab.backends.resident_runtime import ResidentRuntime
from .templates import template
from .loss import ROOT, WEIGHTS, load_targets, make_loss

ALPHABET = 'ARNDCQEGHILKMFPSTWYV'


def write_json(path, value):
    from hallucination_lab.storage import write_json as atomic_write
    atomic_write(Path(path), value)


def inputs(config_path=None):
    path = ROOT / 'example.toml' if config_path is None else Path(config_path)
    config = tomllib.loads(path.read_text())
    expected = {'name', 'seed', 'eval_seed', 'recycle_count', 'num_msa', 'top_k',
                'af3_seeds', 'af3_samples_per_seed'}
    if set(config) != expected:
        raise ValueError('Config must contain exactly the documented example fields')
    if config['top_k'] != 13:
        raise ValueError('All 13 parents are required for paired inverse folding')
    if config['recycle_count'] != 10 or config['num_msa'] != 1024:
        raise ValueError('Frozen calibration requires 10 recycles and num_msa=1024')
    seeds = config['af3_seeds']
    if seeds != [42, 137, 2026]:
        raise ValueError('The matched WT protocol uses seeds 42, 137 and 2026')
    if config['af3_samples_per_seed'] != 5:
        raise ValueError('This example evaluates five diffusion samples per seed')
    provenance = json.loads((ROOT / 'data/provenance.json').read_text())
    for relative, expected_hash in provenance['files'].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'Bundled input has changed: {relative}')
    wt = ''.join((ROOT / 'data/wt.fasta').read_text().splitlines()[1:])
    reference = load_targets()
    if len(wt) != 107 or not np.array_equal(reference['wt_index'], [ALPHABET.index(a) for a in wt]):
        raise ValueError('WT sequence differs from frozen reference')
    return config, reference, wt


def build_task(config, reference, wt, suffix='gradient'):
    positions = list(map(int, reference['editable_pool']))
    unpaired = (ROOT / 'data/unpaired.a3m').read_text()
    paired = (ROOT / 'data/paired.a3m').read_text()
    states = []
    for name in ('apo', 'holo'):
        template_state = 'apo' if name == 'apo' else 'ml1'
        native = template(template_state)
        templates = [dict(mmcif=native['mmcif'], query_indices=native['queryIndices'], template_indices=native['templateIndices'])]
        chains = [dict(kind='protein', chain_id=c, sequence=wt,
                       business_entity_id='TrpR', copy_index=i,
                       unpaired_msa=unpaired, paired_msa=paired, templates=templates)
                  for i, c in enumerate('AB', 1)]
        if name == 'holo':
            chains += [dict(kind='ligand', chain_id=c, ligand_kind='ccd',
                            ccd_ids=['ML1'], business_entity_id='melatonin', copy_index=i)
                       for i, c in enumerate('CD', 1)]
        states.append(dict(state_id=name, chains=chains, token_buckets=[256],
                           feature_seed=config['seed'], design_bindings=[
                               dict(var_id='pocket', var_indices=list(range(len(positions))),
                                    chain_id=c, residue_indices=positions) for c in 'AB']))
    return hl.Task('engine', name=f"{config['name']}-{suffix}", base_dir=ROOT,
                   backend='native', version=1,
                   run=dict(root_seed=config['seed'], eval_seed=config['eval_seed'],
                            return_aux_embeddings=False, vjp_mode='two_pass'),
                   model=dict(backend='af3', num_msa=config['num_msa'], msa_sampling='af3'),
                   precision=dict(output_dtype='float32', loss_dtype='float32',
                                  flash_attention_implementation='triton'),
                   eval=dict(atomic_feature_mode='dynamic_argmax', recycle_count=10, rng_policy='fixed'),
                   problem=dict(states=states, design_vars={'pocket': len(positions)},
                                init_mode='sequence', init_sequence_logit=3.,
                                init_sequences={'pocket': ''.join(wt[i] for i in positions)}),
                   schedule=dict(kind='phased', terminal_rule='last_phase_end', phases=[
                       dict(phase_id='gradient', steps=1, mode='hard', alpha=1.,
                            soft_weight=1., hard_weight=1., temperature=1., recycle_count=10,
                            recycle_grad_mode='last_only', learning_rate=.01)]),
                   optimizer=dict(id='hallucination_lab.adam', version='1.0.0',
                                  state_version=1, params=dict(learning_rate=.01)))


class Capture:
    """Record the sequence VJP while leaving WT fixed for matched gradient controls."""
    def __init__(self):
        self.records = []

    def init(self, params):
        return 0

    def step(self, params, grads, state):
        if set(params) != {'pocket'} or set(grads) != {'pocket'}:
            raise ValueError('Unexpected design variables')
        x, g = np.asarray(params['pocket']), np.asarray(grads['pocket'])
        if x.shape != (10, 20) or g.shape != x.shape or not np.isfinite(g).all():
            raise ValueError('Invalid gradient')
        self.records.append((x.copy(), g.copy()))
        return params, state + 1


def check(config_path=None):
    cfg, d, wt = inputs(config_path)
    return build_task(cfg, d, wt).check(save=False, loss=make_loss(d), optimizer=Capture())


def run(directory, config_path=None, gradient_only=False):
    cfg, d, wt = inputs(config_path)
    plan = check(config_path)
    if not plan['ready']:
        raise RuntimeError(plan['message'])
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('Allocate one GPU and expose only that device for this example')
    out = Path(directory).resolve()
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(status='RUNNING', stage='gradient', software_version=hl.__version__,
                   device=jax.devices()[0].device_kind, config=cfg)
    write_json(out / 'summary.json', summary)
    write_json(out / 'input_provenance.json', json.loads((ROOT / 'data/provenance.json').read_text()))
    ix = np.asarray(d['editable_pool'], int)
    base = make_loss(d)
    gradients, control = {}, {}

    def structural(step):
        _, terms = base(step)
        value = terms['protein_subtotal'] + WEIGHTS['ligand'] * terms['ligand']
        return jnp.where(terms['layout_ok'] > 0, value, jnp.nan), terms

    try:
        with ResidentRuntime() as runtime:
            for label, callback in [('full', base), ('structural', structural)]:
                capture = Capture()
                result = build_task(cfg, d, wt, label).run(save=False, loss=callback,
                            eval_loss=base, optimizer=capture, runtime=runtime)
                if result.status != 'COMPLETED' or len(capture.records) != 1:
                    raise RuntimeError(f'{label} gradient failed: {result.error}')
                if result.actual_implementation != 'native' or result.actual_backend != 'jax':
                    raise RuntimeError('Unexpected model implementation')
                x, g = capture.records[0]
                if not np.array_equal(x.argmax(-1), d['wt_index'][ix]):
                    raise ValueError('Gradient check did not hold WT fixed')
                gradients[label] = g
                terms = dict(result.final.terms)
                if terms['layout_ok'] != 1 or terms['prior'] != 0:
                    raise ValueError('WT validation failed')
                control[label] = dict(score=float(result.final.score), terms=terms,
                                      norm=float(np.linalg.norm(g)))
                print(f'{label} gradient completed, norm {np.linalg.norm(g):.7g}', flush=True)
            probabilities = np.exp(x.astype(float) - x.max(-1, keepdims=True))
            probabilities /= probabilities.sum(-1, keepdims=True)
            target = np.eye(20)[d['wt_index'][ix]]
            direct = .05 * (probabilities - target) * (probabilities * target).sum(-1, keepdims=True) / len(ix)
            error = float(np.linalg.norm(gradients['full'] - gradients['structural'] - direct) / np.linalg.norm(direct))
            if error >= .02 or not np.all(np.linalg.norm(gradients['structural'], axis=1) > 1e-10):
                raise ValueError('Structural gradient or analytic prior check failed')
            if abs(control['full']['score'] - control['structural']['score']) > 1e-5:
                raise ValueError('WT discrete evaluations disagree')
            np.savez_compressed(out / 'gradient.npz', **gradients, direct=direct, x=x)
            write_json(out / 'gradient_check.json', dict(verified=True, prior_relative_error=error, controls=control))
            rows = []
            if not gradient_only:
                summary['stage'] = 'discrete_screen'
                write_json(out / 'summary.json', summary)
                scoring = build_task(cfg, d, wt, 'screen')

                def score(changes):
                    sequence = list(wt)
                    for position, amino_acid in changes.items():
                        sequence[position] = amino_acid
                    sequence = ''.join(sequence)
                    record = scoring.score({'pocket': ''.join(sequence[i] for i in ix)}, loss=base, runtime=runtime)
                    terms = dict(record.terms)
                    if terms['layout_ok'] != 1 or not np.isfinite(record.score):
                        raise ValueError('Invalid discrete score')
                    if not all(v == sequence for v in record.sequences.values()) or len(record.sequences) != 4:
                        raise ValueError('Shared sequence bindings failed')
                    if not np.isclose(terms['prior'], len(changes) / len(ix), atol=1e-6):
                        raise ValueError('Mutation prior mismatch')
                    row = dict(name='WT' if not changes else f'TRP-P{len(rows):02d}',
                               sequence=sequence, score=float(record.score),
                               changes=','.join(f'{wt[i]}{i+2}{sequence[i]}' for i in sorted(changes)), terms=terms)
                    rows.append(row)
                    write_json(out / 'scores.json', rows)
                    print(f"{row['name']} score {row['score']:.7f}", flush=True)
                    return row

                score({})
                singles = []
                for i, position in enumerate(ix):
                    amino_acid = next(ALPHABET[k] for k in np.argsort(gradients['full'][i], kind='stable') if ALPHABET[k] != wt[position])
                    changes = {int(position): amino_acid}
                    singles.append((score(changes)['score'], int(position), changes))
                for first, second in combinations(sorted(singles)[:3], 2):
                    score({**first[2], **second[2]})
                selected = sorted(rows[1:], key=lambda row: (row['score'], row['name']))
                if cfg['top_k'] != len(selected) or len(selected) != 13:
                    raise ValueError('Pilot must forward every one of its 13 proposals')
                if {r['name'] for r in selected} != {r['name'] for r in rows[1:]}:
                    raise ValueError('Incomplete all-proposal cohort')
                write_json(out / 'selected.json', dict(wt=rows[0], selected=selected))
                with (out / 'sequences.fasta').open('w') as handle:
                    for row in selected:
                        handle.write(f">{row['name']}\n{row['sequence']}\n")
                with (out / 'ranking.csv').open('w', newline='') as handle:
                    fields = ['rank', 'name', 'sequence', 'score', 'changes', *WEIGHTS]
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    for rank, row in enumerate(sorted(rows[1:], key=lambda r: (r['score'], r['name'])), 1):
                        writer.writerow(dict(rank=rank, **{k: row[k] for k in fields[1:5]}, **{k: row['terms'][k] for k in WEIGHTS}))
                from .refold import prepare
                prepare(out)
        report = ['# TrpR native design example', '',
                  f'Gradient controls passed with prior relative error {error:.6g}.', '',
                  f"Hallucination Lab {hl.__version__}, {summary['device']}, native JAX backend.", '',
                  f'{max(0, len(rows)-1)} new sequences scored against WT. Smaller total loss ranks first.', '',
                  ('Both matched backward checks are complete.' if gradient_only else
                   'These 13 parents still require precursor AF3 predictions, paired LASErMPNN decoding and final AF3 refolding.'), '',
                  '| Name | Loss | Changes, UniProt numbering |', '| --- | ---: | --- |']
        report += [f"| {r['name']} | {r['score']:.7f} | {r['changes']} |" for r in sorted(rows, key=lambda r: r['score'])]
        (out / 'report.md').write_text('\n'.join(report) + '\n')
        summary.update(status='COMPLETED', stage='gradient_only' if gradient_only else 'design_and_af3_inputs',
                       candidate_count=max(0, len(rows)-1), report_path=str(out / 'report.md'))
        write_json(out / 'summary.json', summary)
        return out
    except BaseException as exc:
        summary.update(status='FAILED', error=str(exc))
        write_json(out / 'summary.json', summary)
        raise
