"""Prepare AF3 inputs and rank complete predictions using the archived geometry metric."""
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import re
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np
from examples.trpr.loss import ROOT

CORE = np.r_[12:32, 35:43, 46:64, 94:106] - 2
ARMS = np.arange(68, 92) - 2


def replace_query(msa, sequence):
    lines = msa.splitlines()
    if not lines or not lines[0].startswith('>'):
        raise ValueError('Expected an A3M query header')
    end = next((i for i in range(1, len(lines)) if lines[i].startswith('>')), len(lines))
    return '\n'.join([lines[0], sequence, *lines[end:]]) + '\n'


def prepare(directory):
    directory = Path(directory)
    config = json.loads((directory / 'summary.json').read_text())['config']
    selected = json.loads((directory / 'selected.json').read_text())
    entries = [selected['wt'], *selected['selected']]
    out = directory / 'af3_inputs'
    out.mkdir(exist_ok=False)
    manifest = dict(seeds=config['af3_seeds'], samples_per_seed=config['af3_samples_per_seed'], cases=[])
    for entry in entries:
        sequence = entry['sequence']
        for state, ligand in [('apo', None), ('trp', 'TRP'), ('ml1', 'ML1')]:
            name = f"trpr_{entry['name'].lower().replace('-', '_')}_{state}"
            protein = dict(id=['A', 'B'], sequence=sequence, templates=[],
                           unpairedMsa=replace_query((ROOT / 'data/unpaired.a3m').read_text(), sequence),
                           pairedMsa=replace_query((ROOT / 'data/paired.a3m').read_text(), sequence))
            sequences = [{'protein': protein}]
            if ligand:
                sequences.append({'ligand': dict(id=['C', 'D'], ccdCodes=[ligand])})
            record = dict(name=name, modelSeeds=config['af3_seeds'], sequences=sequences,
                          dialect='alphafold3', version=3)
            (out / f'{name}.json').write_text(json.dumps(record, indent=2) + '\n')
            manifest['cases'].append(dict(name=name, candidate=entry['name'], state=state, sequence=sequence))
    (directory / 'af3_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return out


def crystal():
    lines = (ROOT / 'data/3WRP.pdb').read_text().splitlines()
    ops = np.array([list(map(float, line.split()[4:])) for line in lines
                    if line.startswith('REMARK 350   BIOMT')]).reshape(2, 3, 4)
    xyz = np.full((107, 3), np.nan)
    for line in lines:
        if line.startswith('ATOM  ') and line[21] == 'A' and line[12:16].strip() == 'CA':
            number = int(line[22:26])
            if 2 <= number <= 108:
                xyz[number-2] = [float(line[j:j+8]) for j in (30, 38, 46)]
    if not np.isfinite(xyz[CORE]).all():
        raise ValueError('Incomplete crystal alignment frame')
    return np.array([xyz @ op[:, :3].T + op[:, 3] for op in ops])


def fit(x, y):
    x, y = x.reshape(-1, 3), y.reshape(-1, 3)
    a, b = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x-a).T @ (y-b))
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return r, b-a @ r


def angle(x, y):
    r, _ = fit(x, y)
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2, -1, 1))))


def rms(x):
    return float(np.sqrt(np.mean(np.sum(x*x, -1))))


def meanpos(ca, ref):
    ca = np.asarray(ca, float)
    if ca.ndim != 3 or ca.shape[1:] != (214, 3) or not len(ca) or not np.isfinite(ca).all():
        raise ValueError('Need finite [models, 214, 3] CA coordinates in A,B order')
    out = []
    for sample in ca.reshape(-1, 2, 107, 3):
        for x in (sample, sample[::-1]):
            r, t = fit(x[:, CORE], ref[:, CORE])
            out.append(x @ r + t)
    return np.mean(out, axis=0)


def measure(apo, holo, wt_apo, wt_trp):
    ref = crystal()
    a, b, A, B = [meanpos(x, ref)[:, ARMS] for x in (apo, holo, wt_apo, wt_trp)]
    u, v = b-a, B-A
    scale = rms(v)
    angles = np.array([angle(a[i], b[i]) for i in range(2)])
    targets = np.array([angle(A[i], B[i]) for i in range(2)])
    if scale < 1e-5 or targets.min() < 1e-5:
        raise ValueError('WT reference motion is too small for normalization')
    q = float(np.vdot(u, v) / np.vdot(v, v))
    motion = (rms(u-v)/scale)**2
    angle_error = float(np.mean((angles/targets-1)**2))
    apo_error, holo_error = (rms(a-A)/scale)**2, (rms(b-B)/scale)**2
    return dict(error_3d=.30*angle_error+.30*motion+.20*apo_error+.20*holo_error,
                angle_deg=float(angles.mean()), target_angle_deg=float(targets.mean()),
                q=q, angle_term=angle_error, motion_term=motion,
                apo_term=apo_error, holo_term=holo_error, off_axis_term=(rms(u-q*v)/scale)**2)


def load_ca(path, sequence):
    from Bio.PDB import MMCIFParser
    from Bio.SeqUtils import seq1
    structure = MMCIFParser(QUIET=True).get_structure('model', path)[0]
    arrays = []
    for chain in 'AB':
        residues = [r for r in structure[chain] if r.id[0] == ' ']
        if len(residues) != 107 or ''.join(seq1(r.resname) for r in residues) != sequence:
            raise ValueError(f'Wrong protein sequence or length in {path}, chain {chain}')
        arrays.append(np.array([r['CA'].coord for r in residues], float))
    return np.concatenate(arrays)


def evaluate(directory, predictions):
    directory, predictions = Path(directory), Path(predictions)
    manifest = json.loads((directory / 'af3_manifest.json').read_text())
    expected = {(s, i) for s in manifest['seeds'] for i in range(manifest['samples_per_seed'])}
    arrays = {}
    paths = {}
    for case in manifest['cases']:
        found = {}
        for path in (predictions / case['name']).glob('seed-*_sample-*/*model.cif'):
            match = re.fullmatch(r'seed-(\d+)_sample-(\d+)', path.parent.name)
            key = tuple(map(int, match.groups()))
            if key in found:
                raise ValueError(f'Duplicate sample {path}')
            found[key] = path
        if set(found) != expected:
            raise ValueError(f"Incomplete samples for {case['name']}, missing {sorted(expected-set(found))}, extra {sorted(set(found)-expected)}")
        key = (case['candidate'], case['state'])
        arrays[key] = {s: np.array([load_ca(found[(s, i)], case['sequence']) for i in range(manifest['samples_per_seed'])]) for s in manifest['seeds']}
        paths[case['name']] = [str(found[k].resolve()) for k in sorted(found)]
    rows = []
    candidates = list(dict.fromkeys(case['candidate'] for case in manifest['cases']))
    for seed in ['all', *manifest['seeds']]:
        def sample(name, state):
            group = arrays[name, state]
            return np.concatenate(list(group.values())) if seed == 'all' else group[seed]
        a, t = sample('WT', 'apo'), sample('WT', 'trp')
        for name in candidates:
            for state in ('ml1', 'trp'):
                rows.append(dict(name=name, ligand=state, seed=seed,
                                 **measure(sample(name, 'apo'), sample(name, state), a, t)))
    output = directory / 'af3_evaluation'
    output.mkdir(exist_ok=False)
    def csv_write(name, records):
        with (output / name).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    csv_write('all_metrics.csv', rows)
    ranked = sorted((r for r in rows if r['name'] != 'WT' and r['ligand'] == 'ml1' and r['seed'] == 'all'), key=lambda r: (r['error_3d'], r['name']))
    csv_write('ranking.csv', [dict(rank=i, **r) for i, r in enumerate(ranked, 1)])
    (output / 'sample_paths.json').write_text(json.dumps(paths, indent=2)+'\n')
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'evaluate'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare(args.directory))
    else:
        if not args.predictions:
            parser.error('evaluate requires --predictions')
        evaluate(args.directory, args.predictions)


if __name__ == '__main__':
    main()
