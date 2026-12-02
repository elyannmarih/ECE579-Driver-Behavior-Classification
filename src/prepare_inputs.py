"""Create the existing 50-sample input format directly from UAH-DriveSet v1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import window_sensitivity as ws

ROOT = Path(__file__).resolve().parents[1]
FINAL_SESSIONS = (
    '20151217162714-26km-D6-NORMAL-MOTORWAY',
    '20151217164730-25km-D6-DROWSY-MOTORWAY',
    '20151221112434-17km-D6-NORMAL-SECONDARY',
    '20151221113846-16km-D6-DROWSY-SECONDARY',
    '20151221120051-26km-D6-AGGRESSIVE-MOTORWAY',
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_frozen_models(protocol_path, model_dir):
    protocol = json.loads(Path(protocol_path).read_text())
    if (protocol.get('d6_loaded_during_training') is not False
            or protocol.get('window_samples') != 50
            or protocol.get('train_drivers') != [f'D{i}' for i in range(1, 6)]):
        raise ValueError('Expected a development-only frozen five-second protocol.')
    for name in ('random_forest', 'gradient_boosting'):
        if sha256(Path(model_dir) / f'{name}.pkl') != protocol['model_sha256'][name]:
            raise ValueError(f'Frozen checkpoint mismatch: {name}')
    return sha256(protocol_path)


def discover(roots, split):
    allowed = set(range(1, 6)) if split == 'development' else {6}
    found = {}
    for root in roots:
        for directory, dirs, files in os.walk(root):
            tokens = Path(directory).name.split('-')
            current = tokens[2] if len(tokens) >= 3 else Path(directory).name
            if current in {f'D{i}' for i in range(1, 7)} and int(current[1:]) not in allowed:
                dirs[:] = []
                continue
            dirs[:] = [d for d in dirs if not (
                (d in {f'D{i}' for i in range(1, 7)} and int(d[1:]) not in allowed)
                or any(f'-D{i}-' in d for i in range(1, 7) if i not in allowed))]
            if 'RAW_ACCELEROMETERS.txt' not in files or len(tokens) < 5:
                continue
            if tokens[2] not in {f'D{i}' for i in allowed}:
                continue
            key = (int(tokens[2][1:]), Path(directory).name)
            path = Path(directory) / 'RAW_ACCELEROMETERS.txt'
            if key in found:
                raise ValueError(f'Duplicate session: {key}')
            found[key] = path
    expected = ({(d, s) for d, sessions in ws.EXPECTED_SESSIONS.items() for s in sessions}
                if split == 'development' else {(6, s) for s in FINAL_SESSIONS})
    if set(found) != expected:
        raise ValueError(f'Session manifest mismatch: missing={sorted(expected-set(found))}, extra={sorted(set(found)-expected)}')
    return found


def session_rows(path, session):
    lines = Path(path).read_text(encoding='utf-8').splitlines(keepends=True)
    tokens = [line.split() for line in lines]
    if not tokens or any(len(row) != 11 for row in tokens):
        raise ValueError(f'Expected eleven columns per observation: {session}')
    raw = np.asarray(tokens, dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError(f'Non-finite observation: {session}')
    label = session.split('-')[3]
    label = 'NORMAL' if label in ('NORMAL', 'NORMAL1', 'NORMAL2') else label
    if label not in ws.LABELS:
        raise ValueError(f'Unknown behavior: {session}')
    count, tail = divmod(len(tokens), 50)
    # Preserve source numeric tokens, original sample order, and the legacy
    # sample-string format. Timestamps/activation flags are excluded.
    samples = [line.split(maxsplit=2)[2] for line in lines[:count*50]]
    rows = [{'data': repr(samples[i:i+50]), 'label': label}
            for i in range(0, len(samples), 50)]
    info = dict(session=session, label=label, n_rows=len(raw), n_windows=count,
                discarded=tail, negative_time_steps=int((np.diff(raw[:, 0]) < 0).sum()),
                raw_sha256=sha256(path))
    return rows, info


def generate(roots, output_dir, split='development', protocol_path=None, model_dir=None):
    frozen_hash = None
    if split == 'final':
        # Check before discovering or reading any held-out recording.
        frozen_hash = require_frozen_models(protocol_path, model_dir)
    elif split != 'development':
        raise ValueError('Unknown split')
    output_dir = Path(output_dir)
    drivers = range(1, 6) if split == 'development' else [6]
    destination = output_dir / ('train' if split == 'development' else 'validation')
    suffix = 'traindata50.csv' if split == 'development' else 'validationdata50.csv'
    paths = {d: destination / f'D{d}{suffix}' for d in drivers}
    manifest = output_dir / f'preprocessing_{split}.json'
    if any(path.exists() for path in [*paths.values(), manifest]):
        raise FileExistsError('Output exists; use a new --output-dir. Existing inputs are never overwritten.')
    found = discover(roots, split)
    frames, sessions = {}, []
    expected_counts = ws.EXPECTED_WINDOW_COUNTS if split == 'development' else {6: 895}
    for driver in drivers:
        rows = []
        for d, session in sorted(found):
            if d != driver:
                continue
            part, info = session_rows(found[(d, session)], session)
            rows.extend(part)
            sessions.append(dict(driver=driver, **info))
        frame = pd.DataFrame(rows, columns=['data', 'label'])
        if len(frame) != expected_counts[driver]:
            raise ValueError(f'Unexpected window count for D{driver}: {len(frame)}')
        frames[driver] = frame
    destination.mkdir(parents=True, exist_ok=True)
    for driver, frame in frames.items():
        with paths[driver].open('x', encoding='utf-8', newline='') as stream:
            frame.to_csv(stream, index=False, lineterminator='\r\n')
    result = dict(split=split, samples_per_window=50, channels=9,
                  n_windows=sum(map(len, frames.values())), sessions=sessions,
                  frozen_protocol_sha256=frozen_hash,
                  output_sha256={path.relative_to(output_dir).as_posix(): sha256(path) for path in paths.values()})
    with manifest.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--uah-root', action='append')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'data')
    p.add_argument('--split', choices=['development', 'final'], default='development')
    p.add_argument('--frozen-protocol', type=Path, default=ROOT / 'results/final_test/frozen_protocol.json')
    p.add_argument('--model-dir', type=Path, default=ROOT / 'data/final_models')
    args = p.parse_args()
    result = generate(ws.dataset_roots(args.uah_root), args.output_dir, args.split,
                      args.frozen_protocol, args.model_dir)
    print(json.dumps({k: result[k] for k in ('split', 'n_windows', 'output_sha256')}, indent=2))


if __name__ == '__main__':
    main()

