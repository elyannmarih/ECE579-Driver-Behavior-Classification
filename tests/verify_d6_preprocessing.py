"""Compare the held-out CSV with original D6 recordings after model freezing."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uah-root', action='append', type=Path)
    args = parser.parse_args()
    frozen_path = ROOT / 'results/final_test/frozen_protocol.json'
    if not frozen_path.is_file():
        raise RuntimeError('Freeze both models before inspecting D6.')
    frozen = json.loads(frozen_path.read_text())
    assert frozen['d6_loaded_during_training'] is False
    roots = args.uah_root or []
    if not roots:
        if os.environ.get('UAH_DRIVESET_ROOT'):
            roots.append(Path(os.environ['UAH_DRIVESET_ROOT']))
        roots.extend(p for p in ROOT.parent.iterdir() if p.is_dir() and 'UAH-DRIVESET' in p.name.upper())
    found = {}
    for root in dict.fromkeys(roots):
        for path in root.rglob('RAW_ACCELEROMETERS.txt'):
            session = path.parent.name
            parts = session.split('-')
            if len(parts) < 5 or parts[2] != 'D6':
                continue
            if session in found:
                if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(found[session].read_bytes()).digest():
                    raise ValueError(f'Different copies of D6 session {session}')
            else:
                found[session] = path
    if not found:
        raise FileNotFoundError('Original D6 recordings not found; provide --uah-root.')
    windows, labels, hashes = [], [], []
    discarded = 0
    negative_time_steps = 0
    timestamp_anomalies = []
    for session_number, (session, path) in enumerate(sorted(found.items()), start=1):
        label = session.split('-')[3]
        label = 'NORMAL' if label.startswith('NORMAL') else label
        assert label in {'NORMAL', 'DROWSY', 'AGGRESSIVE'}
        raw = np.loadtxt(path, dtype=np.float64)
        assert raw.ndim == 2 and raw.shape[1] == 11 and np.isfinite(raw).all()
        time_steps = np.diff(raw[:, 0])
        negative_time_steps += int(np.sum(time_steps < 0))
        for index in np.flatnonzero(time_steps < 0):
            timestamp_anomalies.append(dict(session_number=session_number, label=label,
                delta_seconds=float(time_steps[index]), sample_index_before=int(index),
                test_window_index=len(labels) + int(index // 50),
                within_one_window=bool(index // 50 == (index + 1) // 50)))
        count, tail = divmod(len(raw), 50)
        discarded += tail
        windows.append(raw[:count*50, 2:11].reshape(count, 50, 9))
        labels.extend([label] * count)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    rebuilt = np.concatenate(windows)
    frame = pd.read_csv(ROOT / 'data/validation/D6validationdata50.csv')
    stored = np.stack([np.array([line.split() for line in ast.literal_eval(raw)], dtype=np.float64) for raw in frame.data])
    assert rebuilt.shape == stored.shape == (895, 50, 9)
    assert labels == frame.label.str.strip().str.upper().tolist()
    assert np.array_equal(rebuilt, stored), 'Stored D6 windows differ from original recordings.'
    result = dict(verified=True, windows_compared=len(stored), original_sessions=len(found),
                  session_tails_discarded=discarded, max_abs_sensor_difference=float(np.max(np.abs(rebuilt-stored))),
                  labels_match=True, negative_time_steps=negative_time_steps,
                  timestamp_anomalies=timestamp_anomalies,
                  frozen_protocol_sha256=hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
                  raw_sha256_in_chronological_order=hashes)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
