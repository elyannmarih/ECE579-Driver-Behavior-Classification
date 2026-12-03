"""GB window sensitivity with the fixed 30-candidate search on D1-D5 only."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import gradient_boosting_random_search as gb
import random_forest_window_sensitivity as rf_windows
import window_sensitivity as ws

ROOT = gb.ROOT
OUTPUT = gb.OUTPUT / 'window_sensitivity'
FILES = ['lodo_folds.csv', 'confusion_matrix.csv', 'hyperparameter_selection.csv',
         'hyperparameter_inner_scores.csv', 'predictions.csv']
SOURCES = ['src/gradient_boosting_window_sensitivity.py', 'src/gradient_boosting_random_search.py',
           'src/gradient_boosting.py', 'src/random_forest.py', 'src/window_sensitivity.py',
           'src/random_forest_window_sensitivity.py']


def reject_test_access(event, args):
    rf_windows.reject_test_access(event, args)
    if event in ('open', 'os.listdir', 'os.scandir') and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0]).replace('\\', '/').lower()
        if '/results/final_test' in path or '/data/final_models' in path:
            raise PermissionError('Final models and final-test artifacts are excluded.')


def write_json(path, value):
    path.write_text(json.dumps(gb.native(value), indent=2, allow_nan=False)+'\n', encoding='utf-8')


def inputs(built):
    groups = np.array([f'D{int(i)}' for i in built['driver']])
    if set(groups) != set(gb.DRIVERS) or built['samples'].shape[1:] not in ((20,9), (50,9), (70,9)):
        raise ValueError('Expected D1-D5 and 20/50/70 samples by nine channels.')
    X = ws.features_from_windows(built['samples'])
    rf_features = gb.rf.extract_features(built['samples']).to_numpy()
    reordered = X.reshape(-1,9,5).transpose(0,2,1).reshape(-1,45)
    np.testing.assert_allclose(reordered, rf_features, rtol=1e-12, atol=1e-12)
    return pd.DataFrame(X, columns=gb.original_gb.feature_names()), built['label'], groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, choices=range(1,7), default=6)
    parser.add_argument('--uah-root', action='append')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not out.is_relative_to(ROOT / 'results') or out == gb.OUTPUT:
        parser.error('Use a separate output directory under results/.')
    if out.exists() and any(out.iterdir()) and not args.resume:
        parser.error('Output exists; use --resume for an unchanged run.')
    sys.addaudithook(reject_test_access)
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(drivers=gb.DRIVERS, window_seconds=[2,5,7], candidate_count=30,
                candidates=gb.candidates(), search_space=gb.SEARCH_SPACE, random_state=42,
                outer_folds=5, inner_folds=4, new_inner_fits=1200, new_refits=10,
                feature_names=gb.original_gb.feature_names(), class_order=gb.LABELS,
                selection_rule='Maximum mean inner macro-F1; first sampled candidate breaks ties.',
                five_second_reference_reused=True, d6_used=False,
                final_window_seconds=5, final_models_changed=False,
                source_sha256_lf={p: gb.source_digest(ROOT / p) for p in SOURCES},
                reference_sha256={p: gb.digest(gb.OUTPUT / p) for p in FILES+['summary.json','search_manifest.json']})
    manifest = out / 'protocol.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError('Source, candidates or reference changed; cannot resume.')
    else:
        write_json(manifest, plan)
        write_json(out / 'environment.json', dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                   jobs=args.jobs, **{k:v for k,v in ws.hardware_info().items() if k in
                   ['python_version','numpy_version','pandas_version','sklearn_version','platform','cpu','cpu_count','git_commit']}))
    # Independently verify the existing five-second study before reusing it.
    runpy.run_path(str(ROOT / 'tests/verify_gradient_boosting_random_search.py'))['verify']()
    windows, verification = ws.prepare_dataset(args.uah_root)
    found = ws.find_accelerometer_files(ws.dataset_roots(args.uah_root))
    raw = {f'D{d}/{s}/RAW_ACCELEROMETERS.txt': gb.digest(p) for (d,s),p in sorted(found.items())}
    rf_plan = json.loads((rf_windows.OUTPUT / 'protocol.json').read_text())
    if raw != rf_plan['raw_sha256']:
        raise ValueError('Raw recordings differ from the RF window study.')
    write_json(out / 'preprocessing_verification.json', dict(**verification, raw_sha256=raw))
    sessions=[]
    for seconds in [2,5,7]:
        sessions.append(windows[seconds]['session_counts'].assign(window_seconds=seconds))
        existing = pd.read_csv(rf_windows.OUTPUT / f'{seconds}s/predictions.csv')
        expected_groups = np.array([f'D{int(i)}' for i in windows[seconds]['driver']])
        assert np.array_equal(existing.driver, expected_groups)
        assert np.array_equal(existing.y_true, windows[seconds]['label'])
    pd.concat(sessions, ignore_index=True).to_csv(out / 'session_window_counts.csv', index=False)
    ref = out / '5s'
    ref.mkdir(exist_ok=True)
    for name in FILES:
        if (ref/name).exists():
            assert gb.digest(ref/name) == plan['reference_sha256'][name]
        else:
            shutil.copyfile(gb.OUTPUT/name, ref/name)
    write_json(ref/'run.json', dict(window_seconds=5,n_windows=5316,fits=0,runtime_seconds=0,reused_reference=True))
    for seconds in (7,2):
        folder = out/f'{seconds}s'
        if (folder/'run.json').exists():
            print(f'{seconds}s already complete; preserving checkpoint.',flush=True)
            continue
        folder.mkdir(exist_ok=True)
        started=time.perf_counter()
        X,y,groups=inputs(windows[seconds])
        print(f'GB {seconds}s: {len(y)} windows, 30 fixed candidates, nested D1-D5 validation.',flush=True)
        outputs=gb.evaluate(X,y,groups,jobs=args.jobs,verbose=2,checkpoint=folder)
        gb.write_frames(folder,*outputs)
        pred=pd.DataFrame(outputs[3])
        cm=confusion_matrix(pred.y_true,pred.y_pred,labels=gb.LABELS)
        pd.DataFrame(cm,index=['Actual '+c for c in gb.LABELS],columns=['Predicted '+c for c in gb.LABELS]).to_csv(folder/'confusion_matrix.csv')
        write_json(folder/'run.json',dict(window_seconds=seconds,n_windows=len(y),fits=605,
                   runtime_seconds=time.perf_counter()-started,reused_reference=False))
    rows,frames=[],[]
    for seconds in (2,5,7):
        folder=out/f'{seconds}s'
        folds=pd.read_csv(folder/'lodo_folds.csv').assign(window_seconds=seconds)
        frames.append(folds)
        row=json.loads((folder/'run.json').read_text())
        for metric in ['accuracy','precision','recall','macro_f1']:
            row[metric+'_mean']=float(folds[metric].mean())
            row[metric+'_std']=float(folds[metric].std(ddof=1))
        rows.append(row)
    comparison=pd.DataFrame(rows)
    combined=pd.concat(frames,ignore_index=True)
    comparison.to_csv(out/'comparison_table.csv',index=False)
    combined.to_csv(out/'per_driver_results.csv',index=False)
    baseline=combined[combined.window_seconds==5].set_index('driver').macro_f1
    differences=[]
    for seconds in (2,7):
        delta=combined[combined.window_seconds==seconds].set_index('driver').macro_f1-baseline
        differences.extend(dict(window_seconds=seconds,driver=d,macro_f1_minus_5s=float(v)) for d,v in delta.items())
    pd.DataFrame(differences).to_csv(out/'paired_differences.csv',index=False)
    summary=dict(d6_used=False,final_models_changed=False,new_fits=1210,five_second_reference_reused=True,
                 protocol_sha256=gb.digest(manifest),results=rows,paired_differences=differences)
    write_json(out/'summary.json',summary)
    report='GB window sensitivity: 30 candidates, nested validation on D1-D5.\nFive-second results reused unchanged; D6 and final models excluded.\n\n'+comparison.to_string(index=False)+'\n'
    (out/'report.txt').write_text(report,encoding='utf-8')
    print(report,flush=True)


if __name__=='__main__':
    main()
