"""Select GB on D1-D5 with 30 candidates, freeze it, then evaluate on D6.

The archived RF model is unchanged. Prior six-setting GB results are retained
in results/final_test; this experiment records that D6 was previously evaluated.
"""
import argparse
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.metrics import confusion_matrix

import final_test as previous
import gradient_boosting_random_search as gb
import random_forest as rf

ROOT = previous.ROOT
OUTPUT = ROOT / 'results/final_test_random_search'
MODELS = ROOT / 'data/final_models_random_search'
SOURCES = ['src/final_test_random_search.py', 'src/gradient_boosting_random_search.py',
           'src/gradient_boosting.py', 'src/random_forest.py', 'src/final_test.py']


def sources():
    return {p: previous.digest(ROOT / p, source=True) for p in SOURCES}


def guard_training(model_dir):
    data = (ROOT / 'data').resolve()
    allowed = {(data / 'train' / f'{d}traindata50.csv').resolve() for d in gb.DRIVERS}
    opened = set()

    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, Path)):
            path = Path(args[0]).resolve()
            if path.is_relative_to(data) and not path.is_relative_to(model_dir.resolve()):
                if path not in allowed:
                    raise PermissionError(f'Training cannot access {path}')
                opened.add(path.relative_to(ROOT).as_posix())
    sys.addaudithook(audit)
    return opened


def train(output, model_dir, jobs):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose an empty output directory; saved runs are preserved.')
    if model_dir.exists() and any(model_dir.iterdir()):
        raise FileExistsError('Choose an empty model directory.')
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    opened = guard_training(model_dir)
    manifest = dict(created_at_utc=previous.now(), train_drivers=gb.DRIVERS,
                    candidates=gb.candidates(), n_candidates=30, selection_folds=5,
                    expected_fits=151, random_state=42, search_space=gb.SEARCH_SPACE,
                    selection_rule='Maximum mean D1-D5 LODO macro-F1; first sampled candidate breaks ties.',
                    prior_d6_evaluation=True, d6_used_for_selection=False,
                    source_sha256_lf=sources(), versions=previous.versions())
    previous.write_json(output / 'search_manifest.json', manifest)
    started = time.perf_counter()
    X, y, groups, paths = gb.load_development()
    search = gb.make_search(jobs, verbose=1)
    print('Selecting GB: 30 fixed candidates x 5 driver folds; D6 access blocked.', flush=True)
    with parallel_backend('loky', inner_max_num_threads=1):
        search.fit(X, y, groups=groups)
    assert gb.native(search.cv_results_['params']) == manifest['candidates']
    selections, scores = [], []
    for i, params in enumerate(manifest['candidates']):
        selections.append(dict(candidate=i, **params,
                               mean_macro_f1=float(search.cv_results_['mean_test_score'][i]),
                               selected=i == search.best_index_))
        for split, driver in enumerate(sorted(set(groups))):
            scores.append(dict(candidate=i, validation_driver=driver,
                               macro_f1=float(search.cv_results_[f'split{split}_test_score'][i])))
    pd.DataFrame(selections).to_csv(output / 'gb_selection.csv', index=False)
    pd.DataFrame(scores).to_csv(output / 'gb_validation_scores.csv', index=False)
    model_path = model_dir / 'gradient_boosting.pkl'
    with model_path.open('wb') as stream:
        pickle.dump(search.best_estimator_, stream, protocol=pickle.HIGHEST_PROTOCOL)
    protocol = dict(**manifest, frozen_at_utc=previous.now(), n_train=len(y),
                    selected_candidate=int(search.best_index_),
                    selected_parameters=gb.native(search.best_params_),
                    selection_macro_f1=float(search.best_score_),
                    feature_names=list(X.columns), window_samples=50,
                    input_sha256={p.relative_to(ROOT).as_posix(): previous.digest(p) for p in paths},
                    data_files_opened=sorted(opened), model_sha256=previous.digest(model_path),
                    manifest_sha256=previous.digest(output / 'search_manifest.json'),
                    training_runtime_seconds=time.perf_counter()-started)
    previous.write_json(output / 'frozen_protocol.json', protocol)
    print(f'Frozen GB: {protocol["selected_parameters"]}', flush=True)
    print(f'Selection macro-F1: {search.best_score_:.6f}; D6 not loaded.', flush=True)


def evaluate(output, model_dir):
    if (output / 'evaluation_started.json').exists():
        raise FileExistsError('Evaluation already started; verify the saved run instead.')
    import json
    protocol = json.loads((output / 'frozen_protocol.json').read_text())
    if protocol['source_sha256_lf'] != sources() or protocol['versions'] != previous.versions():
        raise ValueError('Frozen source or environment changed.')
    for path, expected in protocol['input_sha256'].items():
        assert previous.digest(ROOT / path) == expected
    old = json.loads((previous.OUTPUT / 'frozen_protocol.json').read_text())
    assert old['input_sha256'] == protocol['input_sha256']
    models = {}
    for name, path, expected in [
        ('gradient_boosting', model_dir / 'gradient_boosting.pkl', protocol['model_sha256']),
        ('random_forest', previous.MODEL_DIR / 'random_forest.pkl', old['model_sha256']['random_forest'])]:
        assert previous.digest(path) == expected
        with path.open('rb') as stream:
            models[name] = pickle.load(stream)
    assert all(models['gradient_boosting'].get_params()[k] == v
               for k, v in protocol['selected_parameters'].items())
    previous.write_json(output / 'evaluation_started.json',
                        dict(started_at_utc=previous.now(),
                             frozen_protocol_sha256=previous.digest(output / 'frozen_protocol.json')))
    x_rf, x_gb, y = previous.load_test()
    pred = pd.DataFrame(dict(driver='D6', row=np.arange(len(y)), y_true=y))
    metrics, per_class = {}, []
    for name, X in [('random_forest', x_rf), ('gradient_boosting', x_gb)]:
        values = models[name].predict(X)
        pred[name] = values
        metrics[name] = rf.classification_scores(y, values)
        cm = confusion_matrix(y, values, labels=gb.LABELS)
        pd.DataFrame(cm, index=['Actual '+c for c in gb.LABELS],
                     columns=['Predicted '+c for c in gb.LABELS]).to_csv(output / f'{name}_confusion_matrix.csv')
        for i, label in enumerate(gb.LABELS):
            tp, support, count = int(cm[i,i]), int(cm[i,:].sum()), int(cm[:,i].sum())
            per_class.append(dict(model=name, label=label, support=support,
                                  precision=tp/count if count else 0., recall=tp/support,
                                  f1=2*tp/(support+count)))
    archived = pd.read_csv(previous.OUTPUT / 'predictions.csv')
    assert np.array_equal(pred[['y_true', 'random_forest']], archived[['y_true', 'random_forest']])
    pred.to_csv(output / 'predictions.csv', index=False)
    pd.DataFrame(per_class).to_csv(output / 'per_class.csv', index=False)
    summary = dict(evaluated_at_utc=previous.now(), test_driver='D6', n_test=len(y),
                   n_train=protocol['n_train'], class_order=gb.LABELS,
                   class_counts={c: int(np.sum(y == c)) for c in gb.LABELS}, metrics=metrics,
                   selected_parameters=dict(random_forest=old['selected_parameters']['random_forest'],
                                            gradient_boosting=protocol['selected_parameters']),
                   frozen_protocol_sha256=previous.digest(output / 'frozen_protocol.json'),
                   test_input_sha256=previous.digest(previous.TEST_PATH),
                   rf_model_sha256=old['model_sha256']['random_forest'],
                   archived_rf_predictions_sha256=previous.digest(previous.OUTPUT / 'predictions.csv'),
                   prior_d6_evaluation=True, d6_used_for_selection=False,
                   interpretation='D6 was previously evaluated with six-setting GB. The revised GB search '
                   'uses D1-D5 only, with parameters frozen before reevaluation. RF is unchanged. '
                   'No adjustments based on this D6 result; one driver provides no across-driver SD.')
    previous.write_json(output / 'summary.json', summary)
    lines = ['D6 final comparison: 30-candidate selection per model', summary['interpretation'], '']
    for name, m in metrics.items():
        lines.append(f'{name}: accuracy={m["accuracy"]:.6f}, macro-F1={m["macro_f1"]:.6f}')
    (output / 'report.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['train', 'evaluate'])
    parser.add_argument('--jobs', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--model-dir', type=Path, default=MODELS)
    args = parser.parse_args()
    out, model_dir = args.output_dir.resolve(), args.model_dir.resolve()
    if not out.is_relative_to(ROOT / 'results') or not model_dir.is_relative_to(ROOT / 'data'):
        parser.error('Output must be in results/ and models in data/.')
    if args.phase == 'train':
        train(out, model_dir, args.jobs)
    else:
        evaluate(out, model_dir)


if __name__ == '__main__':
    main()
