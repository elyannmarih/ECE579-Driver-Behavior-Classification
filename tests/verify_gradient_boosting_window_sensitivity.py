"""Reconstruct all window-study selections and scores without fitting or D6."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import gradient_boosting_window_sensitivity as study
import gradient_boosting_random_search as gb
import window_sensitivity as ws


def parameter_equal(actual,expected):
    if expected is None:
        return actual=='' or pd.isna(actual)
    if isinstance(expected,(int,float)):
        return np.isclose(float(actual),expected,rtol=1e-12,atol=1e-14)
    return str(actual)==str(expected)


def main():
    sys.addaudithook(study.reject_test_access)
    out=study.OUTPUT
    plan=json.loads((out/'protocol.json').read_text())
    summary=json.loads((out/'summary.json').read_text())
    prep=json.loads((out/'preprocessing_verification.json').read_text())
    assert plan['drivers']==gb.DRIVERS and plan['candidates']==gb.candidates()
    assert plan['candidate_count']==30 and summary['new_fits']==1210
    assert not plan['d6_used'] and not summary['d6_used'] and not summary['final_models_changed']
    assert plan['final_window_seconds']==5 and summary['five_second_reference_reused']
    assert summary['protocol_sha256']==gb.digest(out/'protocol.json')
    for file,digest in plan['source_sha256_lf'].items():
        assert gb.source_digest(ROOT/file)==digest
    for file,digest in plan['reference_sha256'].items():
        assert gb.digest(gb.OUTPUT/file)==digest
    windows,verification=ws.prepare_dataset()
    assert verification['exact_match'] and verification['windows_compared']==5316
    found=ws.find_accelerometer_files(ws.dataset_roots())
    raw={f'D{d}/{s}/RAW_ACCELEROMETERS.txt':gb.digest(p) for (d,s),p in sorted(found.items())}
    assert raw==prep['raw_sha256']
    comparison=pd.read_csv(out/'comparison_table.csv').set_index('window_seconds')
    frames=[];class_rows=[];pred_count=0
    for seconds in (2,5,7):
        folder=out/f'{seconds}s'
        folds=pd.read_csv(folder/'lodo_folds.csv',keep_default_na=False)
        pred=pd.read_csv(folder/'predictions.csv')
        selection=pd.read_csv(folder/'hyperparameter_selection.csv',keep_default_na=False)
        inner=pd.read_csv(folder/'hyperparameter_inner_scores.csv',keep_default_na=False)
        rf_pred=pd.read_csv(study.rf_windows.OUTPUT/f'{seconds}s/predictions.csv')
        assert len(pred)=={2:13308,5:5316,7:3791}[seconds]
        assert pred[['driver','row','y_true']].equals(rf_pred[['driver','row','y_true']])
        assert len(folds)==5 and len(selection)==150 and len(inner)==600
        total=np.zeros((3,3),dtype=int);all_metrics=[]
        for driver in gb.DRIVERS:
            p=pred[pred.driver==driver];mask=windows[seconds]['driver']==int(driver[1:])
            assert p.row.tolist()==list(range(mask.sum()))
            assert p.y_true.tolist()==windows[seconds]['label'][mask].tolist()
            cm=np.zeros((3,3),dtype=int)
            for truth,guess in zip(p.y_true,p.y_pred):
                cm[gb.LABELS.index(truth),gb.LABELS.index(guess)]+=1
            total+=cm
            tp=np.diag(cm);support=cm.sum(1);count=cm.sum(0)
            precision=np.divide(tp,count,out=np.zeros(3),where=count!=0)
            recall=tp/support;f1=2*tp/(support+count)
            metrics=dict(accuracy=tp.sum()/cm.sum(),precision=precision.mean(),recall=recall.mean(),macro_f1=f1.mean())
            all_metrics.append(metrics)
            fold=folds[folds.driver==driver].iloc[0]
            assert fold.n_test==len(p) and fold.n_train==len(pred)-len(p)
            for k,v in metrics.items():assert abs(fold[k]-v)<1e-12
            for i,label in enumerate(gb.LABELS):
                assert abs(fold['f1_'+label.lower()]-f1[i])<1e-12
                class_rows.append(dict(window_seconds=seconds,driver=driver,label=label,
                                  support=int(support[i]),precision=precision[i],recall=recall[i],f1=f1[i]))
            candidates=selection[selection.held_out_driver==driver].sort_values('candidate')
            assert candidates.candidate.tolist()==list(range(30))
            scores=inner[inner.held_out_driver==driver]
            for i,params in enumerate(gb.candidates()):
                subset=scores[scores.candidate==i];row=candidates.iloc[i]
                assert len(subset)==4 and set(subset.inner_val_driver)==set(gb.DRIVERS)-{driver}
                assert abs(subset.macro_f1.mean()-row.mean_inner_macro_f1)<1e-12
                for k,v in params.items():
                    assert parameter_equal(row[k],v)
                    assert all(parameter_equal(x,v) for x in subset[k])
            winner=candidates.iloc[np.argmax(candidates.mean_inner_macro_f1.to_numpy())]
            assert candidates.selected.sum()==1 and winner.selected
            assert fold.selected_candidate==winner.candidate
            assert abs(fold.inner_macro_f1-winner.mean_inner_macro_f1)<1e-12
            for k,v in gb.candidates()[int(winner.candidate)].items():assert parameter_equal(fold[k],v)
        saved=pd.read_csv(folder/'confusion_matrix.csv',index_col=0)
        assert saved.index.tolist()==['Actual '+c for c in gb.LABELS]
        assert saved.columns.tolist()==['Predicted '+c for c in gb.LABELS]
        np.testing.assert_array_equal(total,saved.to_numpy())
        metrics=pd.DataFrame(all_metrics)
        recorded=next(r for r in summary['results'] if r['window_seconds']==seconds)
        assert recorded['n_windows']==len(pred)==comparison.loc[seconds,'n_windows']
        assert recorded['fits']==(0 if seconds==5 else 605)
        for metric in metrics:
            for suffix,value in [('mean',metrics[metric].mean()),('std',metrics[metric].std(ddof=1))]:
                key=metric+'_'+suffix
                assert abs(value-comparison.loc[seconds,key])<1e-12
                assert abs(value-recorded[key])<1e-12
        if seconds==5:
            for file in study.FILES:assert gb.digest(folder/file)==plan['reference_sha256'][file]
        frames.append(folds.assign(window_seconds=seconds));pred_count+=len(pred)
    combined=pd.concat(frames,ignore_index=True)
    recorded=pd.read_csv(out/'per_driver_results.csv',keep_default_na=False)
    pd.testing.assert_frame_equal(combined,recorded,check_dtype=False)
    delta=pd.read_csv(out/'paired_differences.csv')
    assert len(delta)==10
    for row in delta.itertuples():
        a=combined[(combined.driver==row.driver)&(combined.window_seconds==row.window_seconds)].macro_f1.iloc[0]
        b=combined[(combined.driver==row.driver)&(combined.window_seconds==5)].macro_f1.iloc[0]
        assert abs(a-b-row.macro_f1_minus_5s)<1e-12
    counts=pd.read_csv(out/'session_window_counts.csv')
    rf_counts=pd.read_csv(study.rf_windows.OUTPUT/'session_window_counts.csv')
    columns=['window_seconds','driver','session','label','n_rows','n_windows','n_discarded','window_samples']
    pd.testing.assert_frame_equal(counts[columns].sort_values(columns[:3]).reset_index(drop=True),
                                  rf_counts[columns].sort_values(columns[:3]).reset_index(drop=True))
    pd.DataFrame(class_rows).to_csv(out/'per_class_metrics.csv',index=False)
    result=dict(verified=True,predictions_checked=pred_count,inner_scores_checked=1800,
                candidate_records_checked=450,raw_files_checked=35,five_second_reference_byte_identical=True,
                same_rf_test_rows=True,same_rf_session_counts=True,d6_accessed=False)
    study.write_json(out/'verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
