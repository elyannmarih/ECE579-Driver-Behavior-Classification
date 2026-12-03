"""Plot the verified RF/GB window studies with 30 candidates per model."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'results/ensemble_comparison/window_sensitivity'
SOURCES={'Random Forest':ROOT/'results/random_forest/window_sensitivity',
         'Gradient Boosting':ROOT/'results/gradient_boosting_random_search/window_sensitivity'}
COLORS={'Random Forest':'#3B82F6','Gradient Boosting':'#E77B24'}


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    frames={name:pd.read_csv(folder/'comparison_table.csv').sort_values('window_seconds') for name,folder in SOURCES.items()}
    folds={name:pd.read_csv(folder/'per_driver_results.csv') for name,folder in SOURCES.items()}
    for name,folder in SOURCES.items():
        assert json.loads((folder/'verification.json').read_text())['verified']
        assert frames[name].window_seconds.tolist()==[2,5,7]
        assert frames[name].n_windows.tolist()==[13308,5316,3791]
    rf_plan=json.loads((SOURCES['Random Forest']/'protocol.json').read_text())
    gb_plan=json.loads((SOURCES['Gradient Boosting']/'protocol.json').read_text())
    assert rf_plan['candidates_per_fold']==gb_plan['candidate_count']==30
    assert not rf_plan['d6_used'] and not gb_plan['d6_used']
    comparison=pd.concat([f.assign(model=n) for n,f in frames.items()],ignore_index=True)
    comparison.to_csv(OUTPUT/'comparison_table.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(7.5,4.8),dpi=180)
    for (name,f),offset in zip(frames.items(),[-.06,.06]):
        ax.errorbar(f.window_seconds+offset,f.macro_f1_mean,yerr=f.macro_f1_std,
                    marker='o',capsize=5,color=COLORS[name],label=name)
    ax.set(xlabel='Window length (seconds)',ylabel='Macro-F1',ylim=(0,1),xticks=[2,5,7],
           title='D1–D5: mean macro-F1 ± sample SD')
    ax.legend(frameon=False,fontsize=11)
    ax.grid(axis='y',color='#e4e7eb',linewidth=.6)
    fig.tight_layout()
    fig.savefig(OUTPUT/'model_window_comparison.png')
    # The deck uses a smaller image box than the report; retain readable labels.
    ax.set_title('Mean macro-F1 ± SD across D1–D5', fontsize=16)
    ax.set_xlabel('Window length (seconds)', fontsize=16)
    ax.set_ylabel('Macro-F1', fontsize=16)
    ax.tick_params(labelsize=14)
    ax.legend(frameon=False,fontsize=13,loc='upper left')
    fig.tight_layout()
    fig.savefig(OUTPUT/'model_window_comparison_slide.png')
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(7.5,6),dpi=180,sharex=True,sharey=True)
    colors=['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9']
    for ax,(name,f) in zip(axes,folds.items()):
        for driver,color in zip(['D1','D2','D3','D4','D5'],colors):
            rows=f[f.driver==driver].sort_values('window_seconds')
            assert rows.window_seconds.tolist()==[2,5,7]
            ax.plot(rows.window_seconds,rows.macro_f1,marker='o',color=color,label=driver)
        ax.set(title=name,ylabel='Macro-F1',ylim=(0,1),xticks=[2,5,7])
        ax.grid(axis='y',alpha=.15)
    axes[-1].set_xlabel('Window length (seconds)')
    axes[-1].legend(ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.24))
    fig.suptitle('Window-size sensitivity: 30 configurations per model')
    fig.tight_layout()
    fig.savefig(OUTPUT/'per_driver_model_comparison.png')
    plt.close(fig)
    lines=['# Window-size comparison: 30 candidates per ensemble','',
           'Nested driver validation on D1-D5; five-second results are reused unchanged. '
           'D6 is excluded and final models retain five-second windows.','',
           '| Model | Window | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) |','|---|---:|---:|---:|']
    for row in comparison.itertuples():
        lines.append(f'| {row.model} | {row.window_seconds} s | {row.accuracy_mean:.4f} ± {row.accuracy_std:.4f} '
                     f'| {row.macro_f1_mean:.4f} ± {row.macro_f1_std:.4f} |')
    lines+=['','SD is sample standard deviation across five drivers, not a confidence interval. '
            'Model selection is repeated inside each outer training fold for each window length.']
    (OUTPUT/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(comparison[['model','window_seconds','macro_f1_mean','macro_f1_std']].to_string(index=False))


if __name__=='__main__':main()
