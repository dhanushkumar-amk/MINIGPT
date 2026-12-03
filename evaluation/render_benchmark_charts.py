"""Render reproducible PNG/SVG benchmark figures from saved measurements only."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path('evaluation/results')
OUT=Path('docs/assets')
BLUE,TEAL,AMBER,RED,GRAY='#2563eb','#0f766e','#b45309','#b91c1c','#64748b'
LABELS={
    'cpu_fp32':'FP32','cpu_int8':'INT8','cpu_int4':'INT4',
    'cuda_fp32_cached':'FP32 / cached manual','cuda_fp32_uncached':'FP32 / no KV cache',
    'cuda_fp32_sdpa':'FP32 / SDPA','cuda_fp16':'FP16 / cached manual',
}
FIGURES=[]


def read(relative):
    return json.loads((ROOT/relative).read_text(encoding='utf8'))


def title(fig,heading,scope):
    fig.suptitle(heading,fontsize=15,fontweight='bold',color='#0f172a')
    fig.supxlabel(scope,fontsize=9,color=GRAY)


def save(fig,name,sources):
    files={}
    for extension in ('png','svg'):
        path=OUT/f'{name}.{extension}'
        metadata={'Date':None,'Creator':'MiniGPT benchmark renderer'} if extension=='svg' else {'Software':'MiniGPT benchmark renderer'}
        fig.savefig(path,dpi=200,metadata=metadata,facecolor='white')
        files[extension]=dict(path=path.as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    FIGURES.append(dict(name=name,sources=[(ROOT/source).as_posix() for source in sources],files=files))
    plt.close(fig)


def bars(axis,labels,values,color=BLUE,horizontal=False,fmt='%.1f'):
    plotted=axis.barh(labels,values,color=color,height=.62) if horizontal else axis.bar(labels,values,color=color,width=.6)
    axis.bar_label(plotted,fmt=fmt,padding=4,fontsize=9)
    if horizontal:
        axis.set_xlim(0,max(values)*1.28);axis.invert_yaxis();axis.grid(axis='x')
    else:
        axis.set_ylim(0,max(values)*1.23);axis.grid(axis='y')
    return plotted


def performance(phase):
    rows=phase['inference'];source=['phase17/benchmark.json']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for axis,device,color in zip(axes,('cpu','cuda'),(BLUE,TEAL)):
        group=[r for r in rows if r['device']==device]
        bars(axis,[LABELS[r['variant']] for r in group],[r['aggregate_tokens_per_second'] for r in group],color,True)
        axis.set_title('CPU / four threads' if device=='cpu' else 'CUDA / RTX 3050')
        axis.set_xlabel('Output tokens per second (higher is better)')
    title(fig,'Inference throughput by device and backend','Phase 17 medium SFT checkpoint | fixed prompt, 24 output tokens, 20 measured runs, two warmups')
    save(fig,'inference_throughput',source)

    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for axis,device,color in zip(axes,('cpu','cuda'),(BLUE,TEAL)):
        group=[r for r in rows if r['device']==device]
        values=[np.array([sample['latency_seconds']*1000 for sample in row['samples']]) for row in group]
        assert all(len(value)==phase['inference'][0]['measured_runs'] for value in values)
        plot=axis.boxplot(values,patch_artist=True,whis=(5,95),showfliers=False,widths=.45,
            medianprops=dict(color='#0f172a',linewidth=2))
        for box in plot['boxes']:box.set(facecolor=color,alpha=.22)
        rng=np.random.default_rng(42)
        for index,value in enumerate(values,start=1):
            axis.scatter(index+rng.uniform(-.12,.12,len(value)),value,color=color,s=13,alpha=.5,zorder=3)
        axis.scatter(range(1,len(values)+1),[np.percentile(v,95) for v in values],marker='D',s=30,color=AMBER,zorder=4)
        axis.set_xticks(range(1,len(group)+1),[LABELS[r['variant']].replace(' / ','\n') for r in group])
        axis.set_title('CPU' if device=='cpu' else 'CUDA / RTX 3050')
        axis.set_ylabel('End-to-end direct generation (ms)');axis.set_ylim(bottom=0);axis.grid(axis='y')
    axes[0].legend(handles=[Line2D([],[],color=BLUE,marker='o',linestyle='',label='Individual run'),
        Line2D([],[],color='#0f172a',label='Median'),Line2D([],[],color=AMBER,marker='D',linestyle='',label='P95')],fontsize=8,loc='upper left')
    title(fig,'Latency distribution: every measured run','Boxes: P25-P75 | whiskers: P5-P95 | 20 samples per method; tail estimates are coarse, not confidence intervals')
    save(fig,'latency_distribution',source)

    fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout='constrained',sharey=True)
    names=[r['device'].upper()+' | '+LABELS[r['variant']] for r in rows]
    colors=[BLUE if r['device']=='cpu' else TEAL for r in rows]
    for axis,metric,label in zip(axes,('ttft_seconds','tpot_seconds'),('Time to first token / P50','Time per output token / P50')):
        values=[r[metric]['p50']*1000 for r in rows]
        axis.barh(range(len(rows)),values,color=colors,height=.65)
        for i,value in enumerate(values):axis.text(value+max(values)*.02,i,f'{value:.2f}',va='center',fontsize=9)
        axis.set_yticks(range(len(rows)),names);axis.set_xlim(0,max(values)*1.28)
        axis.set_title(label);axis.set_xlabel('Milliseconds (lower is better)');axis.grid(axis='x')
    axes[0].invert_yaxis()
    title(fig,'Prefill and decode timing','TPOT excludes the first token; it is a per-token measure, not an additive latency component | different x-axis ranges')
    save(fig,'token_latency',source)

    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    group=[r for r in rows if r['device']=='cpu']
    labels=[LABELS[r['variant']] for r in group]
    bars(axes[0],labels,[r['serialized_state_bytes']/2**20 for r in group],fmt='%.2f')
    axes[0].set_ylabel('Serialized state (MiB)');axes[0].set_title('Persistent model state / lower is smaller')
    bars(axes[1],labels,[r['test']['answer_token_perplexity'] for r in group],TEAL,fmt='%.2f')
    axes[1].set_ylabel('Conditional answer perplexity');axes[1].set_title('Reference prediction / lower is better')
    title(fig,'CPU quantization: storage and quality','Earlier 61-example TechQA test | embeddings/output remain floating point | perplexity is not semantic accuracy')
    save(fig,'quantization_size_quality',source)

    group=[r for r in rows if r['device']=='cuda']
    fig,axis=plt.subplots(figsize=(10,4.4),layout='constrained')
    bars(axis,[LABELS[r['variant']].replace(' / ','\n') for r in group],[r['peak_gpu_allocated_bytes']/2**20 for r in group],TEAL,fmt='%.2f')
    axis.set_ylabel('Peak allocated tensor memory (MiB)')
    title(fig,'GPU inference memory by backend','PyTorch allocator peak during measured direct decoding | excludes device-wide/process memory | RTX 3050')
    save(fig,'gpu_memory',source)

    concurrency=phase['concurrency']
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    clients=[r['clients'] for r in concurrency]
    values=[r['requests_per_second'] for r in concurrency]
    axes[0].plot(clients,values,'o-',color=BLUE,linewidth=2,markersize=7)
    for x,y in zip(clients,values):axes[0].annotate(f'{y:.2f}',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
    axes[0].set_ylabel('Completed requests per second');axes[0].set_ylim(0,max(values)*1.25)
    axes[0].set_title('Aggregate request throughput')
    for percentile,color in zip(('p50','p95','p99'),(TEAL,AMBER,RED)):
        axes[1].plot(clients,[r['request_latency_seconds'][percentile]*1000 for r in concurrency],'o-',color=color,label=percentile.upper())
    axes[1].set_title('Per-request latency includes queue wait');axes[1].set_ylabel('Milliseconds');axes[1].set_ylim(bottom=0);axes[1].legend(fontsize=9)
    for axis in axes:axis.set_xticks(clients);axis.set_xlabel('Concurrent clients');axis.grid(axis='y')
    title(fig,'Concurrency: throughput and latency trade-off','Phase 17 in-process ASGI client | 12 requests per client-count setting | excludes real network transport')
    save(fig,'concurrency_scaling',source)


def training():
    v3=read('technical_v3/training_run.json');v2=read('technical_v2/training_runs.json')
    samples=list(csv.DictReader((ROOT/'technical_v3/thermal_samples.csv').open(encoding='utf8')))
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    metrics=v3['metrics'];epochs=[r['epoch'] for r in metrics]
    axes[0].plot(epochs,[r['train_loss'] for r in metrics],'o-',color=BLUE,label='Training')
    axes[0].plot(epochs,[r['validation_loss'] for r in metrics],'o-',color=AMBER,label='Validation')
    best=v3['best_epoch'];axes[0].axvline(best,color=GRAY,linestyle=':',label=f'Best epoch {best}')
    axes[0].set_title('v3: training vs validation');axes[0].set_xticks(epochs)
    axes[0].set_ylabel('Cross entropy');axes[0].set_xlabel('Bounded epoch / 256 microbatches');axes[0].set_ylim(bottom=0);axes[0].legend(fontsize=8)
    for method,color,label in [('full',BLUE,'Full SFT'),('lora',TEAL,'LoRA rank 8')]:
        metrics=v2[method]['metrics']
        axes[1].plot([r['epoch'] for r in metrics],[r['validation_loss'] for r in metrics],'o-',color=color,label=label)
    axes[1].set_title('v2: matched-budget validation');axes[1].set_xlabel('Epoch');axes[1].set_ylabel('Cross entropy');axes[1].set_ylim(bottom=0);axes[1].legend(fontsize=8)
    origin=min(float(r['monotonic_seconds']) for r in samples)
    for stage,color in [('training',BLUE),('evaluation',TEAL)]:
        group=[r for r in samples if r['stage']==stage]
        axes[2].plot([(float(r['monotonic_seconds'])-origin)/60 for r in group],[float(r['temperature_c']) for r in group],color=color,label=stage.capitalize(),linewidth=1.5)
    axes[2].axhline(62,color=AMBER,linestyle='--',label='Pause 62 C')
    axes[2].axhline(72,color=RED,linestyle=':',label='Stop 72 C')
    axes[2].set_ylim(35,76);axes[2].set_title('v3: sampled GPU temperature');axes[2].set_xlabel('Elapsed minutes from first sample');axes[2].set_ylabel('Temperature (C)');axes[2].legend(fontsize=8,loc='upper right')
    for axis in axes:axis.grid(axis='y')
    title(fig,'Training diagnostics and sampled temperature','v2 and v3 use different datasets; compare within panels | GPU samples can miss peaks; CPU temperature unmeasured')
    save(fig,'training_diagnostics',['technical_v3/training_run.json','technical_v2/training_runs.json','technical_v3/thermal_samples.csv'])


def quality():
    report=read('technical_v3/benchmark.json');names=['v2_baseline','v3']
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained',gridspec_kw={'width_ratios':[1,1.6]})
    bars(axes[0],['v2 baseline','v3'],[report['models'][n]['test']['perplexity'] for n in names],[BLUE,TEAL],fmt='%.2f')
    axes[0].set_ylabel('Conditional answer perplexity');axes[0].set_title('Reference-token prediction / lower is better')
    metrics=['answerable_exact_match_rate','answerable_overlap_f1','exact_refusal_rate','mean_overlap_f1']
    values=np.array([[report['models'][n]['test'][m] for m in metrics] for n in names])
    heat=axes[1].imshow(values,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    axes[1].set_yticks([0,1],['v2 baseline','v3'])
    axes[1].set_xticks(range(4),['Answerable\nexact match','Answerable\nword F1','Exact\nrefusal','Overall\nword F1'])
    for i in range(2):
        for j in range(4):axes[1].text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',fontsize=11,color='#0f172a')
    axes[1].set_title('Generated-answer diagnostics / 0-1 scale')
    fig.colorbar(heat,ax=axes[1],shrink=.65,label='Rate or F1')
    title(fig,'Fresh held-out quality: better token prediction is not reliable QA','Same 20 prompts: 16 answerable + four unanswerable | zero answerable exact matches | overall F1 gains reflect refusal wording')
    save(fig,'technical_quality',['technical_v3/benchmark.json'])


def architecture_and_kernels():
    report=read('modern_architecture_comparison.json');rows=report['experiments']
    fig,axis=plt.subplots(figsize=(10,4.3),layout='constrained')
    bars(axis,[r['variant'] for r in rows],[r['metrics']['validation_loss'] for r in rows],[TEAL if r['variant']=='modern' else BLUE for r in rows],fmt='%.3f')
    axis.set_ylabel('Validation cross entropy / lower is better')
    title(fig,'Architecture comparison under matched token budgets','One seed, 16,384 training tokens each | baseline/modern parameter counts approximately matched | short runs, not convergence')
    save(fig,'architecture_comparison',['modern_architecture_comparison.json'])

    kernels=read('cuda_kernels/benchmark.json');shapes=[(1,384),(128,384),(512,1536)]
    groups=[(op,dtype) for op in ('rmsnorm','swiglu','residual_rmsnorm') for dtype in ('torch.float32','torch.float16','torch.bfloat16')]
    matrix=np.array([[next(r['eager_speedup'] for r in kernels['results'] if r['operation']==op and r['dtype']==dtype and tuple(r['shape'])==shape) for shape in shapes] for op,dtype in groups])
    norm=TwoSlopeNorm(vmin=min(.5,float(matrix.min())),vcenter=1,vmax=max(1.1,float(matrix.max())))
    fig,axis=plt.subplots(figsize=(10,6),layout='constrained')
    heat=axis.imshow(matrix,cmap='coolwarm_r',norm=norm,aspect='auto')
    axis.set_xticks(range(3),['1 x 384','128 x 384','512 x 1536'])
    axis.set_yticks(range(9),[op.replace('_',' ')+' | '+dtype.replace('torch.','').replace('float','FP').replace('bFP','BF') for op,dtype in groups])
    for i in range(9):
        for j in range(3):axis.text(j,i,f'{matrix[i,j]:.2f}x',ha='center',va='center',color='white' if norm(matrix[i,j])<.2 or norm(matrix[i,j])>.8 else '#0f172a',fontweight='bold')
    axis.set_xlabel('Tensor shape / rows x width');fig.colorbar(heat,ax=axis,label='PyTorch eager / Triton eager ratio',shrink=.85)
    title(fig,'Custom fused kernels: gains and regressions','Ratio >1: Triton faster; <1: slower | 20 samples x 100 launches | excludes GEMMs and end-to-end model execution')
    save(fig,'cuda_kernel_heatmap',['cuda_kernels/benchmark.json'])


def main():
    FIGURES.clear()
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155',
        'axes.titleweight':'bold','xtick.color':'#334155','ytick.color':'#334155',
        'grid.color':'#e2e8f0','grid.alpha':.8,'axes.axisbelow':True,'svg.hashsalt':'minigpt-benchmarks'})
    performance(read('phase17/benchmark.json'));training();quality();architecture_and_kernels()
    sources=sorted({source for figure in FIGURES for source in figure['sources']})
    manifest=dict(renderer='evaluation.render_benchmark_charts',renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),matplotlib_version=matplotlib.__version__,
        numpy_version=np.__version__,source_sha256={source:hashlib.sha256(Path(source).read_bytes()).hexdigest() for source in sources},
        methodology='Saved measured data only; no retraining or new benchmark runs. PNG and SVG exports. No simulated measurements or confidence intervals.',figures=FIGURES)
    (OUT/'benchmark_charts.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print(f'Rendered {len(FIGURES)} measured figures as PNG + SVG into {OUT}')


if __name__=='__main__':main()
