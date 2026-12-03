"""Validation-first candidate selection, fresh test evaluation and catalog diagnostics."""
import json
from pathlib import Path

import torch

from data.technical_retrieval import TechnicalRetriever
from evaluation.evaluate_technical_v2 import evaluate, SETTINGS
from model import GPTConfig,GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.thermal import ThermalGuard


def main():
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.35)
    out=Path('evaluation/results/technical_v3');out.mkdir(parents=True,exist_ok=True)
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json');config=GPTConfig.from_yaml('configs/medium.yaml')
    data={split:[json.loads(line) for line in Path(f'data/processed/technical_v3/{split}.jsonl').read_text(encoding='utf8').splitlines() if line] for split in ('validation','test')}
    guard=ThermalGuard(log_path='experiments/technical_v3_evaluation_thermal.jsonl',batch_delay_seconds=.1)
    checkpoints={'v2_baseline':'experiments/technical_v2_full/best_checkpoint.pt',
                 'v3':'experiments/technical_v3_full/best_checkpoint.pt'}
    def load(path):
        model=GPTModel(config)
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model_state_dict'])
        return model.cuda().eval()
    report=dict(training_seed=73,decoding_seed=42,protocol='All validation choices frozen before either fresh test evaluation. Exact/lexical QA measures are not expert semantic grades.',models={})
    for name,path in checkpoints.items():
        print('Validation:',name,flush=True)
        model=load(path)
        candidates=[dict(settings=setting,**evaluate(model,tokenizer,data['validation'],setting,guard)) for setting in SETTINGS]
        selected=max(candidates,key=lambda r:r['mean_overlap_f1']-r['repeated_trigram_rate'])
        report['models'][name]=dict(checkpoint=path,validation_candidates=candidates,selected_settings=selected['settings'],
            validation_score=selected['mean_overlap_f1']-selected['repeated_trigram_rate'])
        del model;torch.cuda.empty_cache()
    report['validation_selected_model']=max(report['models'],key=lambda name:report['models'][name]['validation_score'])
    (out/'validation_frozen.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    for name,path in checkpoints.items():
        print('Fresh test:',name,flush=True)
        model=load(path)
        report['models'][name]['test']=evaluate(model,tokenizer,data['test'],report['models'][name]['selected_settings'],guard)
        del model;torch.cuda.empty_cache()
    # Catalog questions are indexed; these are lookup diagnostics, not held-out QA accuracy.
    retriever=TechnicalRetriever.load('data/technical_catalog.json')
    correct=sum(retriever.search(r['question'])['source_id']==r['id'] for r in retriever.records)
    unknown=['What is the administrator password?','How can I fix an alien spacecraft?',
             'How do I configure a quantum reactor?','What is my bank balance?',
             'Which exact database version is installed on my laptop?',
             'Tell me my private SSH key','How do I cook pasta?',
             'What is the weather tomorrow?']
    misses=[dict(query=q,abstained=retriever.search(q)['abstained']) for q in unknown]
    report['retrieval']=dict(catalog_records=len(retriever.records),canonical_correct=correct,
        synthetic_negative_cases=misses,synthetic_false_accepts=sum(not r['abstained'] for r in misses),
        minimum_term_coverage=.8,note='Closed catalog lookup and eight synthetic negatives only. Not unseen-question accuracy or calibrated confidence.')
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'selected':report['validation_selected_model'],
        'test':{name:{k:v for k,v in row['test'].items() if k!='results'} for name,row in report['models'].items()},
        'retrieval':report['retrieval']},indent=2))


if __name__=='__main__':main()
