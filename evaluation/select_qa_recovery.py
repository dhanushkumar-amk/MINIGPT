"""Select replay mixture using free-running validation and frozen retention gates."""
import argparse
import json
import math
from pathlib import Path
import shutil
import re

import torch

from data.prepare_wikitext_pilot import sha
from evaluation.evaluate_general_technical import evaluate
from evaluation.evaluate_generation import _repeated_ngram_rate
from model import GPTConfig,GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.qa_recovery import read,select_records
from training.thermal import ThermalGuard


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',default='experiments/qa_recovery')
    parser.add_argument('--output-dir',default='evaluation/results/qa_recovery')
    args=parser.parse_args()
    out=Path(args.output_dir);experiment=Path(args.experiment_dir)
    if (out/'test_frozen.json').exists():raise ValueError('Do not change selection after test evaluation')
    run=json.loads((experiment/'run.json').read_text())
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.35)
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json');config=GPTConfig.from_yaml('configs/medium.yaml')
    valid=[r for r in read('validation') if len(tokenizer.encode(r['response']))<=96]
    selected=select_records(valid,{'ARC':12,'Dolly':16,'OASST':8,'authored':16})
    protocol=dict(ids=[r['id'] for r in selected],decoding='Greedy, max 96 new tokens.',
        method='Per-epoch checkpoint selection uses QA validation loss and a Wikipedia retention penalty. Final replay-mixture selection uses public direct-QA F1 + 0.25 science-choice generation F1 + 0.10 authored diagnostic F1 - 0.5 mean repetition. Require Wikipedia PPL <= 2x baseline and lower QA validation loss than baseline. Test not consulted.',
        note='This validation-generation stage supersedes the initial likelihood-only candidate comparison before any final test is run.')
    (out/'validation_selection_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    candidates=[];guard=ThermalGuard(log_path=str(experiment/'validation_generation_thermal.jsonl'))
    for candidate in run['candidates']:
        path=candidate['best_checkpoint'];payload=torch.load(path,map_location='cpu',weights_only=False)
        model=GPTModel(config);model.load_state_dict(payload['model_state_dict']);model.cuda().eval();epoch=payload['epoch'];del payload
        metrics={}
        for group,records in {
            'public_direct_qa':[r for r in selected if r['source'] in ['Dolly','OASST']],
            'science_choice_generation':[r for r in selected if r['source']=='ARC'],
            'authored_diagnostics':[r for r in selected if r['source']=='authored'],
        }.items():
            print('Validation generation',candidate['name'],group,flush=True)
            metrics[group]=evaluate(model,tokenizer,records,guard)
        repetition=[]
        for result in metrics.values():
            repetition += [_repeated_ngram_rate(re.findall(r'\w+',r['generated'].casefold())) for r in result['results']]
        score=metrics['public_direct_qa']['mean_overlap_f1']+.25*metrics['science_choice_generation']['mean_overlap_f1']+.1*metrics['authored_diagnostics']['mean_overlap_f1']-.5*sum(repetition)/len(repetition)
        chosen_epoch=next(r for r in candidate['history'] if r['epoch']==epoch)
        wiki_ratio=math.exp(chosen_epoch['wiki_validation_loss']-candidate['before']['wiki_loss'])
        eligible=wiki_ratio<=2 and chosen_epoch['qa_validation_loss']<candidate['before']['qa_loss']
        candidates.append(dict(name=candidate['name'],checkpoint=path,checkpoint_sha256=sha(path),epoch=epoch,
            validation_generation_score=score,wiki_perplexity_ratio=wiki_ratio,retention_eligible=eligible,groups=metrics))
        del model;torch.cuda.empty_cache()
    eligible=[r for r in candidates if r['retention_eligible']]
    winner=max(eligible or candidates,key=lambda r:r['validation_generation_score'])
    shutil.copyfile(out/'selection_frozen.json',out/'likelihood_selection.json')
    selection=dict(selected=winner['name'],checkpoint=winner['checkpoint'],checkpoint_sha256=winner['checkpoint_sha256'],
        retention_eligible=winner['retention_eligible'],validation_generation_score=winner['validation_generation_score'],
        selection_protocol='validation_selection_protocol.json')
    (out/'validation_generation.json').write_text(json.dumps(candidates,indent=2)+'\n',encoding='utf8')
    (out/'selection_frozen.json').write_text(json.dumps(selection,indent=2)+'\n',encoding='utf8')
    print(json.dumps(selection,indent=2))


if __name__=='__main__':main()
