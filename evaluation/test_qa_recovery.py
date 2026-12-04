import numpy as np
import torch
import json
import hashlib
import sys
import pytest

from data.prepare_qa_recovery import family, fits
from data.prepare_wikitext_pilot import ExactNextTokenDataset
from data.sft_dataset import InstructionSFTDataset
from tokenizer.bpe import BytePairTokenizer
from training.qa_recovery import ReplayBatches


def test_family_and_complete_answer_filter():
    assert family('What is SQL?')==family('what is SQL!')
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json')
    assert fits({'prompt':'<bos>\n<user>\nhi\n<assistant>\n','response':'Hello!'},tokenizer)
    assert not fits({'prompt':'hello '*300,'response':'Hello!'},tokenizer)
    assert not fits({'prompt':'hi','response':'word '*300},tokenizer)


def test_replay_targets_are_separate_and_masked_qa_is_preserved(tmp_path):
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json')
    records=[{'prompt':'<bos>\n<user>\nhi\n<assistant>\n','response':'Hello!'}]*16
    qa=InstructionSFTDataset(records,tokenizer,context_length=256)
    path=tmp_path/'wiki.bin';np.arange(1025,dtype='<u2').tofile(path)
    mixed=ReplayBatches(qa,ExactNextTokenDataset(path),every=2,pad_id=tokenizer.special_to_id['<pad>'])
    batches=list(mixed)
    assert len(batches)==len(mixed)==6
    assert mixed.counts['qa_batches']==4 and mixed.counts['replay_batches']==2
    assert mixed.counts['replay_targets']==512
    assert sum(int(y.ne(-100).sum()) for _,y in batches)==mixed.counts['qa_targets']+512
    assert any(bool((y==-100).any()) for _,y in batches)
    assert all(torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]) for a,b in zip(batches,list(mixed)))


@pytest.mark.parametrize('pilot_score,final_score,final_eligible,expected', [
    (.2,.1,True,'qa_recovery'),
    (.2,.9,False,'qa_recovery'),
    (.2,.2,True,'qa_recovery_31m'),
])
def test_serving_selection_uses_frozen_validation_and_retention_not_test(
        tmp_path,monkeypatch,pilot_score,final_score,final_eligible,expected):
    from evaluation.select_qa_serving import main
    monkeypatch.chdir(tmp_path)
    (tmp_path/'experiments').mkdir()
    monkeypatch.setattr(sys,'argv',['selector','--freeze-protocol'])
    main()
    for name,score,eligible in [('qa_recovery',pilot_score,True),('qa_recovery_31m',final_score,final_eligible)]:
        folder=tmp_path/'evaluation'/'results'/name;folder.mkdir(parents=True)
        checkpoint=tmp_path/f'{name}.pt';checkpoint.write_bytes(name.encode())
        row=dict(checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                 retention_eligible=eligible,validation_generation_score=score)
        (folder/'selection_frozen.json').write_text(json.dumps(row))
        (folder/'validation_selection_protocol.json').write_text(json.dumps(dict(ids=['fixed-question'],decoding='greedy')))
        # A test-dependent selector would fail on this unreadable test artifact.
        (folder/'benchmark.json').write_text('TEST RESULTS MUST NOT BE READ')
    monkeypatch.setattr(sys,'argv',['selector'])
    main()
    result=json.loads((tmp_path/'evaluation/results/qa_serving/selection.json').read_text())
    assert result['selected']['experiment']==expected
