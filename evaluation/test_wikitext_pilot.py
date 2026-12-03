"""Verify exact token accounting, short final windows and corpus split protection."""
from functools import partial
import hashlib

import numpy as np
import pytest
from torch.utils.data import DataLoader

from data.prepare_wikitext_pilot import ExactNextTokenDataset, paragraphs, write_budget, buffered_shuffle, load_training_exclusions
from data.sft_dataset import collate_sft_batch


@pytest.mark.parametrize('quota',[1_000_000,5_000_000,10_000_000])
def test_exact_budget_including_short_final_batch(tmp_path,quota):
    path=tmp_path/'tokens.bin'
    # Unique consecutive windows are checked separately; this tests the actual pilot quota.
    (np.arange(quota+1,dtype=np.int64)%8192).astype('<u2').tofile(path)
    data=ExactNextTokenDataset(path,context_length=256)
    assert len(data)==(quota+255)//256
    assert len(data[len(data)-1][0])==(quota%256 or 256)
    loader=DataLoader(data,batch_size=4,collate_fn=partial(collate_sft_batch,pad_id=0))
    assert sum(int(labels.ne(-100).sum()) for _,labels in loader)==quota


def test_every_shifted_target_is_covered_once(tmp_path):
    path=tmp_path/'tokens.bin';np.arange(12,dtype='<u2').tofile(path)
    data=ExactNextTokenDataset(path,context_length=4)
    pairs=[data[i] for i in range(len(data))]
    assert [int(t) for _,targets in pairs for t in targets]==list(range(1,12))
    for inputs,targets in pairs:assert (targets==inputs+1).all()


def test_stream_budget_excludes_heldout_articles_and_duplicates(tmp_path):
    class Tokenizer:
        def encode(self,text,**kwargs):return [1]+[4]*len(text)+[2]
    text='A paragraph that is shared'
    digest=hashlib.sha256(text.encode()).hexdigest()
    rows=[dict(article='Protected',text='protected text',text_sha256='protected',row_index=0),
          dict(article='Training',text=text,text_sha256=digest,row_index=1),
          dict(article='Training',text='Valid fresh paragraph',text_sha256='fresh',row_index=2)]
    result=write_budget(rows,Tokenizer(),tmp_path/'tokens.bin',target_tokens=9,
                        protected_articles={'protected'},seen_hashes={digest})
    assert result['stored_token_ids']==10
    assert result['skipped_protected_or_duplicate']==2
    assert result['selection'][0]['row_index']==2
    assert result['selection'][0]['clipped_at_budget']


def test_headings_and_seeded_order():
    rows=[{'text':' = Example = '},{'text':' == Section == '},{'text':'This is a long paragraph. '*8}]
    docs=list(paragraphs(rows))
    assert len(docs)==1 and docs[0]['article']=='Example'
    assert list(buffered_shuffle(range(100),seed=107,buffer_size=8))==list(buffered_shuffle(range(100),seed=107,buffer_size=8))
    assert sorted(buffered_shuffle(range(100),seed=107,buffer_size=8))==list(range(100))
    with pytest.raises(ValueError):write_budget([],None,'unused',target_tokens=0)


def test_zero_correct_baseline_cannot_qualify_for_serving():
    from training.wikitext_pilot import serving_eligible
    before={'validation':{'loss':5.0}}
    after={'validation':{'loss':4.0},'trained_qa_checks':{'results':[{'exact_match':False}]*13}}
    assert not serving_eligible(before,after,13)
    after['trained_qa_checks']['results']=[{'exact_match':True}]*13
    assert serving_eligible(before,after,13)
    assert not serving_eligible(before,after,14)
    after['validation']['loss']=6.0
    assert not serving_eligible(before,after,13)


def test_all_ancestor_articles_and_repeated_passages_are_excluded(tmp_path):
    import json
    files=[]
    for index,title in enumerate(['First article','Second article']):
        path=tmp_path/f'ancestor{index}.json'
        path.write_text(json.dumps(dict(revision='pinned',tokenizer_sha256='tokenizer',
            splits={'train':{'selection':[dict(article=title,text_sha256=f'hash{index}')]}})))
        files.append(path)
    articles,hashes,sources=load_training_exclusions(files,revision='pinned',tokenizer_sha256='tokenizer')
    class Tokenizer:
        def encode(self,text,**kwargs):return [1]+[4]*len(text)+[2]
    rows=[dict(article='FIRST ARTICLE',text='Old first passage',text_sha256='different0',row_index=0),
          dict(article='Second article',text='Old second passage',text_sha256='different1',row_index=1),
          dict(article='Third article',text='Repeated passage under another title',text_sha256='hash1',row_index=2),
          dict(article='Fresh article',text='A genuinely new passage',text_sha256='fresh',row_index=3)]
    result=write_budget(rows,Tokenizer(),tmp_path/'new.bin',target_tokens=9,
                        protected_articles=articles,seen_hashes=hashes)
    assert result['skipped_protected_or_duplicate']==3
    assert result['selection'][0]['row_index']==3
    assert len(sources)==2 and all(s['sha256'] for s in sources)
    with pytest.raises(ValueError):load_training_exclusions(files,revision='wrong',tokenizer_sha256='tokenizer')
