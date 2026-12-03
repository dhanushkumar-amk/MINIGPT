"""Verify exact token accounting, short final windows and corpus split protection."""
from functools import partial
import hashlib

import numpy as np
import pytest
from torch.utils.data import DataLoader

from data.prepare_wikitext_pilot import ExactNextTokenDataset, paragraphs, write_budget, buffered_shuffle
from data.sft_dataset import collate_sft_batch


def test_exact_million_targets_including_short_final_batch(tmp_path):
    path=tmp_path/'tokens.bin'
    # Unique consecutive windows are checked separately; this tests the actual pilot quota.
    (np.arange(1_000_001,dtype=np.int64)%8192).astype('<u2').tofile(path)
    data=ExactNextTokenDataset(path,context_length=256)
    assert len(data)==3907
    assert len(data[3906][0])==64
    loader=DataLoader(data,batch_size=4,collate_fn=partial(collate_sft_batch,pad_id=0))
    assert sum(int(labels.ne(-100).sum()) for _,labels in loader)==1_000_000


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
