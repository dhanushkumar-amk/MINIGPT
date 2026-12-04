"""Check the larger architecture and exact data accounting without GPU allocation."""
import numpy as np
import pytest
import torch

from data.prepare_wikitext_pilot import ExactNextTokenDataset
from model import GPTConfig, GPTModel
from training.scale_pilot import write_prefix


def test_125m_configuration_matches_actual_module_count():
    config=GPTConfig.from_yaml('configs/125m.yaml')
    with torch.device('meta'):
        model=GPTModel(config)
    assert model.count_parameters()==config.parameter_count==124_693_504
    assert config.hidden_size//config.num_heads==64
    assert config.attention_backend=='sdpa'
    assert config.vocab_size==8192


def test_prefix_keeps_every_target_including_short_final_window(tmp_path):
    source=tmp_path/'source.bin';np.arange(20,dtype='<u2').tofile(source)
    output=tmp_path/'selected.bin'
    row=write_prefix(source,output,10,vocab_size=32)
    data=ExactNextTokenDataset(output,context_length=4)
    assert output.stat().st_size==22
    assert row['target_tokens']==10 and row['stored_ids']==11
    assert sum(len(data[i][1]) for i in range(len(data)))==10
    assert data[2][1].tolist()==[9,10]
    with pytest.raises(ValueError,match='Preserve'):
        write_prefix(source,output,10,vocab_size=32)


@pytest.mark.parametrize('targets,vocab_size',[(0,32),(20,32),(10,5)])
def test_prefix_rejects_invalid_budgets_or_vocabulary(tmp_path,targets,vocab_size):
    source=tmp_path/'source.bin';np.arange(20,dtype='<u2').tofile(source)
    with pytest.raises(ValueError):
        write_prefix(source,tmp_path/'selected.bin',targets,vocab_size=vocab_size)
