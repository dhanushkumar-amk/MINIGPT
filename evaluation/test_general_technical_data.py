"""Protect direct-answer training boundaries and avoid silent SFT truncation."""
from data.prepare_general_technical import TEST_CONCEPTS, VALIDATION_CONCEPTS, prepare
from data.sft_dataset import InstructionSFTDataset
from tokenizer.bpe import BytePairTokenizer


def test_direct_question_format_and_no_truncation():
    tokenizer = BytePairTokenizer.load('tokenizer/tokenizer.json')
    rows, dropped = prepare(tokenizer)
    assert not dropped
    for split in rows.values():
        dataset = InstructionSFTDataset(split, tokenizer, context_length=256)
        for record, (inputs, labels) in zip(split, dataset):
            assert 'Reference:' not in record['prompt']
            assert record['prompt'].endswith('\n<assistant>\n')
            assert inputs.numel() == len(tokenizer.encode(record['prompt']))+len(tokenizer.encode(record['response']))
            assert labels[-1] == tokenizer.special_to_id['<eos>']


def test_unseen_concepts_and_prompts_are_held_out():
    tokenizer = BytePairTokenizer.load('tokenizer/tokenizer.json')
    rows, _ = prepare(tokenizer)
    trained = {r['source_id'] for r in rows['train']}
    assert not trained & (TEST_CONCEPTS | VALIDATION_CONCEPTS)
    assert {r['source_id'] for r in rows['test']} == TEST_CONCEPTS
    prompts = {s:{r['prompt'].strip().casefold() for r in records} for s,records in rows.items()}
    assert not prompts['train'] & prompts['validation']
    assert not prompts['train'] & prompts['test']
    assert not prompts['validation'] & prompts['test']


def test_preparation_reproduces_order_and_labels_seen_fact_diagnostics():
    tokenizer = BytePairTokenizer.load('tokenizer/tokenizer.json')
    rows, _ = prepare(tokenizer)
    assert rows == prepare(tokenizer)[0]
    assert any(r['evaluation_kind']=='seen_concept_paraphrase' for r in rows['validation'])
    assert all(r['evaluation_kind']=='unseen_concept' for r in rows['test'])
