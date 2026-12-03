"""Fast checks on authored technical QA source groups without downloading data."""
from data.technical_seed import SECTIONS


def test_source_inventory_and_nonempty_original_examples():
    ids=[source for source,_,_ in SECTIONS]
    urls=[url for _,url,_ in SECTIONS]
    assert len(ids)==len(set(ids))==20
    assert len(urls)==len(set(urls))
    questions=[]
    for source,url,facts in SECTIONS:
        assert url.startswith(('https://docs.python.org/','https://www.postgresql.org/'))
        assert len(facts)==3
        for question,answer in facts:
            assert question.strip() and answer.strip()
            questions.append(question.casefold())
    assert len(questions)==len(set(questions))
