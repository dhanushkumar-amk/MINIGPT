"""Verify fresh source groups and a catalog containing training facts only."""
import json
from pathlib import Path

from data.technical_seed import SECTIONS
from data.technical_v3_seed import GROUPS
from data.prepare_technical_v3 import VALIDATION,TEST


def test_fresh_pages_and_train_only_catalog():
    old_urls={url for _,url,_ in SECTIONS}
    reserved_urls={'https://docs.python.org/3.11/library/'+name+'.html' for name in VALIDATION|TEST}
    assert not old_urls & reserved_urls
    assert not VALIDATION & TEST
    assert len(TEST)==4 and len(VALIDATION)==3
    assert all(len(facts)==4 for facts in GROUPS.values())
    catalog=json.loads(Path('data/technical_catalog.json').read_text(encoding='utf8'))
    assert len(catalog)==91
    assert len({r['id'] for r in catalog})==len(catalog)
    assert all(r['source_url'] not in reserved_urls for r in catalog)
