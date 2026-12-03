"""Conservative lookup over a finite, attributed technical answer catalog."""
import json
import re
from pathlib import Path

from data.techqa_retrieval import TechQARetriever


class TechnicalRetriever:
    def __init__(self,records):
        self.records=records
        self.retriever=TechQARetriever([{**row,'question':row['question']+' '+row['answer']} for row in records])
        self.by_id={str(row['id']):row for row in records}

    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding='utf8')))

    def search(self,query,*,min_term_coverage=.8):
        query=re.sub(r'\b(?:call|please|tell|explain|show)\b',' ',query,flags=re.IGNORECASE)
        hit=self.retriever.search(query,min_term_coverage=min_term_coverage)
        if hit is None:
            return dict(answer='No sufficiently matching answer was found in the technical catalog.',
                source_id='',source_title='Technical catalog',source_url=None,matched_question='',
                term_coverage=0.,bm25_score=0.,abstained=True)
        row=self.by_id[hit['source_id']]
        return {**hit,'matched_question':row['question'],'source_url':row['source_url'],'source_title':row['source_title'],
                'abstained':False,'answer_kind':'catalog_lookup'}
