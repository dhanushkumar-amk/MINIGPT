"""Choose a QA serving branch using a predeclared validation-only rule."""
import argparse
import json
from pathlib import Path

from data.prepare_wikitext_pilot import sha


PROTOCOL = {
    'candidates': ['qa_recovery', 'qa_recovery_31m'],
    'rule': 'Among retention-eligible QA candidates, choose the highest frozen validation_generation_score; break exact ties in favor of the 31M branch. No test, known-prompt test or semantic-review outcome enters this choice.',
    'scope': 'Experimental local serving selection, not evidence of general answer reliability. Same validation questions and decoding for both branches.',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-protocol', action='store_true')
    args = parser.parse_args()
    out = Path('evaluation/results/qa_serving')
    protocol = out/'selection_protocol.json'
    if args.freeze_protocol:
        if protocol.exists():
            raise ValueError('Serving protocol already frozen')
        if Path('evaluation/results/qa_recovery_31m/validation_generation.json').exists():
            raise ValueError('Freeze serving rule before final validation generation')
        out.mkdir(parents=True, exist_ok=True)
        protocol.write_text(json.dumps(PROTOCOL, indent=2)+'\n', encoding='utf8')
        print('Serving comparison protocol frozen before final validation/test.')
        return
    if json.loads(protocol.read_text()) != PROTOCOL:
        raise ValueError('Serving protocol differs from the predeclared rule')
    if (out/'selection.json').exists():
        raise ValueError('Preserve the completed serving choice')
    candidates = []
    validation_protocol = None
    for name in PROTOCOL['candidates']:
        path = Path('evaluation/results')/name/'selection_frozen.json'
        validation_path = path.parent/'validation_selection_protocol.json'
        current_protocol = json.loads(validation_path.read_text())
        if validation_protocol is not None and current_protocol != validation_protocol:
            raise ValueError('Validation questions, decoding or selection methods differ between branches')
        validation_protocol = current_protocol
        row = json.loads(path.read_text())
        if sha(row['checkpoint']) != row['checkpoint_sha256']:
            raise ValueError('Candidate checkpoint changed after validation')
        candidates.append(dict(experiment=name, selection_file=path.as_posix(),
                               validation_protocol_sha256=sha(validation_path), **row))
    eligible = [r for r in candidates if r['retention_eligible']]
    if not eligible:
        raise ValueError('No eligible QA checkpoint; preserve current serving')
    winner = max(eligible, key=lambda r: (r['validation_generation_score'], r['experiment']=='qa_recovery_31m'))
    result = dict(protocol=PROTOCOL, candidates=candidates, selected=winner,
                  checkpoint=winner['checkpoint'], checkpoint_sha256=winner['checkpoint_sha256'])
    (out/'selection.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    Path('experiments/qa_recovery_serving.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
