"""Build offline side-by-side evidence views without changing archived reports."""
import argparse
import gzip
import hashlib
import html
import json
import re
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def player(path):
    match = re.search(r'<script type="application/json" id="bundle">(.*?)</script>', path.read_text(), re.S)
    data = json.loads(match[1])
    assert len(data['frames']) > 1
    assert all(b['time_s'] > a['time_s'] for a, b in zip(data['frames'], data['frames'][1:]))
    return data


def build(folder):
    folder = folder.resolve()
    out = folder / '并排对照'
    out.mkdir(exist_ok=True)
    data, behavior = read(folder / 'evidence.json'), read(folder / 'behavior.json')
    links = read(folder / 'scene_replays.json')
    template = (ROOT / 'comparison_view.html').read_text()
    refs = {}
    for path in Path(os.environ.get('DIAGNOSIS_REFERENCE_CACHE', folder / 'reference_cache')).glob('features*.json.gz'):
        for cid, sid, row in json.loads(gzip.decompress(path.read_bytes())):
            refs[(cid, sid)] = row
    audit = []
    for finding in behavior['findings']:
        key = finding['finding_id']
        truth = data['findings'][key]
        bundle = {'model_label': data['scope'].get('model', '目标模型'), 'finding': key, 'title': finding['title'], 'group': truth['group'],
                  'assessment': finding['assessment'], 'supports': finding['supporting_scenes'],
                  'controls': finding['contrasting_scenes'], 'items': {}, 'cases': []}

        def add(identifier, sid, owner, source, row):
            d = player(source)
            assert d['label'] == owner + ' · ' + sid
            bundle['items'][identifier] = {'scene': sid, 'owner': owner, 'row': row, 'player': d,
                'href': '../回放/' + source.name,
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}

        for sid in dict.fromkeys(finding['supporting_scenes'] + finding['contrasting_scenes']):
            add(sid, sid, 'target', folder / links[sid], data['scenes'][sid])
        for match in truth['case_matches']:
            sid, cid = match['example'], match['case']
            target_id, case_id = 'case-target-' + sid, cid + ':' + sid
            add(target_id, sid, 'target', folder / '回放' / Path(match['target_player']['href']).name, data['scenes'][sid])
            historic = dict(refs[(cid, sid)])
            historic.update({k: data['scenes'][sid][k] for k in ('task', 'family', 'density')})
            add(case_id, sid, cid, folder / '回放' / Path(match['case_player']['href']).name, historic)
            bundle['cases'].append({'left': target_id, 'right': case_id, 'label': match.get('display', cid),
                'distance': match['distance'], 'shared': match['shared'], 'n': match['n'],
                'target_description': match['target_description'], 'case_description': match['case_description']})
        payload = json.dumps(bundle, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
        (out / (key + '.js')).write_text('window.COMPARISON=' + payload + ';')
        (out / (key + '.html')).write_text(template.replace('__DATA_FILE__', key + '.js'))
        audit.append({'finding': key, 'supports': bundle['supports'], 'controls': bundle['controls'],
                      'case_pairs': len(bundle['cases']), 'records': len(bundle['items'])})
    original = folder / '模型总体诊断.html'
    result = {'original_sha256': hashlib.sha256(original.read_bytes()).hexdigest(), 'findings': audit,
              'historical_pairs': sum(x['case_pairs'] for x in audit),
              'mode': 'archived_evidence_visualization_no_new_simulation'}
    (out / '对照清单.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('folder', type=Path)
    build(p.parse_args().folder)
