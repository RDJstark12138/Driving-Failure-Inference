"""Validate source-data numbering and compare regenerated tables with a release ZIP."""
import argparse
import csv
import io
from zipfile import ZipFile

from .records import DATA, OUT


def validate(files):
    """Check the experiment represented by each supplementary file."""
    def table(name, count, field, required):
        rows = list(csv.DictReader(io.StringIO(files[name + '.csv'].decode('utf-8-sig'))))
        if len(rows) != count or {r[field] for r in rows} != required:
            raise ValueError(f'Unexpected content in {name}')
        return rows

    nu = table('Fig_S1', 342, 'panel', set('abcdef'))
    tj = table('Fig_S2', 297, 'panel', set('abcdefghi'))
    for rows, objectives, budget in ((nu, 6, 500), (tj, 9, 100)):
        if len({r['objective'] for r in rows}) != objectives or max(int(r['tests']) for r in rows) != budget:
            raise ValueError('Unexpected objective count or observation budget')
    ranks = table('Fig_S3', 5000, 'method', {'SVD'})
    if len({r['scene_id'] for r in ranks}) != 500 or sum(int(r['selected']) for r in ranks) != 80:
        raise ValueError('Unexpected low-rank selection history')
    changes = table('Fig_S4', 9, 'method', {'TabPFN'})
    if round(sum(float(r['change_pp']) for r in changes)/9, 2) != 3.05:
        raise ValueError('Unexpected mean change in average precision')
    replay = table('Fig_S5', 342, 'scene_id', {'east500-0134'})
    if any(r['panel'] != 'S5' for r in replay):
        raise ValueError('Incorrect replay panel')
    table('Table_S1', 16, 'method', {'TabPFN', 'Historical propensity'})
    pairs = table('Table_S2', 100, 'target_failure', {'0', '1'})
    if sum(int(r['target_failure']) for r in pairs) != 42 or len({r['scene_id'] for r in pairs}) != 100:
        raise ValueError('Unexpected matched collision results')
    settings = table('Table_S3', 18, 'method', {'TabPFN', 'SVD'})
    if 'input_dimensions' not in {r['setting'] for r in settings}:
        raise ValueError('Missing predictor settings')
    table('Table_S4', 24, 'target', {'Pluto Hybrid', 'DriveRL-2400', 'Rule Expert'})


def verify(path, folder):
    from .source import ITEMS
    expected = {name + '.csv' for name in ITEMS} | {'README.md'}
    with ZipFile(path) as archive:
        if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError('Expected 17 CSVs and the data dictionary')
        files = {name: archive.read(name) for name in expected}
    validate(files)
    for name, content in files.items():
        local = (folder / name).read_bytes()
        if local != content:
            raise ValueError(f'{name} differs from the archive')
    print('All 17 CSV files and the data dictionary match the archive.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=str, default=DATA / 'Source_Data.zip')
    verify(parser.parse_args().archive, OUT / 'Source_Data')
