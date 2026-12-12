"""The supplementary numbering must match the content, even if files are renamed."""
import pytest
from zipfile import ZipFile

from analysis.records import DATA
from analysis.verify_source import validate


@pytest.fixture
def release():
    archive = DATA / 'Source_Data.zip'
    if not archive.exists():
        pytest.skip('Requires the companion data repository')
    with ZipFile(archive) as z:
        return {n: z.read(n) for n in z.namelist()}


def test_numbering(release):
    validate(release)


@pytest.mark.parametrize('first,second', [
    ('Fig_S1', 'Fig_S2'), ('Fig_S3', 'Fig_S4'), ('Fig_S4', 'Fig_S5'),
    ('Table_S1', 'Table_S2'), ('Table_S3', 'Table_S4'),
])
def test_swapped_items_are_rejected(release, first, second):
    a, b = first + '.csv', second + '.csv'
    release[a], release[b] = release[b], release[a]
    with pytest.raises(ValueError):
        validate(release)
