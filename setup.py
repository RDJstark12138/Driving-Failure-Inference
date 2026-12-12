"""Package HEAD-style source directories under stable AutoDiagnose imports."""
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
packages = ['autodiagnose'] + ['autodiagnose.' + name for name in find_packages('autodiagnose')]
directories = {'autodiagnose': 'autodiagnose'}
for parent in ('algorithms', 'nodes'):
    for source in sorted((ROOT / parent).iterdir()):
        if not (source / '__init__.py').is_file():
            continue
        name = 'autodiagnose.' + source.name
        packages += [name] + [name + '.' + child for child in find_packages(str(source))]
        directories[name] = source.relative_to(ROOT).as_posix()

resources = {}
for sub in ("configs","assets"):
    for path in (ROOT/sub).rglob("*.json"):
        rel = path.relative_to(ROOT)
        resources.setdefault("share/autodiagnose/"+str(rel.parent), []).append(str(rel))
packages += find_packages(include=["nuplan_transfer", "nuplan_transfer.*", "analysis", "evaluation"])
setup(packages=packages, package_dir=directories, data_files=sorted(resources.items()))
