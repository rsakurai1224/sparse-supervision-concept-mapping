#!/usr/bin/env python3
"""Check collected source hashes, Python syntax, notebooks, secrets and file scope.
Reports filenames/counts only; never prints matched credential contents.
"""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
TOKEN=re.compile(r'(?<![A-Za-z0-9])(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})')


def main():
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    reviewed_tables = {line[2:] for line in (ROOT/'.gitignore').read_text().splitlines()
                       if line.startswith('!/fugw/paper_methods_report/') and line.endswith('.csv')
                       and not any(c in line for c in '*?[')}
    errors=[];portable=[];compiled=0;notebooks=0
    paths=set()
    for entry in manifest['files']:
        rel=entry['path'];paths.add(rel);path=ROOT/rel
        if not path.is_file(): errors.append(f'missing: {rel}');continue
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=entry['sha256']:errors.append(f'hash differs: {rel}')
        if path.suffix=='.py':
            try:ast.parse(payload,filename=rel);compiled+=1
            except SyntaxError as exc:errors.append(f'Python syntax: {rel}:{exc.lineno}')
        if path.suffix=='.ipynb':
            notebooks+=1
            for c in json.loads(payload)['cells']:
                if c.get('outputs') or c.get('execution_count') is not None:errors.append(f'notebook outputs: {rel}')
    for path in ROOT.rglob('*'):
        if not path.is_file() or '.git' in path.relative_to(ROOT).parts:continue
        rel=str(path.relative_to(ROOT))
        if path.is_symlink():errors.append(f'symlink: {rel}');continue
        try:text=path.read_text()
        except UnicodeError:text=''
        if TOKEN.search(text):errors.append(f'credential-like literal: {rel}')
        if re.search(r'/data1/|/home/user/|/media/NAS/',text):portable.append(rel)
        if path.suffix.lower() in {'.csv','.tsv','.pkl','.npy','.npz','.pt','.pth','.jsonl','.zip'}:
            if rel not in reviewed_tables or rel not in paths:errors.append(f'data/archive file: {rel}')
        if path.suffix=='.ipynb' and not rel.startswith('historical_notebooks/'):errors.append(f'unreviewed notebook: {rel}')
    # When used in Git, also reject tracked files outside the collected release.
    if (ROOT/'.git').exists():
        files=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
        permitted=paths|{'SOURCE_MANIFEST.json','README.md','.gitignore','requirements.txt',
            'requirements-embeddings.txt','docs/DATA_ACCESS.md','docs/PIPELINES.md',
            'tools/check_release.py','.github/workflows/check-release.yml'}
        for rel in files:
            if rel and rel not in permitted:errors.append(f'unreviewed tracked file: {rel}')
    report={'source_files':len(paths),'python_syntax_checked':compiled,'clean_notebooks':notebooks,
            'redacted_source_files':len(manifest['redactions']),
            'historical_absolute_path_files':sorted(portable),'errors':errors}
    print(json.dumps(report,indent=2))
    return bool(errors)

if __name__=='__main__':sys.exit(main())
