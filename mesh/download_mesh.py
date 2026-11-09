#!/usr/bin/env python3
"""Download current NLM MeSH XML and export records and concept-specific terms.

Python >= 3.9, standard library only.
Usage: python download_mesh.py --out-dir mesh_latest
       python download_mesh.py --year 2026 --out-dir mesh_2026
       python download_mesh.py --year 2026 --reuse --out-dir mesh_2026

Outputs: mesh_records.csv (one row per record), mesh_terms.csv (one row per
term, with its OWN concept's ScopeNote), mesh_manifest.json, and original XML.
The supplemental record Note is retained separately; it is not silently
substituted for a missing ScopeNote. English source text is not translated.
SCR changes during the year: default runs download again; --reuse is offline
reuse of existing XML and does NOT promise the latest SCR snapshot.
"""
import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

BASE = 'https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/'
RECORD_FIELDS = ['mesh_year', 'record_type', 'mesh_ui', 'preferred_term',
                 'concept_ui', 'definition', 'definition_source', 'has_definition',
                 'supplemental_note', 'tree_numbers_json', 'mapped_descriptor_uis_json',
                 'source_file']
TERM_FIELDS = ['mesh_year', 'record_type', 'mesh_ui', 'preferred_term',
               'concept_ui', 'concept_name', 'preferred_concept', 'term_ui', 'term',
               'record_preferred_term', 'concept_preferred_term', 'is_permuted_term',
               'definition', 'definition_source', 'has_definition',
               'supplemental_note', 'source_file']


def request(url):
    return urllib.request.urlopen(urllib.request.Request(
        url, headers={'User-Agent': 'MeSH-CSV-Downloader/1.0'}), timeout=180)


def latest_year():
    # Only use the public production directory, not NLM_only or preview files.
    with request(BASE) as response:
        listing = response.read().decode('utf-8')
    desc = set(re.findall(r'href=[\"\'](?:[^\"\']*/)?desc(\d{4})\.xml[\"\']', listing))
    supp = set(re.findall(r'href=[\"\'](?:[^\"\']*/)?supp(\d{4})\.xml[\"\']', listing))
    common = desc & supp
    if not common:
        raise RuntimeError('Cannot detect a common desc/supp year. Specify --year explicitly.')
    return max(map(int, common))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, path, reuse=False):
    if reuse and path.is_file():
        return {'url': url, 'file': path.name, 'reused': True,
                'sha256': file_hash(path), 'bytes': path.stat().st_size}
    tmp = path.with_suffix('.xml.part')
    for attempt in range(1, 4):
        try:
            logging.info('Downloading %s', url)
            with request(url) as response, tmp.open('wb') as output:
                headers = dict(response.headers.items())
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    output.write(chunk)
            expected = next((v for k, v in headers.items() if k.lower() == 'content-length'), None)
            if expected and tmp.stat().st_size != int(expected):
                raise OSError('Incomplete download')
            tmp.replace(path)
            return {'url': url, 'file': path.name, 'reused': False,
                    'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
                    'http_headers': headers, 'sha256': file_hash(path),
                    'bytes': path.stat().st_size}
        except (OSError, urllib.error.URLError) as exc:
            tmp.unlink(missing_ok=True)
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (403, 404):
                raise
            if attempt == 3:
                raise
            logging.warning('Download failed (%s), retrying', exc)
            time.sleep(2 ** attempt)


def text(element, path):
    child = element.find(path)
    return ''.join(child.itertext()).strip() if child is not None else ''


def extract(record, year, filename):
    descriptor = record.tag == 'DescriptorRecord'
    prefix = 'Descriptor' if descriptor else 'SupplementalRecord'
    ui = text(record, prefix + 'UI')
    name = text(record, prefix + 'Name/String')
    if not ui or not name:
        raise ValueError(f'{filename}: missing record UI or name')
    concepts = record.findall('ConceptList/Concept')
    preferred = [c for c in concepts if c.get('PreferredConceptYN') == 'Y']
    if len(preferred) != 1:
        raise ValueError(f'{ui}: expected exactly one preferred concept')
    concept = preferred[0]
    definition = text(concept, 'ScopeNote')
    common = dict(mesh_year=year, record_type='descriptor' if descriptor else 'supplemental',
                  mesh_ui=ui, preferred_term=name, source_file=filename,
                  supplemental_note=text(record, 'Note'))
    row = dict(common, concept_ui=text(concept, 'ConceptUI'), definition=definition,
               definition_source='ScopeNote' if definition else '',
               has_definition=int(bool(definition)),
               tree_numbers_json=json.dumps([e.text for e in record.findall('TreeNumberList/TreeNumber')]),
               mapped_descriptor_uis_json=json.dumps([e.text for e in record.findall(
                   'HeadingMappedToList/HeadingMappedTo/DescriptorReferredTo/DescriptorUI')]))
    terms = []
    for c in concepts:
        scope = text(c, 'ScopeNote')
        for term in c.findall('TermList/Term'):
            terms.append(dict(common, concept_ui=text(c, 'ConceptUI'),
                              concept_name=text(c, 'ConceptName/String'),
                              preferred_concept=c.get('PreferredConceptYN', ''),
                              term_ui=text(term, 'TermUI'), term=text(term, 'String'),
                              record_preferred_term=term.get('RecordPreferredTermYN', ''),
                              concept_preferred_term=term.get('ConceptPreferredTermYN', ''),
                              is_permuted_term=term.get('IsPermutedTermYN', ''),
                              definition=scope, definition_source='ScopeNote' if scope else '',
                              has_definition=int(bool(scope))))
    return row, terms


def export(paths, year, output):
    records_path = output / 'mesh_records.csv'
    terms_path = output / 'mesh_terms.csv'
    temps = [p.with_suffix('.csv.part') for p in (records_path, terms_path)]
    counts = {}
    try:
        with temps[0].open('w', encoding='utf-8-sig', newline='') as rf, \
                temps[1].open('w', encoding='utf-8-sig', newline='') as tf:
            rw = csv.DictWriter(rf, fieldnames=RECORD_FIELDS)
            tw = csv.DictWriter(tf, fieldnames=TERM_FIELDS)
            rw.writeheader()
            tw.writeheader()
            for path in paths:
                expected = 'DescriptorRecord' if path.name.startswith('desc') else 'SupplementalRecord'
                stats = dict(records=0, terms=0, records_with_definition=0, records_with_note=0)
                events = ET.iterparse(path, events=('start', 'end'))
                _, root = next(events)
                for event, node in events:
                    if event == 'end' and node.tag == expected:
                        row, terms = extract(node, year, path.name)
                        rw.writerow(row)
                        tw.writerows(terms)
                        stats['records'] += 1
                        stats['terms'] += len(terms)
                        stats['records_with_definition'] += row['has_definition']
                        stats['records_with_note'] += int(bool(row['supplemental_note']))
                        root.clear()  # bounded memory; do not clear child nodes before extraction
                if not stats['records']:
                    raise ValueError(f'{path}: no {expected} elements found')
                counts[path.name] = stats
        for tmp, final in zip(temps, (records_path, terms_path)):
            tmp.replace(final)
    finally:
        for tmp in temps:
            tmp.unlink(missing_ok=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--year', type=int, help='Override automatic detection of current public production year')
    parser.add_argument('--out-dir', type=Path, default=Path('mesh_latest'))
    parser.add_argument('--reuse', action='store_true', help='Reuse existing XML (not necessarily latest daily SCR)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    try:
        year = args.year if args.year is not None else latest_year()
        args.out_dir.mkdir(parents=True, exist_ok=True)
        logging.info('MeSH production year: %s', year)
        paths = [args.out_dir / f'{prefix}{year}.xml' for prefix in ('desc', 'supp')]
        sources = [download(BASE + p.name, p, args.reuse) for p in paths]
        counts = export(paths, year, args.out_dir)
        manifest = dict(mesh_year=year, exported_at_utc=datetime.now(timezone.utc).isoformat(),
                        sources=sources, counts=counts,
                        definition_policy='Own concept ScopeNote only; SCR Note is separate; missing values retained')
        tmp = args.out_dir / 'mesh_manifest.json.part'
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(args.out_dir / 'mesh_manifest.json')
        print(json.dumps(counts, indent=2))
        print(f'Output: {args.out_dir.resolve()}')
    except (OSError, ValueError, RuntimeError, ET.ParseError) as exc:
        logging.error('%s', exc)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
