"""Download evaluation PDFs once; subsequent runs can operate offline."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pymupdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=Path('docs/evaluation/complex-documents-v1.json'))
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding='utf-8'))
    for key, relative in dataset['documents'].items():
        target = (args.dataset.parent / relative).resolve()
        expected = dataset.get('document_hashes', {}).get(key)
        if not expected:
            raise ValueError(f'Missing document_hashes for {key}')
        if target.is_file():
            payload = target.read_bytes()
        else:
            request = Request(dataset['sources'][key], headers={'User-Agent': 'DACN-Evaluation/1.0'})
            with urlopen(request, timeout=60) as response:
                payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(f'{key}: SHA256 mismatch; review source version before relabelling')
        with pymupdf.open(stream=payload, filetype='pdf') as document:
            pages = len(document)
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        print(f'{key}: verified {pages} PDF pages, SHA256 {actual}')


if __name__ == '__main__':
    main()
