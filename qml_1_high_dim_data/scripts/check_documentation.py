"""Check repository documentation for damaged Markdown and broken local links."""
import argparse
import json
import os
from pathlib import Path
import re
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
SKIP = {'.git', '.venv', 'venv', '__pycache__', '.ipynb_checkpoints',
        'node_modules', 'build', 'dist', 'figures_preview'}
SUFFIXES = {'.md', '.mdx', '.rst', '.txt', '.ipynb'}


def text_issues(text):
    """Detect escaping in images and file names, preserving math and Windows paths."""
    text = re.sub(r'\$\$.*?\$\$|\$[^$\n]+\$',
                  lambda m: '\n' * m[0].count('\n'), text, flags=re.S)
    issues = []
    for number, line in enumerate(text.splitlines(), 1):
        if re.search(r'!\\+\[', line):
            issues.append((number, 'Escaped image marker prevents the image from rendering.'))
        if 'pip install' in line and re.search(r'\.\\+\[', line):
            issues.append((number, 'Escaped dependency extras in an installation command.'))
        for token in re.findall(r'[^\s`<>"()\[\]{}]+', line):
            if re.match(r'^(?:[A-Za-z]:|\.{1,2})\\|^\\\\[A-Za-z]', token):
                continue
            filename = re.search(r'\.(?:py|ipynb|json|md|png|svg|csv|txt|npz|joblib)\b', token)
            if re.search(r'\\+[_*]', token) and ('/' in token or filename):
                issues.append((number, f'Escaped file name or path: {token}'))
    return issues


def check_repository(root):
    issues, count = [], 0
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = sorted(d for d in subdirs if d not in SKIP)
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix.lower() not in SUFFIXES and name not in {'README', 'LICENSE'}:
                continue
            count += 1
            text = path.read_text(encoding='utf-8-sig')
            documents = [('', text, {})]
            if path.suffix == '.ipynb':
                documents = [(f'cell {i + 1}: ', ''.join(cell['source']), cell.get('attachments', {}))
                             for i, cell in enumerate(json.loads(text)['cells'])
                             if cell['cell_type'] == 'markdown']
            relative = path.relative_to(root).as_posix()
            for prefix, body, attachments in documents:
                issues.extend(f'{relative}: {prefix}line {line}: {message}'
                              for line, message in text_issues(body))
                if path.suffix.lower() not in {'.md', '.mdx', '.ipynb'}:
                    continue
                for match in re.finditer(r'\]\(([^)]+)\)', body):
                    link = match[1].strip().strip('<>')
                    if link.startswith('attachment:'):
                        if link[11:] not in attachments:
                            issues.append(f'{relative}: missing attachment {link}')
                        continue
                    if re.match(r'[A-Za-z][A-Za-z0-9+.-]*:', link) or link.startswith('//'):
                        continue
                    target = unquote(link.split('#')[0])
                    if target and not (path.parent / target).exists():
                        issues.append(f'{relative}: {prefix}missing local target {target}')
    return count, issues


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Repository directory to check.')
    args = parser.parse_args()
    count, issues = check_repository(args.root.resolve())
    for issue in issues:
        print(issue)
    print(f'Checked {count} documentation files: {len(issues)} issues.')
    raise SystemExit(bool(issues))
