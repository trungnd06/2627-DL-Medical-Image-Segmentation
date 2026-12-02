"""Compile the ACL report and check the main-content page limit."""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from src.datasets.common import file_sha256, find_project_root


def build_report(project_root, *, compiler=None, engine='tectonic'):
    root = Path(project_root).resolve()
    report = root / 'report'
    source = json.loads((report / 'template-source.json').read_text(encoding='utf-8'))
    for name, checksum in source['files_sha256'].items():
        if file_sha256(report / name) != checksum:
            raise ValueError(f'Official ACL template changed: {name}')
    executable = str((root / compiler).resolve()) if compiler else shutil.which(engine)
    if not executable or not Path(executable).is_file():
        raise FileNotFoundError(f'Install {engine}, use Overleaf with XeLaTeX, or pass --compiler PATH (see README)')
    destination = root / 'logs/report-build'
    destination.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, TECTONIC_CACHE_DIR=str(root / 'logs/report-tools/cache'))
    if engine == 'tectonic':
        command = [executable, 'main.tex', '--keep-logs', '--keep-intermediates', '--outdir', str(destination)]
    else:
        command = [executable, '-xelatex', '-interaction=nonstopmode', '-halt-on-error',
                   '-outdir=' + str(destination), 'main.tex']
    subprocess.run(command, cwd=report, env=environment, check=True)
    auxiliary = (destination / 'main.aux').read_text(encoding='utf-8')
    main_labels = ('sec:mainend', 'fig:unet', 'fig:curves', 'fig:examples',
                   'tab:architecture', 'tab:pretraining', 'tab:loss', 'tab:sizes', 'tab:sam')
    page_numbers = []
    for label in main_labels:
        match = re.search(r'\\newlabel\{' + re.escape(label) + r'\}\{\{[^}]*\}\{(\d+)\}', auxiliary)
        if match is None:
            raise ValueError(f'Cannot verify the page of main content: {label}')
        page_numbers.append(int(match.group(1)))
    pages = max(page_numbers)
    if pages > 8:
        raise ValueError(f'Main content exceeds 8 pages: {pages}')
    log = (destination / 'main.log').read_text(encoding='utf-8', errors='replace')
    if re.search(r'Missing character:|(?:Citation|Reference)[^\n]*undefined|There were undefined', log):
        raise ValueError('PDF contains missing characters or unresolved citations/references; inspect logs/report-build/main.log')
    bibliography_log = (destination / 'main.blg').read_text(encoding='utf-8', errors='replace')
    if re.search(r'There (?:was|were).*error|Illegal,|I couldn.t open', bibliography_log):
        raise ValueError('BibTeX reported an error; inspect logs/report-build/main.blg')
    if 'Overfull \\hbox' in log:
        raise ValueError('Text exceeds a column boundary; inspect logs/report-build/main.log')
    output = report / 'Nhom12_DeTai02.pdf'
    shutil.copyfile(destination / 'main.pdf', output)
    print(f'PDF: {output}\nMain content: {pages}/8 pages')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    parser.add_argument('--engine', choices=('tectonic', 'latexmk'), default='tectonic')
    parser.add_argument('--compiler', help='Optional path to the compiler executable, relative to the project or absolute')
    args = parser.parse_args()
    build_report(find_project_root(args.project_root), compiler=args.compiler, engine=args.engine)
