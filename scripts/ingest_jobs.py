"""Adding papers: fetch a PDF from a URL (or take an upload), save it into
bib/articles, and the options of an ingestion job.

The jobs themselves are run by the scheduler (kb/scheduler.py), in-process,
with resource-aware parallelism. This module deliberately avoids importing
pdf_parser / docling.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import re
import socket
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urljoin, urlparse

import requests

from kb.config import library_dir

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = library_dir()  # LIBRARY_DIR, default bib/articles
MAX_PDF_BYTES = 100 * 1024 * 1024
USER_AGENT = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
              '(KHTML, like Gecko) Chrome/126.0 Safari/537.36')
_ARXIV = re.compile(r'arxiv\.org/(?:abs|pdf)/([^?#]+?)(?:\.pdf)?/?$', re.I)
_ACL = re.compile(r'(aclanthology\.org/[^/?#]+?)/?$', re.I)


class IngestError(ValueError):
    pass


def safe_filename(title: str) -> str:
    """Same rule as pdf_helpers.safe_filename (which imports docling_core):
    the parsed paper's doc_id is safe_filename(<PDF stem>)."""
    safe = re.sub(r'[^A-Za-z0-9._-]+', '_', title).strip('_')
    return safe or 'document'


# ----------------------------------------------------------------------
# Finding and downloading the PDF
# ----------------------------------------------------------------------


def known_pdf_url(url: str) -> Optional[str]:
    """PDF address for sites with a fixed layout (arXiv, OpenReview, ACL), else None."""
    parsed = urlparse(url)
    if (match := _ARXIV.search(f'{parsed.netloc}{parsed.path}')):
        return f'https://arxiv.org/pdf/{match.group(1)}'
    if parsed.netloc.endswith('openreview.net') and parsed.path.rstrip('/') == '/forum':
        paper_id = parse_qs(parsed.query).get('id', [''])[0]
        return f'https://openreview.net/pdf?id={paper_id}' if paper_id else None
    if parsed.netloc.endswith('aclanthology.org') and not parsed.path.endswith('.pdf'):
        match = _ACL.search(f'{parsed.netloc}{parsed.path}')
        return f'https://{match.group(1)}.pdf' if match else None
    return None


def page_meta(page: str) -> Dict[str, str]:
    """Highwire/Google Scholar tags (citation_pdf_url, citation_title) of a paper page."""
    meta: Dict[str, str] = {}
    for tag in re.findall(r'<meta\b[^>]*>', page, re.I):
        name = re.search(r'\bname\s*=\s*["\']([^"\']+)["\']', tag, re.I)
        content = re.search(r'\bcontent\s*=\s*["\']([^"\']*)["\']', tag, re.I)
        if name and content and name.group(1).lower() in ('citation_pdf_url', 'citation_title'):
            meta.setdefault(name.group(1).lower(), html.unescape(content.group(1)).strip())
    return meta


MAX_REDIRECTS = 5


def check_public_url(url: str) -> None:
    """Refuse URLs that point at this machine or the local network (the
    server would otherwise fetch internal addresses on a caller's behalf).
    INGEST_ALLOW_PRIVATE_URLS=true lifts the check, e.g. for an intranet."""
    from kb.config import get_settings

    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise IngestError(f'Not a web address: {url}')
    if get_settings().ingest_allow_private_urls:
        return
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80),
                                   type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise requests.ConnectionError(f'Cannot resolve {parsed.hostname}: {exc}') from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split('%')[0])
        if not address.is_global:
            raise IngestError(f'{parsed.hostname} is a local or private address; only public web addresses '
                              'can be added (set INGEST_ALLOW_PRIVATE_URLS=true to allow it).')


def _download(url: str) -> Tuple[bytes, str, str]:
    """(body, content type, final URL), refusing bodies over MAX_PDF_BYTES.
    Redirects are followed by hand so every hop is checked."""
    for _ in range(MAX_REDIRECTS + 1):
        check_public_url(url)
        with requests.get(url, timeout=60, stream=True, allow_redirects=False,
                          headers={'User-Agent': USER_AGENT}) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers['Location'])
                continue
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_content(1 << 16):
                body += chunk
                if len(body) > MAX_PDF_BYTES:
                    raise IngestError(f'The file is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB.')
            return bytes(body), response.headers.get('Content-Type', ''), url
    raise requests.TooManyRedirects(f'More than {MAX_REDIRECTS} redirects: {url}')


@dataclass
class FetchedPdf:
    data: bytes
    url: str
    title: str = ''


def fetch_pdf(url: str) -> FetchedPdf:
    """The PDF behind ``url``: the URL itself, the page's citation_pdf_url,
    or the arXiv / OpenReview / ACL PDF address."""
    try:
        body, content_type, final_url = _download(url)
    except requests.RequestException as exc:
        known = known_pdf_url(url)
        if not known or known == url:
            raise IngestError(f'Could not download {url}: {exc}') from exc
        body, content_type, final_url = b'', '', url
    if body.startswith(b'%PDF'):
        return FetchedPdf(body, final_url)
    meta = page_meta(body.decode('utf-8', errors='replace')) if body else {}
    candidates = [urljoin(final_url, meta['citation_pdf_url'])] if meta.get('citation_pdf_url') else []
    if (known := known_pdf_url(url)) and known not in candidates:
        candidates.append(known)
    for candidate in candidates:
        try:
            data, _, pdf_url = _download(candidate)
        except requests.RequestException:
            continue
        if data.startswith(b'%PDF'):
            return FetchedPdf(data, pdf_url, meta.get('citation_title', ''))
    kind = 'an HTML page' if 'html' in content_type.lower() else 'not a PDF'
    raise IngestError(f'No PDF found at {url} (it is {kind} without a PDF link). Paste the direct PDF link.')


def suggest_name(url: str, title: str = '', override: str = '') -> str:
    """File stem for a downloaded paper: the typed name, the paper title,
    the arXiv id, or the last part of the URL."""
    if override.strip():
        raw = Path(override.strip()).stem if override.strip().lower().endswith('.pdf') else override.strip()
    elif title:
        raw = title
    elif (match := _ARXIV.search(f'{urlparse(url).netloc}{urlparse(url).path}')):
        raw = match.group(1)
    else:
        path = urlparse(url).path.rstrip('/')
        raw = Path(path).stem if path else urlparse(url).netloc
    return safe_filename(raw)[:80].strip('._-') or 'document'


# ----------------------------------------------------------------------
# Saving into bib/articles
# ----------------------------------------------------------------------

_hash_cache: Dict[Tuple[str, int, float], str] = {}
_store_lock = threading.Lock()


def _file_hash(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime)
    if key not in _hash_cache:
        _hash_cache[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _hash_cache[key]


def store_pdf(data: bytes, name: str, dest: Path = DEFAULT_SOURCE_DIR) -> Tuple[Path, bool]:
    """Save ``data`` as ``dest/<name>.pdf``; returns (path, duplicate). A PDF
    with the same content already in ``dest`` is reused instead of copied."""
    if not data.startswith(b'%PDF'):
        raise IngestError('This file is not a PDF.')
    digest = hashlib.sha256(data).hexdigest()
    dest.mkdir(parents=True, exist_ok=True)
    with _store_lock:
        for existing in sorted(dest.rglob('*.pdf')):
            if existing.is_file() and existing.stat().st_size == len(data) and _file_hash(existing) == digest:
                return existing, True
        stem = safe_filename(name)
        path = dest / f'{stem}.pdf'
        index = 2
        while path.exists():
            path = dest / f'{stem}_{index}.pdf'
            index += 1
        path.write_bytes(data)
        return path, False


# ----------------------------------------------------------------------
# Pipeline options -> CLI arguments
# ----------------------------------------------------------------------


STAGE_ORDER = ('download', 'parse', 'embed', 'summarize', 'facets')
# Stages a job on papers already in the library can redo.
PAPER_ACTIONS = ('parse', 'embed', 'summarize', 'facets')


@dataclass
class IngestOptions:
    embed: bool = True
    summary_kinds: List[str] = field(default_factory=list)
    summary_model: str = ''
    summary_architecture: str = ''
    facets: bool = True
    facets_model: str = ''
    figures: bool = True
    describe_figures: bool = False
    ocr: bool = False
    force_summary: bool = False
    # Jobs on papers already in the library: the stages to redo.
    actions: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> 'IngestOptions':
        data = data or {}

        def strings(key: str) -> List[str]:
            value = data.get(key) or []
            return list(dict.fromkeys(str(v) for v in ([value] if isinstance(value, str) else value) if v))

        actions = strings('actions')
        unknown = [a for a in actions if a not in PAPER_ACTIONS]
        if unknown:
            raise IngestError(f'Unknown action(s) {unknown}; expected some of {list(PAPER_ACTIONS)}')
        return cls(
            embed=bool(data.get('embed', True)),
            summary_kinds=strings('summary_kinds'),
            summary_model=str(data.get('summary_model') or ''),
            summary_architecture=str(data.get('summary_architecture') or ''),
            facets=bool(data.get('facets', True)),
            facets_model=str(data.get('facets_model') or ''),
            figures=bool(data.get('figures', True)),
            describe_figures=bool(data.get('describe_figures', False)),
            ocr=bool(data.get('ocr', False)),
            force_summary=bool(data.get('force_summary', False)) or 'summarize' in actions,
            actions=actions,
        )

    def stages(self, origin: str) -> List[str]:
        """Stages of a job: ``url`` / ``upload`` add a paper; ``paper`` redoes
        ``actions`` on one already in the library (a re-parse also re-embeds)."""
        if origin == 'paper':
            wanted = set(self.actions) | ({'embed'} if 'parse' in self.actions else set())
            if not self.summary_kinds:
                wanted.discard('summarize')
            return [s for s in STAGE_ORDER if s in wanted]
        stages = (['download'] if origin == 'url' else []) + ['parse']
        if self.embed:
            stages.append('embed')
            if self.summary_kinds:
                stages.append('summarize')
        if self.facets:
            stages.append('facets')
        return stages
