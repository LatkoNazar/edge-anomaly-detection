"""Keep the published research reachable from the inspection station."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from paper.verify import audit

ROOT = Path(__file__).resolve().parents[1]


def test_paper_navigation():
    page = (ROOT / "web/index.html").read_text()
    url = "https://github.com/LatkoNazar/edge-anomaly-detection/blob/master/docs/paper.md"
    assert page.count(f'href="{url}"') == 2
    for name in ("README.md", "README.uk.md"):
        assert "](docs/paper.md)" in (ROOT / name).read_text()


def test_relative_document_links():
    for directory in ("", "docs", "paper", "quality"):
        for page in (ROOT / directory).glob("*.md"):
            for link in re.findall(r"\]\(([^)]+)\)", page.read_text()):
                url = urlsplit(link)
                if url.scheme or not url.path:
                    continue
                target = page.parent / unquote(url.path)
                assert target.exists(), (page, link)
                assert target.suffix.lower() != ".pdf", (page, link)


def test_published_operating_points(capsys):
    audit()
    output = capsys.readouterr().out.splitlines()
    runs = {line.split()[0]: line.split()[1:5] for line in output[1:5]}
    for backend in ("live", "replay"):
        assert runs[backend] == ["1220", "425", "42", "38"]
    for backend in ("indexed", "cpu_live"):
        assert runs[backend] == ["1218", "427", "40", "40"]
    assert "indexed vs replay: 4 differences" in output
