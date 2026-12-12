import argparse
from pathlib import Path

from askdocs import chunk, cli

ROOT = Path(__file__).parent.parent


def test_the_handbook_is_bundled_and_small():
    passages = chunk.load_folder(cli.HANDBOOK)
    assert len({p.source for p in passages}) == 6
    assert all(len(p.text.split()) <= 120 for p in passages)


def test_demo_replays_from_the_committed_cache(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    cli.cmd_demo(argparse.Namespace(live=False))
    out = capsys.readouterr().out
    assert out.count("\nQ: ") == 5
    assert out.count("The documents do not answer this.") == 2
    assert out.count("Source: ") == 3
    assert "about 6 hours" in out and "Source: 04-returns.md" in out
