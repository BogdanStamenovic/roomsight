from __future__ import annotations

from roomsight.cli import main
from roomsight.store import Store


def _env(tmp_path, monkeypatch) -> Store:
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'home = "{tmp_path}"\n')
    monkeypatch.setenv("ROOMSIGHT_CONFIG", str(cfg))
    import roomsight.config as c
    monkeypatch.setattr(c, "CONFIG_PATH", cfg)
    return Store(tmp_path / "roomsight.db")


def test_version(capsys) -> None:
    try:
        main(["--version"])
    except SystemExit:
        pass
    assert "roomsight" in capsys.readouterr().out


def test_usage_error() -> None:
    assert main(["nope"]) == 2


def test_label_and_items(tmp_path, monkeypatch, capsys) -> None:
    s = _env(tmp_path, monkeypatch)
    i = s.new_candidate("amplifier", [1, 2, 3, 4], 1.0)
    assert main(["label", str(i), "3D", "printer"]) == 0
    assert main(["items"]) == 0
    assert "3d printer" in capsys.readouterr().out
    assert main(["label", "999", "x"]) == 1
