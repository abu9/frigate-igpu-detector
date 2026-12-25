import builtins

from frigate_igpu_detector import cli
from frigate_igpu_detector.cli import _parse_env_blob, _parse_proc_environ


def test_parse_env_blob():
    blob = 'A=1 B=two C="x y"'
    assert _parse_env_blob(blob) == {"A": "1", "B": "two", "C": "x y"}


def test_parse_env_blob_ignores_tokens_without_equals():
    assert _parse_env_blob("A=1 junk B=2") == {"A": "1", "B": "2"}


def test_parse_proc_environ():
    raw = b"A=1\0B=two\0C=x=y\0"
    assert _parse_proc_environ(raw) == {"A": "1", "B": "two", "C": "x=y"}


def test_no_subcommand_prints_help(capsys):
    assert cli.main([]) == 0
    output = capsys.readouterr().out
    assert "usage: fzd" in output
    assert "fzd serve" in output


def test_preflight_fails_without_ncnn_for_ncnn_backend(monkeypatch, tmp_path, capsys):
    real_import = builtins.__import__
    attempted = []

    def fake_import(name, *args, **kwargs):
        if name in ("ncnn", "openvino"):
            attempted.append(name)
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(cli, "_deployed_environment", lambda unit: ({}, "test"))
    monkeypatch.setenv("FRIGATE_ZMQ_BACKEND", "ncnn-vulkan")
    monkeypatch.setenv("FRIGATE_ZMQ_BIND", "tcp://127.0.0.1:5555")
    monkeypatch.setenv("FRIGATE_ZMQ_MODEL_DIR", str(tmp_path))

    assert cli._preflight() == 1
    output = capsys.readouterr().out
    assert "preflight failed" in output
    assert attempted == ["ncnn"]


def test_preflight_ncnn_backend_does_not_probe_openvino(monkeypatch, tmp_path, capsys):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ncnn":
            return object()
        if name == "openvino":
            raise AssertionError("OpenVINO must not be imported for ncnn-vulkan")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(cli, "_deployed_environment", lambda unit: ({}, "test"))
    monkeypatch.setattr(
        "frigate_igpu_detector.server.find_pnnx", lambda: "/usr/bin/pnnx"
    )
    monkeypatch.setenv("FRIGATE_ZMQ_BACKEND", "ncnn-vulkan")
    monkeypatch.setenv("FRIGATE_ZMQ_BIND", "tcp://127.0.0.1:5555")
    monkeypatch.setenv("FRIGATE_ZMQ_MODEL_DIR", str(tmp_path))

    assert cli._preflight() == 0
    output = capsys.readouterr().out
    assert "[ OK ] ncnn" in output
    assert "[ OK ] pnnx" in output
    assert "openvino" not in output.lower()
    assert "preflight passed" in output


def test_preflight_openvino_backend_does_not_probe_ncnn_or_pnnx(monkeypatch, tmp_path, capsys):
    real_import = builtins.__import__

    class FakeCore:
        available_devices = ["CPU"]

    def fake_import(name, *args, **kwargs):
        if name == "openvino":
            from types import SimpleNamespace

            return SimpleNamespace(Core=FakeCore)
        if name == "ncnn":
            raise AssertionError("ncnn must not be imported for openvino")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(cli, "_deployed_environment", lambda unit: ({}, "test"))
    monkeypatch.setattr(
        "frigate_igpu_detector.server.find_pnnx",
        lambda: (_ for _ in ()).throw(AssertionError("pnnx must not be checked")),
    )
    monkeypatch.setenv("FRIGATE_ZMQ_BACKEND", "openvino")
    monkeypatch.setenv("FRIGATE_ZMQ_BIND", "tcp://127.0.0.1:5555")
    monkeypatch.setenv("FRIGATE_ZMQ_MODEL_DIR", str(tmp_path))

    assert cli._preflight() == 0
    output = capsys.readouterr().out
    assert "[ OK ] openvino: CPU plugin" in output
    assert "preflight passed" in output
