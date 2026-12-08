import os

from streamlit.testing.v1 import AppTest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_app_starts_without_files_or_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Upload one or more files" in i.value for i in at.info)


def _sample_run(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=60).run()
    at.button[0].click().run()          # "Try it with the sample files"
    assert not at.exception, at.exception
    return at


def test_samples_end_to_end(monkeypatch):
    at = _sample_run(monkeypatch)
    assert any("Valid Apache Ossie 0.3.0.dev0" in s.value for s in at.success)
    assert len(at.tabs) == 7
    labels = [b.label for b in at.button]
    assert any(l.startswith("✨ Suggest") for l in labels)
    ai = next(b for b in at.button if b.label.startswith("✨ Suggest"))
    assert ai.disabled                  # no key: AI off, model still complete


def test_rename_dataset_and_key(monkeypatch):
    at = _sample_run(monkeypatch)
    at.text_input[0].set_value("Retail Demo").run()
    assert not at.exception
    yaml_code = at.code[0].value
    assert yaml_code.splitlines()[1] == "name: retail_demo"
