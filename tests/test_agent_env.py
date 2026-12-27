import os

from panda_pick_place.agent import load_env_file


def test_load_env_file_parses_values_without_overriding_existing(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "export AGENT_LLM_API_KEY=\"sk-test-quote\"\n"
        "AGENT_LLM_MODEL = 'qwen-test'\n"
        "AGENT_LLM_BASE_URL=https://example.invalid/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_LLM_API_KEY", "sk-already-in-env")
    monkeypatch.delenv("AGENT_LLM_MODEL", raising=False)
    monkeypatch.delenv("AGENT_LLM_BASE_URL", raising=False)

    loaded = load_env_file(env_file)

    assert loaded["AGENT_LLM_API_KEY"] == "sk-test-quote"
    assert os.environ["AGENT_LLM_API_KEY"] == "sk-already-in-env"
    assert os.environ["AGENT_LLM_MODEL"] == "qwen-test"
    assert os.environ["AGENT_LLM_BASE_URL"] == "https://example.invalid/v1"


def test_load_env_file_missing_is_noop(tmp_path):
    assert load_env_file(tmp_path / "missing.env") == {}
