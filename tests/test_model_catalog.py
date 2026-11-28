import argparse

import pytest

from scripts import model_catalog
from scripts.rag import _same_model


def test_every_task_has_exactly_one_default():
    for task in model_catalog.TASKS:
        defaults = [m for m in model_catalog.options(task) if task in m.defaults]
        assert len(defaults) == 1, task
        assert model_catalog.default_ref(task) == defaults[0].ref


def test_task_requirements_are_respected():
    assert all(m.tools for m in model_catalog.options('explore'))
    assert all(m.structured_output for m in model_catalog.options('summary'))
    assert all(m.vision for m in model_catalog.options('vision'))
    with pytest.raises(ValueError):
        model_catalog.options('poetry')


def test_aliases_and_refs_resolve():
    assert model_catalog.resolve('flash') == 'gemini:gemini-3.8-flash'
    assert model_catalog.resolve('gemini-3.5-flash-lite') == 'gemini:gemini-3.5-flash-lite'
    assert model_catalog.resolve('openrouter:nvidia/nemotron-3-super-120b-a12b:free') == \
        'openrouter:nvidia/nemotron-3-super-120b-a12b:free'
    assert model_catalog.resolve('ollama:qwen3:8b', warn=False) == 'ollama:qwen3:8b'  # passed through


def test_availability_needs_key_and_listing(monkeypatch):
    nemotron = model_catalog.find('nemotron')
    monkeypatch.delenv('OPENROUTER_API_KEY', raising=False)
    assert model_catalog.availability(nemotron) == (False, 'Set OPENROUTER_API_KEY in .env')
    monkeypatch.setenv('OPENROUTER_API_KEY', 'k')
    assert model_catalog.availability(nemotron, {'nvidia/nemotron-3-super-120b-a12b:free'}) == (True, '')
    assert model_catalog.availability(nemotron, set())[0] is False
    assert model_catalog.availability(nemotron, None) == (True, '')  # offline: never disable


def test_list_models_action_exits_without_required_args(capsys):
    parser = argparse.ArgumentParser()
    parser.add_argument('document_path')
    parser.add_argument('--list-models', action=model_catalog.ListModelsAction)
    with pytest.raises(SystemExit):
        parser.parse_args(['--list-models'])
    assert 'Models for summary' in capsys.readouterr().out


def test_same_model_tolerates_provider_spelling():
    assert _same_model('models/gemini-3.8-flash', 'gemini-3.8-flash')
    assert _same_model('nvidia/nemotron-3-super-120b-a12b', 'nvidia/nemotron-3-super-120b-a12b:free')
    assert _same_model('', 'gemini-3.8-flash')
    assert not _same_model('gemini-3.5-flash-lite', 'gemini-3.8-flash')
