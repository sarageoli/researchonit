"""Inventory profiles: validation, personal profiles, the Settings choice, the
API the web UI reads, and the parts of the app that name the categories."""

import pytest
from fastapi.testclient import TestClient

from kb import profiles, settings

CHEMISTRY = """
label: Catalysis
domain: a literature review on heterogeneous catalysis
example_name: Pt/Al2O3
facets:
  - id: catalysts
    label: Catalysts
    description: Named catalysts or catalyst materials.
    roles:
      proposed: new in this paper
      tested: used in the experiments
    question_words: 'catalysts?'
    scan: true
    kind: true
  - id: reactions
    label: Reactions
    description: Chemical reactions studied.
    roles: [studied, discussed]
    kind: true
role_questions:
  introduces: {catalysts: proposed}
example_questions:
  - label: Compare
    question: "Which catalysts are most active?"
  - Which reactions are studied most?
"""


def test_built_in_profiles_load_with_their_examples():
    for name in ('agent-security', 'ml-general'):
        profile = profiles.load_profile(name)
        assert profile.name == name and profile.facets and profile.example_questions and profile.example_name
    security = profiles.load_profile('agent-security')
    assert security.kind_ids == ('benchmarks', 'attacks', 'defenses', 'metrics')
    assert security.categories_text() == 'benchmarks, attacks, defenses, metrics or baselines'
    assert 'attacks: proposed | evaluated | discussed' in security.roles_text()


def test_a_profile_from_text_is_checked():
    profile = profiles.parse_profile(CHEMISTRY)
    assert profile.ids == ('catalysts', 'reactions') and profile.roles['reactions'] == ('studied', 'discussed')
    assert profile.example_questions == (('Compare', 'Which catalysts are most active?'),
                                         ('Ask', 'Which reactions are studied most?'))
    assert profile.to_dict()['example_name'] == 'Pt/Al2O3'
    bad = {
        'not: [valid': 'not valid YAML',
        'facets: []': 'at least one facet',
        'facets: [{id: Bad Id, roles: [a]}]': 'lowercase',
        'facets: [{id: a, roles: [x]}, {id: a, roles: [y]}]': 'unique',
        'facets: [{id: a}]': 'no roles',
        "facets: [{id: a, roles: [x], question_words: '(unclosed'}]": 'regular expression',
        'facets: [{id: a, roles: [x]}]\nrole_questions: {introduces: {a: y}}': 'role_questions',
        'facets: [{id: a, roles: [x]}]\nexample_questions: [3]': 'example question',
    }
    for text, message in bad.items():
        with pytest.raises(profiles.ProfileError, match=message):
            profiles.parse_profile(text)


def test_personal_profiles_are_saved_listed_and_deleted():
    saved = profiles.save('chemistry', CHEMISTRY)
    assert saved.name == 'chemistry' and (profiles.user_profiles_dir() / 'chemistry.yaml').is_file()
    assert 'chemistry' in profiles.available()
    entry = next(p for p in profiles.describe_all() if p['name'] == 'chemistry')
    assert entry == {'name': 'chemistry', 'builtin': False, 'overrides_builtin': False, 'active': False,
                     'label': 'Catalysis', 'categories': ['Catalysts', 'Reactions'], 'error': ''}
    assert profiles.load_profile('chemistry').ids == ('catalysts', 'reactions')
    with pytest.raises(profiles.ProfileError):
        profiles.save('Bad Name', CHEMISTRY)
    with pytest.raises(profiles.ProfileError):
        profiles.save('broken', 'facets: []')
    assert not (profiles.user_profiles_dir() / 'broken.yaml').exists()  # nothing written when invalid
    profiles.delete('chemistry')
    assert 'chemistry' not in profiles.available()
    with pytest.raises(profiles.ProfileError):
        profiles.delete('agent-security')  # built-in files are never deleted


def test_your_copy_of_a_built_in_profile_takes_its_place():
    builtin = profiles.read_text('ml-general')
    profiles.save('ml-general', builtin.replace('label: Machine learning (general)', 'label: My ML'))
    assert profiles.load_profile('ml-general').label == 'My ML'
    assert profiles.PROFILES_DIR.joinpath('ml-general.yaml').read_text(encoding='utf-8') == builtin  # untouched
    entry = next(p for p in profiles.describe_all() if p['name'] == 'ml-general')
    assert entry['overrides_builtin'] and not entry['builtin']
    profiles.delete('ml-general')  # back to the built-in one
    assert profiles.load_profile('ml-general').label == 'Machine learning (general)'


def test_the_profile_in_use_cannot_be_deleted(monkeypatch):
    profiles.save('chemistry', CHEMISTRY)
    monkeypatch.setenv('KB_PROFILE', 'chemistry')
    with pytest.raises(profiles.ProfileError, match='in use'):
        profiles.delete('chemistry')


def test_settings_offer_every_profile(monkeypatch):
    profiles.save('chemistry', CHEMISTRY)
    monkeypatch.delenv('KB_PROFILE', raising=False)
    field = next(f for f in settings.describe()['fields'] if f['name'] == 'KB_PROFILE')
    assert field['value'] == 'agent-security' and not field['live']
    assert {'agent-security', 'ml-general', 'chemistry'} <= set(field['choices'])
    assert field['choice_labels']['chemistry'] == 'Catalysis (chemistry)'
    with pytest.raises(settings.SettingsError):
        settings._validate('KB_PROFILE', 'no-such-profile')
    assert settings._validate('KB_PROFILE', 'chemistry') == 'chemistry'


def test_profile_api(monkeypatch):
    from kb.api.app import create_app

    monkeypatch.delenv('KB_PROFILE', raising=False)
    client = TestClient(create_app())
    active = client.get('/api/profile').json()
    assert active['name'] == 'agent-security' and active['facets'][0]['id'] == 'benchmarks'
    assert active['example_questions'] and active['example_name'] == 'AgentDojo'
    # Without a facet the inventory opens on the profile's first category
    assert client.get('/api/inventory').json()['facet'] == 'benchmarks'
    assert client.get('/api/inventory?facet=nope').status_code == 400

    listing = client.get('/api/settings/profiles').json()
    assert listing['active'] == 'agent-security' and {p['name'] for p in listing['profiles']} >= {'agent-security'}
    assert 'facets:' in client.get('/api/settings/profiles/ml-general').json()['text']
    assert client.get('/api/settings/profiles/nothing').status_code == 400
    checked = client.post('/api/settings/profiles/check', json={'text': CHEMISTRY}).json()
    assert [f['id'] for f in checked['profile']['facets']] == ['catalysts', 'reactions']
    assert 'error' in client.post('/api/settings/profiles/check', json={'text': 'facets: []'}).json()
    saved = client.put('/api/settings/profiles/chemistry', json={'text': CHEMISTRY}).json()
    assert saved['name'] == 'chemistry' and not saved['active']
    assert client.put('/api/settings/profiles/x', json={'text': 'facets: []'}).status_code == 400
    assert client.delete('/api/settings/profiles/chemistry').json()['status'] == 'success'
    assert client.delete('/api/settings/profiles/agent-security').status_code == 400


def test_agent_tool_and_cli_help_name_the_profile_categories():
    from scripts import rag

    assert '{inventory_categories}' not in rag.SYSTEM_PROMPT
    assert rag.PROFILE.categories_text() in rag.SYSTEM_PROMPT
    assert rag.PROFILE.categories_text() in rag.INVENTORY_TOOL_DOC
    assert ' | '.join(rag.FACETS) in rag.HELP and '{categories}' not in rag.HELP


def test_inventory_evaluation_follows_the_profile():
    from scripts import eval_inventory

    active = profiles.active_profile()
    assert eval_inventory.KIND_FACETS == active.kind_ids
    assert eval_inventory.MODEL_FREE_FACETS == tuple(f.id for f in active.facets if f.exclude_model_names)
