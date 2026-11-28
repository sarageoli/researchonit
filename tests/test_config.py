"""The configuration template must work when copied as-is to .env."""

from pathlib import Path

from dotenv import dotenv_values

EXAMPLE = Path(__file__).resolve().parents[1] / '.env.example'


def test_env_example_has_no_comment_parsed_as_a_value():
    # python-dotenv reads "KEY=   # note" as the value "# note": a copied
    # template would set WEB_UI_TOKEN, API keys and base URLs to comment text.
    values = dotenv_values(EXAMPLE)
    assert not {k: v for k, v in values.items() if v and v.lstrip().startswith('#')}


def test_env_example_holds_no_secrets():
    values = dotenv_values(EXAMPLE)
    assert all(not values[k] for k in values if k.endswith(('_API_KEY', '_TOKEN')))
