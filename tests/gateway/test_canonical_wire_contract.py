"""The canonical dispatcher speaks only the declared wire contract (``tui_gateway/contracts``)."""
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_group_controls import GROUP_METHODS
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway.contracts.registry import CANONICAL_METHODS, METHODS


@pytest.fixture
def owner(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned',
                                     instance_id='current', epoch=epoch, persistence=db)
        authority.sessions['s'] = LiveSession(None, 'route')
        yield AuthorityConnection(authority, object(), {'user_id': 'owner'}), db


def test_every_canonical_verb_has_a_declared_contract(owner):
    """Each name the authority answers is a ``METHODS`` (shared with the sidecar) or
    ``CANONICAL_METHODS`` declaration, so it is rendered into the generated TypeScript and
    OpenRPC; and no canonical declaration outlives its handler."""
    connection, _ = owner
    served = set(connection.handlers()) | set(GROUP_METHODS) | {'profiles.list'}
    assert sorted(served - set(METHODS) - set(CANONICAL_METHODS)) == []
    assert sorted(set(CANONICAL_METHODS) - served) == []


@pytest.mark.asyncio
async def test_declared_params_gate_canonical_verbs_before_their_handlers(owner):
    """An unknown or missing key is ``4001 invalid_params`` naming the field, including verbs
    whose handlers only ``.get`` their keys; a well-formed call is unaffected."""
    connection, db = owner
    revision = db.sessions.get('s').runtime_revision
    mutate = {'session_id': 's', 'request_id': 'r1', 'expected_revision': revision,
              'operation': 'rename', 'payload': {'title': 'Declared'}}
    try:
        for method, params, field in (
                ('prompt.receipt', {'session_id': 's', 'admission_id': 'a', 'bogus': 1}, 'bogus'),
                ('prompt.cancel', {'session_id': 's', 'bogus': 1}, 'bogus'),
                ('session.mutate', {**mutate, 'expected_revison': revision}, 'expected_revison')):
            response = await connection.dispatch({'id': 1, 'method': method, 'params': params})
            assert response['error']['code'] == 4001, (method, response)
            assert response['error']['data']['reason'] == 'invalid_params'
            assert field in response['error']['data']['fields'], (method, response)
        applied = await connection.dispatch({'id': 2, 'method': 'session.mutate', 'params': mutate})
        CANONICAL_METHODS['session.mutate'].result.model_validate(applied['result'])
        assert db.sessions.get('s').title == 'Declared'
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_session_resume_accepts_inline_images(owner):
    """Remote clients (Pantheon) send ``inline_images=false`` on ``session.resume``; the canonical
    gateway accepts it and renders image parts as ``[image]`` instead of inline data URIs."""
    connection, db = owner
    seed_messages(db, 's', {
        'role': 'user',
        'content': [
            {'type': 'text', 'text': 'look'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}},
        ],
    })
    try:
        resumed = await connection.dispatch({
            'id': 1, 'method': 'session.resume',
            'params': {'session_id': 's', 'inline_images': False, 'display_projection': True},
        })
        assert 'error' not in resumed, resumed
        contents = [m.get('content') for m in resumed['result']['messages']]
        assert any('[image]' in c and 'data:image/png' not in c for c in contents if isinstance(c, str)), contents
        display_contents = [m.get('text') for m in resumed['result']['display_messages']]
        assert any(
            '[image]' in c and 'data:image/png' not in c for c in display_contents if isinstance(c, str)
        ), resumed['result']['display_messages']

        omitted = await connection.dispatch({
            'id': 2, 'method': 'session.resume',
            'params': {'session_id': 's', 'omit_messages': True, 'inline_images': False},
        })
        assert 'error' not in omitted, omitted
        assert omitted['result']['messages'] == []
    finally:
        await connection.close()
