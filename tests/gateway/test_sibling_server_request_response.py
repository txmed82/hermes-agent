"""#142849: a viewer's answer to a sibling profile's server request settles it over the shared socket."""
import asyncio
import threading
from pathlib import Path

import pytest

from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
from tests.waiting import async_wait_until
from persistence_assembly import close_stores_under


class _Transport:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass


@pytest.mark.asyncio
async def test_host_socket_answers_a_sibling_profiles_sudo_request(tmp_path, monkeypatch):
    """The Desktop's shared-primary socket chats on profile beta and answers beta's ``sudo`` request with
    a response frame (which carries no profile): the waiting tool gets the password, not a timeout. A
    second socket's beta session stays its own: the first socket's beta sibling is not attached there,
    so its answer to that request id is refused and the owning socket's answer settles it."""
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id, owner_scope
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import ask_viewer, waiting
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    connections, runner = [], None
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        store = runner.session_ticket_store
        beta = runner.session_authorities.for_home(homes[2][1])

        async def open_beta_chat(request_id):
            ticket = store.mint(profile_id=str(root.resolve()), subject='uid:desk', purpose='interactive',
                                scope='host')
            grant = store.redeem(ticket, profile_id=None, purpose='interactive')
            launch = authority_for_profile_id(runner, grant['profile_id'])
            identity = {'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                        'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                        'native_bootstrap': True, 'profile_scope': 'host'}
            transport = _Transport()
            with owner_scope(launch):
                connection = AuthorityConnection(launch, transport, identity, operator=True)
                connections.append(connection)
                created = await connection.dispatch({'id': 1, 'method': 'session.create', 'params': {
                    'profile': 'beta', 'request_id': request_id, 'source': 'cli', 'cwd': str(tmp_path),
                    'model': 'm', 'toolsets': []}})
            session_id = created['result']['session_id']
            assert beta is not launch and session_id in beta.sessions
            return connection, transport, session_id

        async def ask_sudo(transport, session_id):
            events = beta.sessions[session_id].event_stream
            out = {}
            worker = threading.Thread(target=lambda: out.update(value=ask_viewer(
                events, session_id, 'sudo', {'command': 'sudo true'}, timeout=5)), daemon=True)
            worker.start()
            await async_wait_until(lambda: any(f.get('method') == 'sudo' for f in transport.frames), timeout=5,
                                   what='sudo request frame')
            rid = next(f['id'] for f in transport.frames if f.get('method') == 'sudo')
            return worker, out, rid, events

        async def answer(connection, rid, value):
            with owner_scope(connection.authority):
                await connection.dispatch({'jsonrpc': '2.0', 'id': rid, 'result': {'value': value}})

        desk, desk_transport, desk_session = await open_beta_chat('c0')
        worker, out, rid, _ = await ask_sudo(desk_transport, desk_session)
        await answer(desk, rid, 'hunter2')
        await asyncio.to_thread(worker.join, 10)
        assert out == {'value': 'hunter2'}, out

        other, other_transport, other_session = await open_beta_chat('c1')
        worker, out, rid, events = await ask_sudo(other_transport, other_session)
        assert not any(f.get('id') == rid for f in desk_transport.frames)
        await answer(desk, rid, 'leaked')
        assert waiting(events, other_session, 'sudo') and worker.is_alive() and out == {}
        await answer(other, rid, 'mine')
        await asyncio.to_thread(worker.join, 10)
        assert out == {'value': 'mine'}, out
    finally:
        for connection in connections:
            with owner_scope(connection.authority):
                await connection.close()
        for authority in getattr(runner, 'session_authorities', None) or []:
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))


@pytest.mark.asyncio
async def test_one_viewers_error_does_not_close_a_vault_card_another_viewer_can_answer(tmp_path, monkeypatch):
    """A ``chat -q`` client that submitted a turn (a restart resume, a teammate's message) is attached to
    the chat with the Desktop. It has no vault panel and answers ``vault.code`` with an error over its own
    connection: that is its decline alone, the card stays open, and the Desktop's code arrives."""
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id, owner_scope
    from gateway.session_controls import AuthorityConnection
    from gateway.session_server_requests import ask_viewer_result, waiting
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    connections, runner = [], None
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        store = runner.session_ticket_store
        beta = runner.session_authorities.for_home(homes[2][1])

        def connect():
            ticket = store.mint(profile_id=str(root.resolve()), subject='uid:desk', purpose='interactive',
                                scope='host')
            grant = store.redeem(ticket, profile_id=None, purpose='interactive')
            launch = authority_for_profile_id(runner, grant['profile_id'])
            identity = {'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                        'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                        'native_bootstrap': True, 'profile_scope': 'host'}
            transport = _Transport()
            with owner_scope(launch):
                connection = AuthorityConnection(launch, transport, identity, operator=True)
            connections.append(connection)
            return connection, transport

        desk, desk_transport = connect()
        with owner_scope(desk.authority):
            created = await desk.dispatch({'id': 1, 'method': 'session.create', 'params': {
                'profile': 'beta', 'request_id': 'c0', 'source': 'cli', 'cwd': str(tmp_path),
                'model': 'm', 'toolsets': []}})
        session_id = created['result']['session_id']
        one_shot, one_shot_transport = connect()
        with owner_scope(one_shot.authority):
            resumed = await one_shot.dispatch({'id': 2, 'method': 'session.resume',
                                               'params': {'profile': 'beta', 'session_id': session_id}})
        assert 'result' in resumed, resumed
        events = beta.sessions[session_id].event_stream
        out = {}
        worker = threading.Thread(target=lambda: out.update(result=ask_viewer_result(
            events, session_id, 'vault.code', {'site': 'example.com', 'hint': ''}, timeout=10,
            every_viewer=True)), daemon=True)
        worker.start()
        for transport in (desk_transport, one_shot_transport):
            await async_wait_until(lambda t=transport: any(f.get('method') == 'vault.code' for f in t.frames),
                                   timeout=5, what='vault.code request frame')
        rid = next(f['id'] for f in desk_transport.frames if f.get('method') == 'vault.code')
        with owner_scope(one_shot.authority):
            await one_shot.dispatch({'jsonrpc': '2.0', 'id': rid,
                                     'error': {'code': -32000, 'message': 'prompt not answered'}})
        await asyncio.sleep(0.3)
        assert waiting(events, session_id, 'vault.code') and worker.is_alive()
        with owner_scope(desk.authority):
            await desk.dispatch({'jsonrpc': '2.0', 'id': rid, 'result': {'value': '424242'}})
        await asyncio.to_thread(worker.join, 10)
        assert out == {'result': {'value': '424242'}}, out
    finally:
        for connection in connections:
            with owner_scope(connection.authority):
                await connection.close()
        for authority in getattr(runner, 'session_authorities', None) or []:
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))
