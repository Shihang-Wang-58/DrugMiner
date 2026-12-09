"""The local quick start works without mail; public/remote requests stay gated."""
import pytest


@pytest.fixture
def local_app(tmp_path, monkeypatch):
    monkeypatch.setenv('DRUGMINER_DB_PATH', str(tmp_path/'accounts.sqlite3'))
    monkeypatch.setenv('DRUGMINER_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('DRUGMINER_LOCAL_REGISTRATION', 'true')
    monkeypatch.setenv('DRUGMINER_PUBLIC_DEPLOYMENT', 'false')
    monkeypatch.setenv('DRUGMINER_REQUIRE_EMAIL_SMTP', 'true')
    monkeypatch.delenv('DRUGMINER_ALLOW_UNVERIFIED_LOGIN', raising=False)
    from fastapi import FastAPI
    from ouroboros_agent.api.routes import auth
    from ouroboros_agent.core import auth_storage
    monkeypatch.setattr(auth_storage, '_INITIALIZED', False)
    monkeypatch.setattr(auth, '_email_is_configured', lambda: False)
    def no_mail(*args, **kwargs):
        raise AssertionError('The local setup must not attempt to send email')
    monkeypatch.setattr(auth, '_send_verification_email', no_mail)
    monkeypatch.setattr(auth, '_apply_auth_rate_limits', lambda *args, **kwargs: None)
    app=FastAPI()
    app.include_router(auth.router)
    return app


def test_local_registration_can_authenticate_without_mail(local_app):
    from fastapi.testclient import TestClient
    with TestClient(local_app, base_url='http://127.0.0.1:8001', client=('127.0.0.1',12345)) as client:
        credentials={'email':'local-test@example.org','password':'local-test-password'}
        response=client.post('/auth/register',json=credentials)
        assert response.status_code==200
        assert response.json()['email_sent'] is False
        login=client.post('/auth/login',json=credentials)
        assert login.status_code==200
        token=login.json()['access_token']
        me=client.get('/auth/me',headers={'Authorization':'Bearer '+token})
        assert me.status_code==200
        assert me.json()['is_verified'] is True
        assert me.json()['role']=='user'
        assert client.get('/auth/me').status_code==401


@pytest.mark.parametrize('peer,base_url,public,enabled,headers', [
    ('127.0.0.1','http://127.0.0.1:8001','true','true',{}),
    ('127.0.0.1','http://127.0.0.1:8001','false','false',{}),
    ('192.0.2.2','http://127.0.0.1:8001','false','true',{}),
    ('127.0.0.1','http://drugminer.example','false','true',{}),
    ('192.0.2.2','http://127.0.0.1:8001','false','true',{'X-Forwarded-For':'127.0.0.1'}),
])
def test_mail_free_registration_is_not_enabled_elsewhere(local_app, monkeypatch, peer, base_url, public, enabled, headers):
    from fastapi.testclient import TestClient
    from ouroboros_agent.core.auth import get_user_by_email
    monkeypatch.setenv('DRUGMINER_PUBLIC_DEPLOYMENT',public)
    monkeypatch.setenv('DRUGMINER_LOCAL_REGISTRATION',enabled)
    with TestClient(local_app,base_url=base_url,client=(peer,12345)) as client:
        response=client.post('/auth/register',json={'email':'blocked@example.org','password':'local-test-password'},headers=headers)
    assert response.status_code==503
    assert get_user_by_email('blocked@example.org') is None
