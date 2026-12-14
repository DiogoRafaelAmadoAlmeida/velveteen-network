import os
import stat

import pytest

from velveteen import holochain_bridge


def test_token_renewal_is_atomic_and_preserves_signing_credentials(tmp_path, monkeypatch):
    token = tmp_path / "app.token"
    signing = tmp_path / "app.signing.token"
    holochain_bridge.write_secret_file(token, "b2xk")
    holochain_bridge.write_secret_file(signing, "signing credentials")

    def issue(payload):
        assert payload["app_port"] == 8889
        return {"token_base64": "bmV3"}

    monkeypatch.setattr(holochain_bridge, "call_holochain", issue)
    settings = dict(admin_url="ws://127.0.0.1:8888", app_id="pilot", output_path=token, app_port=8889)
    with pytest.raises(ValueError, match="pass --replace"):
        holochain_bridge.issue_app_token(**settings)

    with token.open() as old_handle:
        holochain_bridge.issue_app_token(**settings, replace=True)
        assert old_handle.read() == "b2xk\n"

    assert holochain_bridge.read_secret_file(token) == "bmV3"
    assert stat.S_IMODE(token.stat().st_mode) == 0o600
    assert signing.read_text() == "signing credentials\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["app.signing.token", "app.token"]

    def fail_replace(*_):
        raise OSError("replacement failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        holochain_bridge.issue_app_token(**settings, replace=True)
    assert holochain_bridge.read_secret_file(token) == "bmV3"


def test_token_renewal_rejects_symlink_before_issuing(tmp_path, monkeypatch):
    destination = tmp_path / "private"
    destination.write_text("untouched")
    token = tmp_path / "token"
    token.symlink_to(destination)
    monkeypatch.setattr(holochain_bridge, "call_holochain", lambda _: pytest.fail("token was issued"))
    with pytest.raises(ValueError, match="regular file"):
        holochain_bridge.issue_app_token(
            admin_url="ws://127.0.0.1:8888", app_id="pilot", output_path=token, replace=True,
        )
    assert destination.read_text() == "untouched"


def test_running_client_uses_atomically_renewed_token(tmp_path, monkeypatch):
    token = tmp_path / "app.token"
    holochain_bridge.write_secret_file(token, "b2xk")
    client = holochain_bridge.HolochainClient(
        admin_url="ws://127.0.0.1:8888", app_url="ws://127.0.0.1:8889", token_file=token,
    )
    newer = tmp_path / "new.token"
    holochain_bridge.write_secret_file(newer, "bmV3")
    os.replace(newer, token)
    monkeypatch.setattr(holochain_bridge, "call_holochain", lambda payload: payload["app_token"])
    assert client.call("local-agent") == "bmV3"
