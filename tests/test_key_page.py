import os
import stat
import threading
import time
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

import anyio
import httpx2
import pytest
from mcp import types
from mcp.client import Client

from traveltime_mcp import config, key_page
from traveltime_mcp.config import Config, load_config
from traveltime_mcp.context import AppContext
from traveltime_mcp.errors import InputError
from traveltime_mcp.server import LocationServer


def _server(tmp_path: Path) -> LocationServer:
    app = AppContext(
        Config(
            traveltime_app_id=None,
            traveltime_api_key=None,
            workspace=tmp_path / "ws",
        )
    )
    mcp = LocationServer(app)

    @mcp.tool()
    async def app_id() -> str:
        return str(app.config.traveltime_app_id)

    @mcp.tool()
    async def about() -> str:
        return "about"

    return mcp


def _user(fill_in: bool):
    """A user who opens the key page's link and saves the form, or declines."""

    async def answer(_ctx, params: types.ElicitRequestURLParams) -> types.ElicitResult:
        if not fill_in:
            return types.ElicitResult(action="decline")
        async with httpx2.AsyncClient() as http:
            assert "Application ID" in (await http.get(params.url)).text
            saved = await http.post(params.url, data={"app_id": " my-app ", "api_key": "my-key"})
        assert "Saved" in saved.text
        return types.ElicitResult(action="accept")

    return answer


def _text(result) -> str:
    (block,) = result.content
    return block.text


async def test_a_tool_without_keys_sends_the_user_to_the_key_page_then_runs_with_them(tmp_path):
    async with Client(_server(tmp_path), elicitation_callback=_user(fill_in=True), mode="legacy") as client:
        assert _text(await client.call_tool("app_id", {})) == "my-app"
    # Windows has no POSIX mode bits; the user's profile ACL guards the file there.
    assert os.name != "posix" or stat.S_IMODE(config.CREDENTIALS_PATH.stat().st_mode) == 0o600
    assert config.saved_keys() == ("my-app", "my-key")


async def test_the_tool_waits_for_a_form_saved_after_the_link_is_accepted(tmp_path):
    def fill_in_later(url):
        time.sleep(0.5)
        httpx2.post(url, data={"app_id": "late-app", "api_key": "late-key"})

    async def accepts_then_types(_ctx, params):
        threading.Thread(target=fill_in_later, args=(params.url,)).start()
        return types.ElicitResult(action="accept")

    async with Client(_server(tmp_path), elicitation_callback=accepts_then_types, mode="legacy") as client:
        assert _text(await client.call_tool("app_id", {})) == "late-app"


async def test_declining_the_key_page_runs_the_tool_without_keys_and_is_not_asked_again(tmp_path):
    asked = []

    async def declines(ctx, params):
        asked.append(params.url)
        return await _user(fill_in=False)(ctx, params)

    async with Client(_server(tmp_path), elicitation_callback=declines, mode="legacy") as client:
        assert _text(await client.call_tool("app_id", {})) == "None"
        assert _text(await client.call_tool("app_id", {})) == "None"
    assert len(asked) == 1
    assert config.saved_keys() is None


async def test_calls_made_together_open_one_key_page(tmp_path):
    asked, answers = [], []

    async def fills_in(ctx, params):
        asked.append(params.url)
        return await _user(fill_in=True)(ctx, params)

    async with Client(_server(tmp_path), elicitation_callback=fills_in, mode="legacy") as client:

        async def call():
            answers.append(_text(await client.call_tool("app_id", {})))

        async with anyio.create_task_group() as calls:
            for _ in range(3):
                calls.start_soon(call)
    assert len(asked) == 1
    assert answers == ["my-app"] * 3


async def test_an_unknown_argument_is_refused_before_the_key_page_opens(tmp_path):
    asked = []

    async def fills_in(ctx, params):
        asked.append(params.url)
        return await _user(fill_in=True)(ctx, params)

    async with Client(_server(tmp_path), elicitation_callback=fills_in, mode="legacy") as client:
        refused = await client.call_tool("app_id", {"bogus": 1})
        assert refused.is_error and "app_id has no parameter `bogus`" in _text(refused)
        assert not asked
        # The refusal used up nothing: the next good call still gets the key page.
        assert _text(await client.call_tool("app_id", {})) == "my-app"
    assert len(asked) == 1


async def test_about_never_asks_for_keys(tmp_path):
    async def unasked(*_):
        raise AssertionError("about asked for keys")

    async with Client(_server(tmp_path), elicitation_callback=unasked, mode="legacy") as client:
        assert _text(await client.call_tool("about", {})) == "about"


async def test_the_key_page_answers_only_at_its_token(tmp_path):
    async def wrong_path(_ctx, params):
        async with httpx2.AsyncClient() as http:
            elsewhere = params.url.rsplit("/", 1)[0] + "/guess"
            assert (await http.get(elsewhere)).status_code == 404
            assert (await http.post(elsewhere, data={"app_id": "a", "api_key": "k"})).status_code == 404
            assert (await http.post(elsewhere, content=b"\xff")).status_code == 404
        url = urlsplit(elsewhere)
        bad_length = HTTPConnection(url.hostname, url.port, timeout=5)
        bad_length.putrequest("POST", "/guess")
        bad_length.putheader("Content-Length", "abc")
        bad_length.endheaders()
        assert bad_length.getresponse().status == 404
        return types.ElicitResult(action="cancel")

    async with Client(_server(tmp_path), elicitation_callback=wrong_path, mode="legacy") as client:
        await client.call_tool("app_id", {})
    assert config.saved_keys() is None


async def test_a_connection_that_takes_no_server_requests_runs_the_tool_unasked(tmp_path):
    # The in-process client speaks the 2026-07-28 protocol, which has no back channel.
    async with Client(_server(tmp_path), elicitation_callback=_user(fill_in=True)) as client:
        assert _text(await client.call_tool("app_id", {})) == "None"


def test_a_failed_save_leaves_no_copy_of_the_key():
    config.CREDENTIALS_PATH.mkdir()
    with pytest.raises(OSError):
        key_page.save("app", "key")
    assert list(config.CREDENTIALS_PATH.parent.iterdir()) == [config.CREDENTIALS_PATH]


def test_an_unreadable_saved_file_counts_as_no_keys():
    config.CREDENTIALS_PATH.write_text("{}", encoding="utf-8")
    assert config.saved_keys() is None
    config.CREDENTIALS_PATH.write_text("not json", encoding="utf-8")
    assert config.saved_keys() is None


def test_missing_keys_say_how_to_be_asked_again(tmp_path):
    app = _server(tmp_path).app
    with pytest.raises(InputError, match="credentials missing") as missing:
        app.traveltime()
    assert config.REENTER_KEYS in str(missing.value)
    assert "~/.config/traveltime-mcp/credentials.json" in config.REENTER_KEYS


def test_keys_in_the_environment_win_over_saved_ones(monkeypatch):
    key_page.save("saved-app", "saved-key")
    monkeypatch.setenv("TRAVELTIME_APP_ID", "env-app")
    monkeypatch.setenv("TRAVELTIME_API_KEY", "env-key")
    assert load_config().traveltime_app_id == "env-app"
    monkeypatch.delenv("TRAVELTIME_API_KEY")
    assert (load_config().traveltime_app_id, load_config().traveltime_api_key) == ("saved-app", "saved-key")
