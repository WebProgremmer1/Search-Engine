import json
import threading
import urllib.error
import urllib.request

import pytest

from server import make_server


@pytest.fixture(scope="module")
def base_url():
    server = make_server(0)          # port 0: the OS picks a free port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def get(url):
    with urllib.request.urlopen(url) as response:
        return response.status, response.headers["Content-Type"], response.read()


def test_page_is_served(base_url):
    status, kind, body = get(base_url + "/")
    assert status == 200 and kind.startswith("text/html")
    assert b"<title>" in body


def test_static_files(base_url):
    assert get(base_url + "/app.js")[1].startswith("text/javascript")
    assert get(base_url + "/style.css")[1].startswith("text/css")


def test_search_api(base_url):
    status, kind, body = get(base_url + "/api/search?q=python&rank=cosine")
    data = json.loads(body)
    assert status == 200 and kind == "application/json"
    assert data["results"][0]["doc"] == "doc0.txt"


def test_boolean_flags_parse(base_url):
    data = json.loads(get(base_url + "/api/search?q=learning&feedback=1&stem=0")[2])
    assert data["expanded"] is not None


def test_unknown_endpoint_is_404_json(base_url):
    with pytest.raises(urllib.error.HTTPError) as error:
        get(base_url + "/api/nope")
    assert error.value.code == 404
    assert "error" in json.loads(error.value.read())


def test_bad_parameter_is_400_json(base_url):
    with pytest.raises(urllib.error.HTTPError) as error:
        get(base_url + "/api/search?q=python&rank=magic")
    assert error.value.code == 400


def test_no_path_traversal(base_url):
    with pytest.raises(urllib.error.HTTPError) as error:
        get(base_url + "/..%2Fapi.py")
    assert error.value.code == 404
