"""
    Tests for the retrieval of external files named in a model (hydra_pywr.url_safety).
    They need no Hydra server and no network: http is served from 127.0.0.1 (allowed with
    HYDRA_PYWR_ALLOW_PRIVATE_HOSTS) and S3 is not contacted.
"""
import http.server
import os
import socket
import threading

import pytest

from hydra_pywr import url_safety
from hydra_pywr.url_safety import UnsafeUrlError

ENV = (url_safety.ALLOWED_HTTP_HOSTS_ENV, url_safety.ALLOW_PRIVATE_ENV, url_safety.TIMEOUT_ENV,
       url_safety.MAX_BYTES_ENV, url_safety.ALLOWED_S3_BUCKETS_ENV)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def datadir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return str(d)


# ---- local paths ------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "http://host/../../../../etc/cron.d/x",
    "http://host/a/../../x",
    "s3://bucket/../../../x",
    "s3://bucket/%2e%2e/%2e%2e/x",
    "http://host/a\\..\\..\\x",
    "http://host/a\x00b",
])
def test_paths_that_leave_the_data_dir_are_refused(url, datadir, tmp_path):
    with pytest.raises(UnsafeUrlError):
        url_safety.url_to_local_path(url, datadir)
    assert sorted(os.listdir(tmp_path)) == ["data"]
    assert os.listdir(datadir) == []


def test_absolute_looking_paths_stay_inside(datadir):
    path = url_safety.url_to_local_path("http:////etc/passwd", datadir)
    assert path.startswith(os.path.realpath(datadir) + os.sep)
    path = url_safety.url_to_local_path("file:///etc/passwd", datadir)
    assert path.startswith(os.path.realpath(datadir) + os.sep)


def test_normal_urls_map_below_the_data_dir(datadir):
    path = url_safety.url_to_local_path("s3://bucket/data/projectdata/uuid/file.csv", datadir)
    assert path == os.path.join(os.path.realpath(datadir), "bucket", "data", "projectdata", "uuid", "file.csv")
    assert os.path.isdir(os.path.dirname(path))
    path2 = url_safety.url_to_local_path("https://example.org/a/./b//c.csv", datadir)
    assert path2 == os.path.join(os.path.realpath(datadir), "example.org", "a", "b", "c.csv")


def test_a_link_inside_the_data_dir_cannot_lead_out(datadir, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(str(outside), os.path.join(datadir, "bucket"))
    with pytest.raises(UnsafeUrlError):
        url_safety.url_to_local_path("s3://bucket/x.csv", datadir)
    assert os.listdir(outside) == []


# ---- addresses --------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data/",
    "http://127.0.0.1/x",
    "http://localhost/x",
    "http://10.1.2.3/x",
    "http://172.16.0.5/x",
    "http://192.168.1.1/x",
    "http://100.64.0.1/x",
    "http://0.0.0.0/x",
    "http://[::1]/x",
    "http://[::ffff:127.0.0.1]/x",
    "http://[fd00::1]/x",
    "http://[fe80::1]/x",
])
def test_non_public_addresses_are_refused(url):
    with pytest.raises(UnsafeUrlError):
        url_safety.check_http_url(url)


def test_a_host_that_resolves_to_a_private_address_is_refused(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))])
    with pytest.raises(UnsafeUrlError):
        url_safety.check_http_url("http://innocent.example.org/x")


def test_a_public_address_is_accepted(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))])
    assert url_safety.check_http_url("https://example.org/x.csv").hostname == "example.org"


@pytest.mark.parametrize("url", ["ftp://example.org/x", "file:///etc/passwd", "gopher://example.org/",
                                 "http://user:secret@example.org/x", "http:///x"])
def test_other_schemes_and_credentials_are_refused(url):
    with pytest.raises(UnsafeUrlError):
        url_safety.check_http_url(url)


def test_host_allow_list(monkeypatch):
    monkeypatch.setenv(url_safety.ALLOWED_HTTP_HOSTS_ENV, "data.example.org")
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))])
    url_safety.check_http_url("https://data.example.org/x.csv")
    with pytest.raises(UnsafeUrlError):
        url_safety.check_http_url("https://other.example.org/x.csv")


# ---- fetching from a local server -------------------------------------------------------

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/file.csv":
            body = b"a,b\n1,2\n"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/big.bin":
            self.send_response(200)
            self.end_headers()           # no Content-Length: the size is only known while reading
            self.wfile.write(b"x" * 5000)
        elif self.path == "/declared-big":
            self.send_response(200)
            self.send_header("Content-Length", "999999999")
            self.end_headers()
        elif self.path == "/to-metadata":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()
        elif self.path == "/loop":
            self.send_response(302)
            self.send_header("Location", "/loop")
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_loopback_is_refused_by_default(server, datadir):
    with pytest.raises(UnsafeUrlError):
        url_safety.retrieve_http(server + "/file.csv", datadir)
    assert [n for _, _, f in os.walk(datadir) for n in f] == []


def test_fetch_when_private_hosts_are_allowed(server, datadir, monkeypatch):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "1")
    dest = url_safety.retrieve_http(server + "/file.csv", datadir)
    assert dest.startswith(os.path.realpath(datadir) + os.sep)
    assert open(dest, "rb").read() == b"a,b\n1,2\n"


def test_size_limit_while_reading_leaves_no_file(server, datadir, monkeypatch):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "1")
    monkeypatch.setenv(url_safety.MAX_BYTES_ENV, "1000")
    with pytest.raises(UnsafeUrlError):
        url_safety.retrieve_http(server + "/big.bin", datadir)
    assert [n for _, _, f in os.walk(datadir) for n in f] == []


def test_declared_size_over_the_limit_is_refused(server, datadir, monkeypatch):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "1")
    monkeypatch.setenv(url_safety.MAX_BYTES_ENV, "1000")
    with pytest.raises(UnsafeUrlError):
        url_safety.retrieve_http(server + "/declared-big", datadir)


def test_redirect_target_is_checked_on_its_own():
    import urllib.request
    handler = url_safety._CheckedRedirects()
    req = urllib.request.Request("https://data.example.org/x.csv")
    for target in ("http://169.254.169.254/latest/meta-data/", "http://127.0.0.1:8080/admin", "ftp://example.org/x"):
        with pytest.raises(UnsafeUrlError):
            handler.redirect_request(req, None, 302, "Found", {}, target)


def test_redirect_loop_stops(server, datadir, monkeypatch):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "1")
    with pytest.raises(Exception):
        url_safety.retrieve_http(server + "/loop", datadir)
    assert [n for _, _, f in os.walk(datadir) for n in f] == []


class FakeSocket:
    def __init__(self, peer):
        self.peer = peer
        self.closed = False

    def getpeername(self):
        return (self.peer, 80)

    def close(self):
        self.closed = True


def test_the_address_actually_connected_to_is_checked():
    """ DNS may say public and then connect somewhere else: the peer address is checked after connecting """
    sock = FakeSocket("127.0.0.1")
    with pytest.raises(UnsafeUrlError):
        url_safety._check_peer(sock, "looks-public.example.org")
    assert sock.closed
    ok = FakeSocket("93.184.216.34")
    url_safety._check_peer(ok, "example.org")
    assert not ok.closed


# ---- s3 ---------------------------------------------------------------------------------

def test_s3_any_bucket_by_default_with_a_warning(caplog):
    url_safety._warned_open_s3 = False
    assert url_safety.check_s3_url("s3://any-bucket/key.csv") == "any-bucket"
    assert any("HYDRA_PYWR_ALLOWED_S3_BUCKETS" in r.message for r in caplog.records)


def test_s3_bucket_allow_list(monkeypatch):
    monkeypatch.setenv(url_safety.ALLOWED_S3_BUCKETS_ENV, "data-bucket, other-bucket")
    assert url_safety.check_s3_url("s3://data-bucket/a/b.csv") == "data-bucket"
    assert url_safety.check_s3_url("s3://OTHER-bucket/a.csv") == "OTHER-bucket"
    with pytest.raises(UnsafeUrlError):
        url_safety.check_s3_url("s3://customer-secrets/a.csv")


@pytest.mark.parametrize("value", ["", "-"])
def test_s3_empty_list_allows_nothing(monkeypatch, value):
    monkeypatch.setenv(url_safety.ALLOWED_S3_BUCKETS_ENV, value)
    with pytest.raises(UnsafeUrlError):
        url_safety.check_s3_url("s3://data-bucket/a.csv")


@pytest.mark.parametrize("url", ["http://bucket/key", "s3:///key", "bucket/key"])
def test_not_an_s3_url(url):
    with pytest.raises(UnsafeUrlError):
        url_safety.check_s3_url(url)


def test_retrieve_s3_checks_the_bucket_before_touching_s3(monkeypatch, datadir):
    from hydra_pywr import utils
    monkeypatch.setenv(url_safety.ALLOWED_S3_BUCKETS_ENV, "data-bucket")
    with pytest.raises(UnsafeUrlError):
        utils.retrieve_s3("s3://customer-secrets/a.csv", datadir)
    assert os.listdir(datadir) == []


def test_retrieve_s3_path_traversal(monkeypatch, datadir):
    from hydra_pywr import utils
    monkeypatch.setenv(url_safety.ALLOWED_S3_BUCKETS_ENV, "data-bucket")
    with pytest.raises(UnsafeUrlError):
        utils.retrieve_s3("s3://data-bucket/../../../x", datadir)


# ---- bad configuration ------------------------------------------------------------------

@pytest.mark.parametrize("name", [url_safety.TIMEOUT_ENV, url_safety.MAX_BYTES_ENV])
@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_bad_numbers_in_the_configuration_are_refused(monkeypatch, name, value, datadir):
    monkeypatch.setenv(name, value)
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "1")
    with pytest.raises(UnsafeUrlError):
        url_safety.retrieve_http("http://127.0.0.1:9/x", datadir)


# ---- the cache that shares the path rule ------------------------------------------------

def test_filecache_path_is_contained(tmp_path):
    from hydra_pywr.filecache import FileCache
    fc = FileCache(str(tmp_path))
    with pytest.raises(UnsafeUrlError):
        fc.url_to_local_path("s3://bucket/../../x")
    assert fc.url_to_local_path("s3://bucket/key.csv").startswith(os.path.realpath(str(tmp_path)))
