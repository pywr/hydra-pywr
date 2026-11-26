"""
    Tests for the retrieval of external files named in a model (hydra_pywr.url_safety).
    They need no Hydra server and no network: http is served from 127.0.0.1 (allowed with
    HYDRA_PYWR_ALLOW_PRIVATE_HOSTS) and S3 is not contacted.
"""
import http.server
import os
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

from hydra_pywr import url_safety
from hydra_pywr.url_safety import UnsafeUrlError

ENV = (url_safety.ALLOWED_HTTP_HOSTS_ENV, url_safety.ALLOW_PRIVATE_ENV, url_safety.TIMEOUT_ENV,
       url_safety.TOTAL_TIMEOUT_ENV, url_safety.MAX_BYTES_ENV, url_safety.ALLOWED_S3_BUCKETS_ENV,
       url_safety.ALLOW_LOCAL_PATHS_ENV, "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
       "no_proxy", "NO_PROXY", "all_proxy", "ALL_PROXY")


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
    assert path.startswith(datadir + os.sep)
    path = url_safety.url_to_local_path("file:///etc/passwd", datadir)
    assert path.startswith(datadir + os.sep)


def test_normal_urls_map_below_the_data_dir(datadir):
    path = url_safety.url_to_local_path("s3://bucket/data/projectdata/uuid/file.csv", datadir)
    assert path == os.path.join(datadir, "bucket", "data", "projectdata", "uuid", "file.csv")
    assert os.path.isdir(os.path.dirname(path))
    path2 = url_safety.url_to_local_path("https://example.org/a/./b//c.csv", datadir)
    assert path2 == os.path.join(datadir, "example.org", "a", "b", "c.csv")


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

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Last-Modified", "Wed, 25 Nov 2026 10:00:00 GMT")
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("http://"):          # a request sent to us as a proxy
            self.path = "/file.csv" if self.path.endswith("/file.csv") else "/missing"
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
        elif self.path == "/slow":
            self.send_response(200)
            self.end_headers()
            for _ in range(20):
                self.wfile.write(b"x")
                self.wfile.flush()
                time.sleep(0.2)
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
    assert dest.startswith(datadir + os.sep)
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
    with pytest.raises(urllib.error.HTTPError, match="redirect"):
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
    assert fc.url_to_local_path("s3://bucket/key.csv").startswith(str(tmp_path) + os.sep)


def test_returned_path_keeps_the_data_dir_as_given(tmp_path):
    """ A data dir reached through a link (e.g. /tmp on macOS) is not rewritten to its real path """
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    os.symlink(str(real), str(link))
    path = url_safety.url_to_local_path("s3://bucket/a.csv", str(link))
    assert path == os.path.join(str(link), "bucket", "a.csv")


# ---- private addresses: opt-in list, link-local always refused ---------------------------

@pytest.mark.parametrize("value", ["1", "true", "100.64.0.0/10,10.0.0.0/8"])
@pytest.mark.parametrize("url", ["http://169.254.169.254/latest/meta-data/", "http://[fe80::1]/x",
                                 "http://[::ffff:169.254.169.254]/x", "http://[fd00:ec2::254]/x",
                                 "http://0.0.0.0/x"])
def test_metadata_and_link_local_are_refused_even_when_private_is_allowed(monkeypatch, value, url):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, value)
    with pytest.raises(UnsafeUrlError):
        url_safety.check_http_url(url)


def test_private_allow_list(monkeypatch):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "100.64.0.0/10, 10.2.0.5")
    url_safety.check_http_url("http://100.101.102.103/x.csv")
    url_safety.check_http_url("http://10.2.0.5/x.csv")
    for url in ("http://10.2.0.6/x.csv", "http://192.168.1.1/x.csv", "http://127.0.0.1/x.csv"):
        with pytest.raises(UnsafeUrlError):
            url_safety.check_http_url(url)


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_private_off_values(monkeypatch, value):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, value)
    with pytest.raises(UnsafeUrlError):
        url_safety.check_http_url("http://10.1.2.3/x")


def test_private_bad_value_is_refused(monkeypatch):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "10.0.0.0/8,not-a-network")
    with pytest.raises(UnsafeUrlError, match=url_safety.ALLOW_PRIVATE_ENV):
        url_safety.check_http_url("http://10.1.2.3/x")


def test_private_list_allows_a_real_fetch(server, datadir, monkeypatch):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "127.0.0.1")
    dest = url_safety.retrieve_http(server + "/file.csv", datadir)
    assert open(dest, "rb").read() == b"a,b\n1,2\n"


# ---- the peer is checked before TLS / any request ----------------------------------------

def test_peer_check_runs_before_tls(monkeypatch):
    """ The TLS handshake (which sends the host name) must not start towards a refused address """
    calls = []

    class Sock(FakeSocket):
        def setsockopt(self, *a):
            calls.append("setsockopt")

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: Sock("10.0.0.1"))
    conn = url_safety._SafeHTTPSConnection("innocent.example.org", 443, timeout=1)
    monkeypatch.setattr(conn._context, "wrap_socket", lambda *a, **k: calls.append("tls"))
    with pytest.raises(UnsafeUrlError):
        conn.connect()
    assert calls == []


# ---- proxies ------------------------------------------------------------------------------

def _resolve_example_publicly(monkeypatch):
    real = socket.getaddrinfo

    def fake(host, *a, **k):
        if host == "data.example.org":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))]
        return real(host, *a, **k)
    monkeypatch.setattr(socket, "getaddrinfo", fake)


def test_a_proxy_on_a_private_address_can_be_used(server, datadir, monkeypatch):
    """ The proxy hop is not peer-checked (it is the proxy); the target is still checked when resolved """
    _resolve_example_publicly(monkeypatch)
    monkeypatch.setenv("http_proxy", server)
    dest = url_safety.retrieve_http("http://data.example.org/file.csv", datadir)
    assert open(dest, "rb").read() == b"a,b\n1,2\n"


def test_a_proxy_does_not_let_a_private_target_through(server, monkeypatch):
    monkeypatch.setenv("http_proxy", server)
    with pytest.raises(UnsafeUrlError):
        url_safety.check_http_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(UnsafeUrlError):
        url_safety.check_http_url("http://10.1.2.3/x")


# ---- whole-download time limit ------------------------------------------------------------

def test_total_time_limit(server, datadir, monkeypatch):
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "1")
    monkeypatch.setenv(url_safety.TOTAL_TIMEOUT_ENV, "1")
    start = time.monotonic()
    with pytest.raises(UnsafeUrlError, match=url_safety.TOTAL_TIMEOUT_ENV):
        url_safety.retrieve_http(server + "/slow", datadir)
    assert time.monotonic() - start < 3
    assert [n for _, _, f in os.walk(datadir) for n in f] == []


# ---- other schemes and local paths in a model ---------------------------------------------

@pytest.mark.parametrize("url", [
    "s3a://other-bucket/key.csv",       # pandas rewrites s3a:// to s3:// and reads it
    "s3n://other-bucket/key.csv",
    "ftp://10.0.0.5/x.csv",
    "file:///etc/passwd.csv",
    "file:/etc/passwd.csv",
    "gs://bucket/x.csv",
    "abfs://container/x.csv",
    "simplecache::s3://bucket/x.csv",
    "HTTPX://example.org/x.csv",
])
@pytest.mark.parametrize("run_locally", [True, False])
def test_other_schemes_are_refused(url, run_locally):
    with pytest.raises(UnsafeUrlError):
        url_safety.check_other_reference(url, run_locally)


@pytest.mark.parametrize("url", ["/etc/passwd.csv", "~/.aws/credentials.csv", "../../x.csv",
                                 "data/../../x.csv", "\\\\server\\share\\x.csv", "C:\\data\\x.csv"])
def test_unsafe_local_paths_are_refused_when_running(url, monkeypatch):
    with pytest.raises(UnsafeUrlError):
        url_safety.check_other_reference(url, run_locally=True)
    url_safety.check_other_reference(url, run_locally=False)          # exporting: left alone
    monkeypatch.setenv(url_safety.ALLOW_LOCAL_PATHS_ENV, "1")
    url_safety.check_other_reference(url, run_locally=True)           # opt-in


@pytest.mark.parametrize("url", ["demand.csv", "data/demand.csv", "./data/demand.h5"])
def test_relative_local_paths_are_accepted(url):
    url_safety.check_other_reference(url, run_locally=True)


class FakeS3FS:
    objects = {}
    gets = []

    def __init__(self, *a, **k):
        pass

    def info(self, path):
        return {"size": len(self.objects[path]), "ETag": "x"}

    def open(self, path, mode="rb"):
        import io
        return io.BytesIO(self.objects[path])

    def get(self, path, dest):
        FakeS3FS.gets.append(path)
        with open(dest, "wb") as fp:
            fp.write(self.objects[path])


@pytest.fixture
def fake_s3(monkeypatch):
    import sys
    import types
    module = types.ModuleType("s3fs")
    module.S3FileSystem = FakeS3FS
    monkeypatch.setitem(sys.modules, "s3fs", module)
    FakeS3FS.objects = {"s3://data-bucket/data/projectdata/uuid/demand.csv": b"a,b\n1,2\n",
                        "s3://data-bucket/huge.csv": b"x" * 5000}
    FakeS3FS.gets = []
    return FakeS3FS


def test_localise_url(fake_s3, datadir):
    from hydra_pywr import utils
    filedict = {"demand.csv": "s3://data-bucket/data/projectdata/uuid/demand.csv"}
    for url in ("demand.csv", "/demand.csv"):
        dest = utils.localise_url(url, datadir, filedict, run_locally=True)
        assert dest == os.path.join(datadir, "data-bucket", "data", "projectdata", "uuid", "demand.csv")
    assert utils.localise_url("other.csv", datadir, filedict, run_locally=True) == "other.csv"
    assert utils.localise_url("sub/other.csv", datadir, filedict, run_locally=True) == "sub/other.csv"
    with pytest.raises(UnsafeUrlError):
        utils.localise_url("s3a://other-bucket/x.csv", datadir, filedict, run_locally=False)
    with pytest.raises(UnsafeUrlError):
        utils.localise_url("/etc/passwd.csv", datadir, filedict, run_locally=True)
    assert utils.localise_url("/etc/passwd.csv", datadir, filedict, run_locally=False) == "/etc/passwd.csv"


def test_s3_size_limit_and_no_partial_file(fake_s3, datadir, monkeypatch):
    from hydra_pywr import utils
    monkeypatch.setenv(url_safety.MAX_BYTES_ENV, "1000")
    with pytest.raises(UnsafeUrlError):
        utils.retrieve_s3("s3://data-bucket/huge.csv", datadir)
    assert fake_s3.gets == []
    assert [n for _, _, f in os.walk(datadir) for n in f] == []


def test_s3_up_to_date_file_is_not_downloaded_again(fake_s3, datadir):
    from hydra_pywr import utils
    url = "s3://data-bucket/data/projectdata/uuid/demand.csv"
    utils.retrieve_s3(url, datadir)
    utils.retrieve_s3(url, datadir)
    assert fake_s3.gets == [url]


def test_filecache_entries_are_checked(monkeypatch, fake_s3):
    from hydra_pywr import filecache
    monkeypatch.setenv(url_safety.ALLOWED_S3_BUCKETS_ENV, "data-bucket")
    with pytest.raises(UnsafeUrlError):
        filecache.S3CacheEntry("s3://customer-secrets/a.csv", ref_only=True)
    with pytest.raises(UnsafeUrlError):
        filecache.HttpCacheEntry("http://169.254.169.254/latest/meta-data/", ref_only=True)


def test_filecache_http_fetch_and_head(server, tmp_path, monkeypatch):
    from hydra_pywr import filecache
    monkeypatch.setenv(url_safety.ALLOW_PRIVATE_ENV, "1")
    entry = filecache.HttpCacheEntry(server + "/file.csv")
    assert entry.last_modified.year == 2026
    dest = str(tmp_path / "out" / "file.csv")
    entry.fetch(dest)
    assert open(dest, "rb").read() == b"a,b\n1,2\n"
