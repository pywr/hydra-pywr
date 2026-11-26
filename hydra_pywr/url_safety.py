"""
    Safe retrieval of the external files (`url` fields) that a model refers to.

    The `url` values come from the network stored in Hydra, so they are written by the
    network's author, who may not be the person (or the job runner) that exports and runs the
    model. They are therefore treated as untrusted:

      * the local file a URL is retrieved to is always inside the data directory;
      * http(s) retrievals are refused for addresses that are not public (loopback, private,
        link-local such as the cloud metadata address, ...), are checked again after every
        redirect and against the address actually connected to, and are limited in time and size;
      * `s3://` URLs written in a model can be limited to a list of buckets;
      * any other scheme (`s3a://`, `ftp://`, `file://`, `gs://`, ...) is refused, because pandas would
        otherwise open it directly and skip every check above;
      * when a model is run, a local path in a `url` may not be absolute, start with `~` or contain `..`.

    Configuration (environment variables, all optional):

        HYDRA_PYWR_ALLOWED_HTTP_HOSTS   Comma separated host names. When set, only these hosts are fetched.
        HYDRA_PYWR_ALLOW_PRIVATE_HOSTS  "1", "true" or "yes" to allow loopback and private addresses, or a
                                        comma separated list of addresses/networks to allow only those
                                        (e.g. "100.64.0.0/10,10.2.0.5"). Link-local addresses, including the
                                        cloud metadata address, are refused even then.
        HYDRA_PYWR_URL_TIMEOUT          Seconds for each connection and read. Default 60.
        HYDRA_PYWR_URL_TOTAL_TIMEOUT    Seconds for a whole download. Default 3600.
        HYDRA_PYWR_URL_MAX_BYTES        Largest file fetched. Default 2147483648 (2 GiB).
        HYDRA_PYWR_ALLOWED_S3_BUCKETS   Comma separated bucket names that a model may name in an `s3://` URL.
                                        Unset: every bucket is allowed and a warning is logged (the runner's
                                        credentials can then read any bucket it has access to).
                                        Set to an empty value or "-": no bucket is allowed.
        HYDRA_PYWR_ALLOW_LOCAL_PATHS    "1", "true" or "yes" to let a model that is run read absolute local
                                        paths (or paths with `~` or `..`), e.g. from a shared mount.

    Proxies set with http_proxy/https_proxy/no_proxy are used. The target host is still checked when it
    is resolved and on every redirect, but the address the proxy connects to cannot be checked from here.
"""
import http.client
import ipaddress
import logging
import os
import socket
import tempfile
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse, unquote

log = logging.getLogger(__name__)

ALLOWED_HTTP_HOSTS_ENV = "HYDRA_PYWR_ALLOWED_HTTP_HOSTS"
ALLOW_PRIVATE_ENV = "HYDRA_PYWR_ALLOW_PRIVATE_HOSTS"
TIMEOUT_ENV = "HYDRA_PYWR_URL_TIMEOUT"
TOTAL_TIMEOUT_ENV = "HYDRA_PYWR_URL_TOTAL_TIMEOUT"
MAX_BYTES_ENV = "HYDRA_PYWR_URL_MAX_BYTES"
ALLOWED_S3_BUCKETS_ENV = "HYDRA_PYWR_ALLOWED_S3_BUCKETS"
ALLOW_LOCAL_PATHS_ENV = "HYDRA_PYWR_ALLOW_LOCAL_PATHS"

DEFAULT_TIMEOUT = 60
DEFAULT_TOTAL_TIMEOUT = 3600
DEFAULT_MAX_BYTES = 2 * 1024 ** 3
MAX_REDIRECTS = 5


class UnsafeUrlError(ValueError):
    """ A url in a model may not be retrieved """


def _truthy(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _csv(name):
    raw = os.environ.get(name)
    if raw is None:
        return None
    return {part.strip().lower() for part in raw.split(",") if part.strip() and part.strip() != "-"}


def _int_env(name, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise UnsafeUrlError(f"{name} must be a whole number, got {raw!r}")
    if value <= 0:
        raise UnsafeUrlError(f"{name} must be greater than zero, got {value}")
    return value


# ----------------------------------------------------------------------------------------
# Local paths
# ----------------------------------------------------------------------------------------

def url_to_local_path(url, datadir, makedirs=True):
    """
        The local file that `url` is retrieved to: always a regular path below `datadir`.
        Raises UnsafeUrlError for a url that would lead anywhere else (`..` parts, absolute
        paths, NUL characters, a link inside `datadir` that points outside it).
    """
    u = urlparse(url)
    raw = f"{u.netloc}{u.path}"
    if "\x00" in url or "\\" in raw:
        raise UnsafeUrlError(f"Unsafe url {url!r}: it contains a NUL or backslash character")

    parts = [p for p in unquote(raw).replace("\\", "/").split("/") if p not in ("", ".")]
    if any(p == ".." or "\x00" in p for p in parts):
        raise UnsafeUrlError(f"Unsafe url {url!r}: it contains '..'")
    if not parts:
        raise UnsafeUrlError(f"Unsafe url {url!r}: it names no file")

    base = os.path.realpath(datadir)
    resolved = os.path.realpath(os.path.join(base, *parts))
    if os.path.commonpath([base, resolved]) != base or resolved == base:
        raise UnsafeUrlError(f"Unsafe url {url!r}: it leads outside {datadir}")

    # Same form as before (datadir as given, not resolved), so paths written into models do not change
    fullpath = os.path.join(datadir, *parts)
    if makedirs:
        os.makedirs(os.path.dirname(fullpath), exist_ok=True)
    return fullpath


# ----------------------------------------------------------------------------------------
# http(s)
# ----------------------------------------------------------------------------------------

# Refused even when HYDRA_PYWR_ALLOW_PRIVATE_HOSTS is set: no data server lives here,
# but the cloud metadata service does (169.254.169.254, fd00:ec2::254 on AWS IPv6).
_ALWAYS_REFUSED = [ipaddress.ip_network(n) for n in
                   ("0.0.0.0/8", "169.254.0.0/16", "::/128", "fe80::/10", "fd00:ec2::254/128")]


def _ip(address):
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip


def _is_public(address):
    ip = _ip(address)
    if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10"):
        return False  # carrier-grade NAT, also used by Tailscale
    # is_global is checked as well because the is_private table differs between Python patch releases
    return ip.is_global and not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                                 or ip.is_reserved or ip.is_unspecified or getattr(ip, "is_site_local", False))


def _private_allowance():
    """ True (all private addresses), a list of networks, or None (none) from HYDRA_PYWR_ALLOW_PRIVATE_HOSTS """
    raw = os.environ.get(ALLOW_PRIVATE_ENV, "").strip()
    if raw.lower() in ("", "0", "false", "no"):
        return None
    if raw.lower() in ("1", "true", "yes"):
        return True
    networks = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            networks.append(ipaddress.ip_network(part, strict=False))
        except ValueError:
            raise UnsafeUrlError(f"{ALLOW_PRIVATE_ENV} must be 1/true/yes or a list of addresses, got {part!r}")
    return networks


def _check_address(address, host):
    ip = _ip(address)
    if any(ip in net for net in _ALWAYS_REFUSED if net.version == ip.version):
        raise UnsafeUrlError(f"Refusing to connect to {host!r}: {address} is a link-local or unspecified address")
    if _is_public(ip):
        return
    allowance = _private_allowance()
    if allowance is True or (allowance and any(ip in net for net in allowance if net.version == ip.version)):
        return
    raise UnsafeUrlError(f"Refusing to connect to {host!r}: it is not a public address ({address})")


def check_http_url(url):
    """ Check the scheme, host and (when configured) the host allow-list, and resolve the host. """
    u = urlparse(url)
    if u.scheme not in ("http", "https"):
        raise UnsafeUrlError(f"Unsupported url scheme {u.scheme!r} in {url!r}")
    host = u.hostname
    if not host:
        raise UnsafeUrlError(f"No host in url {url!r}")
    if u.username or u.password:
        raise UnsafeUrlError(f"Credentials in a url are not allowed: {u.scheme}://{host}/...")

    allowed = _csv(ALLOWED_HTTP_HOSTS_ENV)
    if allowed is not None and host.lower() not in allowed:
        raise UnsafeUrlError(f"Host {host!r} is not in {ALLOWED_HTTP_HOSTS_ENV}")

    try:
        infos = socket.getaddrinfo(host, u.port or (443 if u.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as err:
        raise UnsafeUrlError(f"Unable to resolve {host!r}: {err}")
    for info in infos:
        _check_address(info[4][0], host)
    return u


def _check_peer(sock, host):
    try:
        _check_address(sock.getpeername()[0], host)
    except UnsafeUrlError:
        sock.close()
        raise


class _PeerChecked:
    """
        Checks the address that was really connected to, so a changing DNS answer cannot bypass the
        check. It runs as soon as the TCP connection is made, before any TLS handshake or request.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = self._checked_create_connection

    def _checked_create_connection(self, address, *args, **kwargs):
        sock = socket.create_connection(address, *args, **kwargs)
        _check_peer(sock, address[0])
        return sock


class _SafeHTTPConnection(_PeerChecked, http.client.HTTPConnection):
    pass


class _SafeHTTPSConnection(_PeerChecked, http.client.HTTPSConnection):
    pass


def _via_proxy(req):
    # ProxyHandler has already run: an http request then carries the full url as its selector,
    # an https request is tunnelled through the proxy with CONNECT.
    return req.has_proxy() or bool(getattr(req, "_tunnel_host", None))


class _SafeHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        if _via_proxy(req):
            return self.do_open(http.client.HTTPConnection, req)
        return self.do_open(_SafeHTTPConnection, req)


class _SafeHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        if _via_proxy(req):
            return self.do_open(http.client.HTTPSConnection, req)
        return self.do_open(_SafeHTTPSConnection, req)


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    """ Every redirect target goes through the same checks, and there are only a few of them """
    max_redirections = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_http_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener():
    return urllib.request.build_opener(_SafeHTTPHandler, _SafeHTTPSHandler, _CheckedRedirects)


def download_http(url, filedest):
    """
        Download `url` (http or https) to `filedest`, written completely or not at all.
        The caller chooses `filedest` (see url_to_local_path).
    """
    check_http_url(url)
    timeout = _int_env(TIMEOUT_ENV, DEFAULT_TIMEOUT)
    deadline = time.monotonic() + _int_env(TOTAL_TIMEOUT_ENV, DEFAULT_TOTAL_TIMEOUT)
    max_bytes = _int_env(MAX_BYTES_ENV, DEFAULT_MAX_BYTES)

    log.info("Retrieving %s to %s ...", url, filedest)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(filedest), prefix=".download-")
    try:
        with os.fdopen(tmp_fd, "wb") as fp, _opener().open(url, timeout=timeout) as resp:
            length = resp.headers.get("Content-Length")
            if length is not None and length.isdigit() and int(length) > max_bytes:
                raise UnsafeUrlError(f"{url!r} is {length} bytes, more than the limit of {max_bytes}")
            written = 0
            while True:
                if time.monotonic() > deadline:
                    raise UnsafeUrlError(f"{url!r} took longer than {TOTAL_TIMEOUT_ENV} to download")
                chunk = resp.read1(1024 * 1024)  # returns what has arrived, so the deadline is checked often
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise UnsafeUrlError(f"{url!r} is larger than the limit of {max_bytes} bytes")
                fp.write(chunk)
        os.replace(tmp_path, filedest)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    log.info("Retrieved %s (%s bytes)", filedest, os.stat(filedest).st_size)
    return filedest


def retrieve_http(url, datadir):
    """
        Download `url` (http or https) to a file below `datadir` and return its path.
        The file is written completely or not at all.
    """
    check_http_url(url)
    return download_http(url, url_to_local_path(url, datadir))


def head_http(url):
    """ The response headers of a HEAD request with the same checks as a download, or None on an http error """
    check_http_url(url)
    req = urllib.request.Request(url, method="HEAD")
    try:
        with _opener().open(req, timeout=_int_env(TIMEOUT_ENV, DEFAULT_TIMEOUT)) as resp:
            return resp.headers
    except urllib.error.HTTPError:
        return None


# ----------------------------------------------------------------------------------------
# s3
# ----------------------------------------------------------------------------------------

_warned_open_s3 = False


def check_s3_url(url):
    """ Check the bucket of an `s3://bucket/key` url (written in a model or built from project settings) """
    global _warned_open_s3
    u = urlparse(url)
    if u.scheme != "s3" or not u.netloc:
        raise UnsafeUrlError(f"Not an s3 url: {url!r}")
    allowed = _csv(ALLOWED_S3_BUCKETS_ENV)
    if allowed is None:
        if not _warned_open_s3:
            log.warning("%s is not set: a model may read any S3 bucket that this process can access", ALLOWED_S3_BUCKETS_ENV)
            _warned_open_s3 = True
    elif u.netloc.lower() not in allowed:
        raise UnsafeUrlError(f"Bucket {u.netloc!r} is not in {ALLOWED_S3_BUCKETS_ENV}")
    return u.netloc


def check_s3_size(fs, s3path):
    """ Refuse an S3 object larger than HYDRA_PYWR_URL_MAX_BYTES, before downloading or hashing it """
    max_bytes = _int_env(MAX_BYTES_ENV, DEFAULT_MAX_BYTES)
    size = fs.info(s3path).get("size")
    if size is not None and int(size) > max_bytes:
        raise UnsafeUrlError(f"{s3path!r} is {size} bytes, more than the limit of {max_bytes}")


# ----------------------------------------------------------------------------------------
# Everything else a model can name
# ----------------------------------------------------------------------------------------

def check_other_reference(url, run_locally):
    """
        Check a `url` that is neither s3:// nor http(s)://. These are not fetched by hydra-pywr; Pywr
        hands them to pandas, which opens any scheme it knows (s3a://, ftp://, file://, gs://, ...)
        without the checks above, so every scheme is refused. A plain local path is left alone,
        except that when the model is run here (`run_locally`) it may not be absolute, start with `~`
        or contain `..` unless HYDRA_PYWR_ALLOW_LOCAL_PATHS is set.
        A one-letter scheme is a Windows drive (C:\\...) and counts as a local path.
    """
    scheme = urlparse(url).scheme
    if "\x00" in url or (scheme and len(scheme) > 1) or "://" in url:
        raise UnsafeUrlError(f"Unsupported url {url!r}: only s3://, http:// and https:// urls are retrieved")
    if not run_locally or _truthy(ALLOW_LOCAL_PATHS_ENV):
        return
    parts = url.replace("\\", "/").split("/")
    if os.path.isabs(url) or url.startswith(("/", "\\", "~")) or scheme or ".." in parts:
        raise UnsafeUrlError(f"Unsafe local path {url!r} in a model: set {ALLOW_LOCAL_PATHS_ENV}=1 to allow it")
