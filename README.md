# PywrApp

Import from, export to and run Pywr models from Hydra Platform.

## Installation

This app is written as a conventional Python package and can therefore be installed 
like any other. 

`python setup.py install`

There are several dependencies that are required. The most complex of which is Pywr
and most be installed in the same Python environment from which the app is to be
executed.

## External files named in a model

A model can name files to fetch (`url` fields: `http(s)://` and `s3://`). These values are written by the
network's author, so they are checked (`hydra_pywr/url_safety.py`):

- A file is always saved below the data directory; a url containing `..` or leading elsewhere is refused.
- `http(s)` urls are refused for loopback, private, link-local (including the cloud metadata address) and
  other non-public addresses. This is checked again after each redirect and against the address actually
  connected to. A fetch has a time limit and a size limit and is saved completely or not at all.
- `s3://` urls can be limited to a list of buckets. This includes the project data files, whose bucket comes
  from the project's settings.
- Any other scheme (`s3a://`, `ftp://`, `file://`, `gs://`, ...) is refused: pandas would otherwise open it
  directly, without these checks.
- When a model is run, a local path in a `url` may not be absolute, start with `~` or contain `..`.
- Proxies set with `http_proxy`/`https_proxy`/`no_proxy` are used. The target host is still checked, but the
  address the proxy connects to cannot be.

Settings (environment variables, all optional):

| Variable | Effect |
|---|---|
| `HYDRA_PYWR_ALLOWED_S3_BUCKETS` | Comma separated buckets that may be read. Unset: any bucket is allowed and a warning is logged. Empty or `-`: none. |
| `HYDRA_PYWR_ALLOWED_HTTP_HOSTS` | Comma separated host names. When set, only these hosts are fetched. |
| `HYDRA_PYWR_ALLOW_PRIVATE_HOSTS` | `1` to allow private addresses, or a comma separated list of addresses/networks to allow only those (e.g. Tailscale `100.64.0.0/10`). Link-local addresses, including the cloud metadata address, are always refused. |
| `HYDRA_PYWR_URL_TIMEOUT` | Seconds per connection and read (default 60). |
| `HYDRA_PYWR_URL_TOTAL_TIMEOUT` | Seconds for a whole download (default 3600). |
| `HYDRA_PYWR_URL_MAX_BYTES` | Largest file fetched, over http(s) or S3 (default 2 GiB). |
| `HYDRA_PYWR_ALLOW_LOCAL_PATHS` | `1` to let a model that is run read absolute local paths (or paths with `~` or `..`), e.g. from a shared mount. |

Set `HYDRA_PYWR_ALLOWED_S3_BUCKETS` on every job runner, to the buckets that models legitimately use.

## Command line interface

Installation registers the app with the executable `hydra-pywr`. This executable
provides access to several commands facilitating interaction between Pywr and Hydra.
These commands are also made accessible to Hydra through `plugin.xml`. These are
registered through the `register` command:

`hydra-pywr register`


### Registering the template

The PywrApp can also generate a Hydra template from the currently installed version 
of `pywr`. This template can be registered with hydra using the `template` sub-command
`register` as follows:

`hydra-pywr template register`

