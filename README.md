# bathforge

`bathforge` is a Python package in early development for constructing atomistic
spectral densities and quantum bath models from QM/MM molecular dynamics.

## Quick start

From the repository root, use [uv](https://docs.astral.sh/uv/) to install the
package and its development tools. The project uses Python 3.14.

```sh
uv sync --locked
uv run bathforge --help
uv run bathforge --version
```

You can also run the CLI with `uv run python -m bathforge` or read the installed
version in Python with `bathforge.__version__` after `import bathforge`.

For a Conda environment, follow the [Conda setup instructions](build_tools/README.md).

## Development

```sh
uv run prek install
uv run prek run --all-files
uv run mypy
uv run pytest
uv build
```

CI checks linting, types, and branch coverage. It tests Python 3.14 with the
locked and lowest supported direct dependencies, tests free-threaded Python
with the locked dependencies, and installs both the wheel and the source
distribution to exercise the CLI.

## Releasing

1. Configure the `bathforge` project on PyPI to trust this repository's
   `release.yml` workflow and its `pypi` GitHub environment. Create that
   environment in the repository settings. See the
   [PyPI trusted publishing guide](https://docs.pypi.org/trusted-publishers/).
2. Bump the version with `uv version --bump patch` (or `minor` or `major`)
   and commit the updated metadata and lockfile.
3. Publish a GitHub release with a matching tag, such as `v0.1.0` for version
   `0.1.0`. The workflow verifies the tag, builds the distributions, and
   publishes them to PyPI.

## License

[MIT](LICENSE)
