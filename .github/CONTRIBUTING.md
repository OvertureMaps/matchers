# Contributing

See the [Overture contributing guidelines](https://github.com/OvertureMaps/.github/blob/main/CONTRIBUTING.md) for the code of conduct and PR checks.

## Layout

Each directory under [`packages/`](../packages) with a `pyproject.toml` and a `tests/` directory is an independent, publishable package with its own `uv.lock` and `.python-version`. CI tests only the packages a change touches. The repo root is not a package: its `pyproject.toml` pins ruff and holds the lint rules every package extends.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Java 17, which the tests' local SparkSession needs. `uv` installs Python 3.11 and the dev dependencies:

```bash
uv sync                                         # root: ruff
(cd packages/overture_matchers && uv sync)      # package: pytest, pyspark, sedona
uvx pre-commit install -c .github/.pre-commit-config.yaml   # optional: runs ruff on commit
```

If Java 17 is not your default JVM, point `JAVA_HOME` at it, for example `export JAVA_HOME=/opt/homebrew/opt/openjdk@17` on macOS with Homebrew.

The first test run downloads the Sedona and hadoop-aws jars from Maven into `~/.ivy2` (about 750 MB). Later runs reuse them.

## Tests and lint

```bash
(cd packages/overture_matchers && uv run pytest)
uv run ruff check . && uv run ruff format --check .
```

CI lints every pull request and tests each package the pull request changes.

## Documentation

The [docs site](https://labs.overturemaps.org/matchers/) is built from docstrings, `docs/` and the package READMEs and docs, and publishes on merge to `main`. New modules in an existing package appear automatically. Don't list modules in a README: describe each module's scope in its docstring, which the API reference shows. Nested lists in docstrings need a 4-space indent and a blank line before the first item.

A new package needs:

- `docs/my_package/README.md` containing `{% include-markdown "../../packages/my_package/README.md" %}`
- entries in `mkdocs.yml` under `nav`, `mkdocstrings.handlers.python.paths` and `api-autonav.modules`
- a link in both `docs/index.md` and `docs/reference/index.md`

A new page in a package's `docs/` needs a `nav` entry and a page at the same path under `docs/my_package/docs/` that includes it with `rewrite-relative-urls=false`.

Preview from the repo root:

```bash
uv run --only-group docs mkdocs serve
```

## Releases

Each package releases on its own. Squash-merge PR titles follow [Conventional Commits](https://www.conventionalcommits.org/), and on push to `main` they decide each touched package's next version (`fix:` patch, `feat:` minor, `!` major). There is no version field to edit. See [PACKAGE_VERSIONING.md](../docs/PACKAGE_VERSIONING.md).

## Conventions

- Every Python file starts with the SPDX MIT header and a docstring paragraph stating its purpose.
- Public functions have Google-style docstrings; ruff enforces this outside `tests/`.
- Commits are signed off for the [DCO](https://developercertificate.org/): `git commit -s`.
