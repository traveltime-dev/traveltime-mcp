# Contributing

## Releasing

The package version comes from the release's tag.

1. Releases → Draft a new release.
2. Choose a tag → type a new one, targeting `main`: `v` plus the
   [PEP 440](https://peps.python.org/pep-0440/) version, such as `v1.0.0` or
   `v1.0.0rc1`. Never `v1.0.0-rc1` or `v1.0.0-pre`: the release fails on them.
3. Generate release notes, tick "Set as a pre-release" for an rc, and Publish.

The Release workflow then publishes to PyPI and attaches the wheel, sdist and
Claude Desktop bundles to the release. Once the tests and build pass, without
waiting for PyPI, it opens a PR moving both plugins to the release's version.
Merge it to move plugin users to `main` as it stands then.
If it fails before publishing to PyPI, delete the release and its tag, close the
plugins PR if it opened one, then start again.

To try the bundle builds first: Actions → Release → Run workflow.
