# Changelog fragments

A pull request with a user-facing change adds a fragment here describing it.
Test-only, docs-only and similar pull requests need none.
[towncrier](https://towncrier.readthedocs.io/) collects them into
`CHANGELOG.md` at release time. Do not edit `CHANGELOG.md` for unreleased
changes.

## Adding a fragment

A fragment is named `<PR number>.<type>.md` and holds one changelog entry,
without the leading `*` and without the PR link, which is added from the
file name. Open the pull request first to get its number. The types are:

| Type          | Section                                            |
|---------------|----------------------------------------------------|
| `breaking`    | `**NOTE**: This release contains breaking changes` |
| `added`       | Added                                              |
| `changed`     | Changed                                            |
| `deprecated`  | Deprecated                                         |
| `removed`     | Removed                                            |
| `fixed`       | Fixed                                              |
| `maintenance` | Maintenance                                        |

A breaking change also gets an entry of its usual type, e.g. `2335.breaking.md`
next to `2335.added.md`.

For several entries of one type, number them: `2359.added.1.md`,
`2359.added.2.md`. The number only keeps the names unique: towncrier sorts the
entries of a type by their text, so reorder them by hand at release if needed.
Fragments of different PRs with the same text become one entry listing both
PRs.

Install the pinned towncrier and create a fragment:

```bash
pip install -r environments/towncrier.txt
towncrier create 2359.fixed.md --content 'Fixed ...'
```

or write the file by hand. Preview the rendered changelog with:

```bash
towncrier build --draft --version dev
```

Reviewers check that a fragment was added where needed. The `changelog`
workflow renders the draft on pull requests that touch `changelog.d/` and fails
on fragments with an unknown type. Malformed names fail the
`changelog-fragment-names` pre-commit hook.

## Releasing

Render the fragments into `CHANGELOG.md`, which also deletes them with
`git rm`:

```bash
towncrier build --version 0.24.0 --date "Dec. 08, 2026"
```

then add the release summary paragraph under the new heading, above the
breaking changes note, and commit.
