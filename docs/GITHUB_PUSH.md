# Publishing the repository to GitHub

**Status: published.** <https://github.com/onelinine/pa-forest-loss-china> — public,
`main` at `7fa6826`, 46 tracked files (~824 KB).

The repository was created through the GitHub API and pushed from the authors'
machine on 2026-12-03, using the GitHub credential already stored in Windows
Credential Manager. `config.py` and all data files are git-ignored, so nothing
sensitive or oversized went up.

Verify the published state at any time with:

```bash
git ls-files | wc -l                                    # 46
git ls-files | grep -E '\.parquet$|\.tif$|config\.py$'   # must print nothing
git status --porcelain                                   # must be empty
```

---

## Remaining step — mint the software DOI

The code needs a citable, versioned snapshot. Zenodo mints it from a GitHub release;
do not upload a zip of the code by hand unless the integration is unavailable.

1. Sign in to <https://zenodo.org> with GitHub.
2. *Settings → GitHub* → flip the switch for `pa-forest-loss-china`.
3. In GitHub, create a release tagged `v1.0.0` on `main`.
4. Zenodo mints the software DOI. Paste it into:
   - `README.md` — "Outputs archived on Zenodo"
   - `CITATION.cff` — `identifiers` block
   - `docs/ZENODO_UPLOAD.md`
   - the manuscript's **Software Availability Statement**, replacing `[SOFTWARE DOI]`.

The release tag is what makes the code citable at an exact commit; it must exist before
the DOI means anything.

---

## Repository settings worth setting

| Setting | Value | Why |
|---|---|---|
| Description | Analysis code: forest loss inside and around China's protected areas | shows in search |
| Topics | `protected-areas`, `forest-loss`, `google-earth-engine`, `xgboost`, `shap`, `china` | discoverability |
| Licence | already in `LICENSE` (MIT) | GitHub detects it |
| Issues | on | lets readers report broken paths |
| Citation | `CITATION.cff` already present | one-click citation |
