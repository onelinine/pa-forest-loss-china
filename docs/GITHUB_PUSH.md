# Publishing the repository to GitHub

The local repository is complete and committed (`b0dfc16`). It was **not** pushed: this
machine has no `gh` CLI, no GitHub token, and cannot reach `api.github.com`. Run the
steps below from a machine with network access.

Before anything else, confirm what will be published:

```bash
git ls-files | wc -l          # expect 41-44 files
du -sh --exclude=.git .       # expect ~1.7 MB
git ls-files | grep -E '\.parquet$|\.tif$|config\.py$'   # must print nothing
```

`config.py` and all data files are git-ignored. Nothing here needs a secret or a licence
review before publishing.

---

## Option A — with the GitHub CLI (recommended)

```bash
# install once: winget install GitHub.cli
gh auth login
cd "<path>/pa-forest-loss-china"

gh repo create pa-forest-loss-china --public --source=. --remote=origin \
   --description "Analysis code: forest loss inside and around China's protected areas" \
   --push
```

## Option B — plain git

1. Create an empty public repository at <https://github.com/new>.
   Name: `pa-forest-loss-china`. Do **not** initialise with a README, licence or
   `.gitignore` — the local repo already has all three.
2. Then:

```bash
cd "<path>/pa-forest-loss-china"
git remote add origin https://github.com/<your-account>/pa-forest-loss-china.git
git push -u origin main
```

---

## After the push

1. Replace the `<org>` placeholder in `README.md` and `docs/ZENODO_UPLOAD.md` with the
   real account name, commit, and push again.
2. Turn on the Zenodo–GitHub integration:
   - sign in to <https://zenodo.org> with GitHub,
   - go to *Settings → GitHub*, and flip the switch for `pa-forest-loss-china`;
   - in GitHub, create a release tagged `v1.0.0`;
   - Zenodo mints the software DOI. Copy it into `README.md` and into the manuscript's
     Open Research section.

The release tag is what makes the code citable at an exact commit. Do not upload a zip
of the code by hand unless the integration is unavailable.

---

## Repository settings worth setting

| Setting | Value | Why |
|---|---|---|
| Description | Analysis code: forest loss inside and around China's protected areas | shows in search |
| Topics | `protected-areas`, `forest-loss`, `google-earth-engine`, `xgboost`, `shap`, `china` | discoverability |
| Licence | already in `LICENSE` (MIT) | GitHub detects it |
| Issues | on | lets readers report broken paths |
| Citation | add `CITATION.cff` later if the paper is accepted | one-click citation |
