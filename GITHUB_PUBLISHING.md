# Publish the project to GitHub without private data

This project can be published with its source code and documentation while keeping local data, credentials, and generated model files out of GitHub.

## What stays local

The project `.gitignore` excludes:

- `.env` files and local Python environments (`venv/`, `.venv/`)
- All files under `data/`, including raw, gold, silver, and processed data
- Trained model files and generated metrics under `models/`
- `athena_gold_screenshot.png`

The `.gitkeep` files only preserve empty directory structure. They contain no dataset or credentials. Do not force-add ignored files with `git add -f`.

## Important: use a project-only Git repository

Always verify that Git resolves this project folder as the repository root before staging or pushing. Do not publish from a parent directory that contains unrelated files.

```powershell
Set-Location "C:\Users\krishna jaiswal\Downloads\airline-ai-copilot"
git rev-parse --show-toplevel
```

If that command reports a parent folder instead, stop. Initialize a separate repository from this project folder before proceeding.

Review the files before staging. Confirm that `.env`, `venv/`, and files under `data/` and `models/` are not listed:

```powershell
git status --short --ignored
git check-ignore -v .env data/gold/example.parquet data/processed/example.csv models/example.joblib venv/Scripts/python.exe
```

Stage and inspect the project contents:

```powershell
git add .
git status --short
git diff --cached --name-only
```

If the staged list contains credentials, real data, generated predictions, or model binaries, stop and unstage those files before committing.

## Commit and push

After confirming the staged files contain only intended source, documentation, and safe assets, verify the remote URL and push:

```powershell
git commit -m "Prepare airline AI copilot project"
git branch -M main
git remote -v
git push -u origin main
```

If `origin` is missing, add your GitHub repository URL with `git remote add origin YOUR-REPOSITORY-URL` before pushing. Never put passwords, access tokens, AWS keys, or other credentials in source files or commit messages.

## If sensitive files were already committed

`.gitignore` only prevents future untracked files from being added; it does not remove files from existing commits. Do not push a repository history that already contains secrets or data. Remove sensitive files from the history and rotate any exposed credentials before publishing.
