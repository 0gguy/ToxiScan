# Onboarding — Django teammate setup

These are the expected steps. They have **not yet been tested on your machine**, and the repository content is only available once the
release has been published to GitHub (see `PROGRESS.md` for the current status). Steps marked *(unverified)* depend on things that could not be checked in advance.

## 1. Install the tools
* **Git:** https://git-scm.com/downloads. Check with `git --version`.
* **Git LFS** (needed for Model B's 440 MB weights file): https://git-lfs.com. Run once per machine:
  ```bash
  git lfs install
  ```
* **Python 3.13** (the package was verified only with Python 3.13.1 on Windows 10). Check with `python --version`.
* **VS Code** with the Python extension, plus your AI coding assistant (Claude Code, Codex, Gemini CLI or GitHub Copilot).

## 2. Access
The repository was public when it was last checked (December 2026). If it becomes private, ask the repository owner to add you as a
collaborator. *(Your write access and the repository's Git LFS storage and bandwidth quota are unverified.)*

## 3. Clone
```bash
git clone https://github.com/ashrafulomi36-prog/Toxiscan.git
cd Toxiscan
```
With Git LFS installed, the clone downloads Model B's weights automatically (about 440 MB).

**If you do not need Model B yet**, clone without the LFS download:
```bash
# macOS/Linux/Git Bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ashrafulomi36-prog/Toxiscan.git
# Windows PowerShell
$env:GIT_LFS_SKIP_SMUDGE=1; git clone https://github.com/ashrafulomi36-prog/Toxiscan.git
```
You can fetch it later with `git lfs pull`. **Do not delete any files** from `toxiscan_inference/`.

## 4. Branch
Use the branch the owner names when the release is approved. That is normally `main` after the release is merged.
```bash
git checkout main
git pull
git checkout -b feature/django-app        # your development branch
```

## 5. Python environment and dependencies
```bash
python -m venv .venv
.venv\Scripts\activate                    # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r toxiscan_inference/requirements-inference.txt
```
If you will use only Models A and C, you can skip PyTorch: install the packages in the first block of that file (numpy … emoji) by hand,
as its comments explain, rather than editing the file.
Do not upgrade the pinned versions without owner approval. Django itself is added later, in roadmap Phase 2.

## 6. Verify the models
```bash
python -I toxiscan_inference/tests/verify_package.py              # checksums of every file (no model loaded)
python -I toxiscan_inference/tests/smoke_test.py                  # loads the models, invented strings only
# Without Model B's weights:
python -I toxiscan_inference/tests/verify_package.py --models A C
python -I toxiscan_inference/tests/smoke_test.py --models A C
```
If `verify_package.py` reports an "LFS pointer", run `git lfs pull`. If it reports checksum mismatches in text files, your Git converted
line endings: make a fresh clone (the repository's `.gitattributes` prevents this) and tell the owner.

## 7. Start your AI assistant
1. Open the `Toxiscan` folder in VS Code.
2. Start your assistant. It may read `CLAUDE.md`, `AGENTS.md`, `GEMINI.md` or `.github/copilot-instructions.md` automatically, depending on the tool.
3. Paste the prompt from [`ai_context/11_STARTER_PROMPT.md`](ai_context/11_STARTER_PROMPT.md).
4. Let it complete **Phase 0 (read-only discovery)** and review its report.
5. Reply **GO** only when you agree with the proposed next phase. See [`DEVELOPMENT_ROADMAP.md`](DEVELOPMENT_ROADMAP.md).

## 8. Before each commit
Run the tests, stage the files by name, write a clear message, update `PROGRESS.md`, and push only your own branch.
