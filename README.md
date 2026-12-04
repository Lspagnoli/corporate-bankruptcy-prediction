# CS 559 Final Project — Group 1: Company Bankruptcy Prediction

The project guidelines are in `docs/cs559_fa26_project.pdf`.

## Layout

```
data/raw/          train_data.csv, test_data.csv (never edit)
data/subgroups/    subgroup_<k>.csv: original train rows per cluster (written by TrainingData)
models/            saved joblib objects (preprocessor, cluster router, subgroup models)
notebooks/         all notebooks + preprocessing.py
docs/              project spec
```

The old flat folder from Slack was reorganized in the following way:

| Old | New |
|---|---|
| `train_data.csv`, `test_data.csv` | `data/raw/` |
| `cluster_data/subgroup_<k>.csv` | `data/subgroups/` |
| `*.joblib`, `cluster_ids.csv` | `models/` |
| `CS559_Halvorsen_FinalProject.ipynb` | `notebooks/1_TrainingData.ipynb` |
| `preprocessing.py` | `notebooks/preprocessing.py` |

## Setup

Everyone must use the exact package versions in `requirements.txt`. The saved models only load reliably
under the scikit-learn version that saved them, and results differ between versions.
Python 3.13 locally; Python 3.12 (e.g. on Colab) was tested and gives identical results with these packages.

### Local

**Recommended: [uv](https://docs.astral.sh/uv/)**

```bash
git clone https://github.com/byterand/cs559-project.git
cd cs559-project
uv venv --python 3.13          # creates .venv (uv downloads Python 3.13 if needed)
uv pip sync requirements.txt   # installs exactly these versions, removes anything else
```

**Alternative: venv + pip** (needs Python 3.13 installed)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux/WSL: source .venv/bin/activate
pip install -r requirements.txt
```

Then select `.venv` as the notebook's interpreter/kernel in your editor.

### Google Colab

The repo is cloned into your Google Drive, so your work survives disconnects and notebooks open in Colab
straight from Drive. Each Colab notebook runs on its own machine, so:

- **your working notebook** installs the pinned packages itself (first cell below), and
- **a separate scratch notebook** runs the git commands.

**One-time setup**

1. Create a GitHub **classic** token: GitHub → Settings → Developer settings → Personal access tokens →
   Tokens (classic) → Generate new token, with the `repo` scope and a short expiration.
   Fine-grained tokens don't work for collaborators on someone else's personal repo.
2. In Colab, open the key icon (Secrets) in the left sidebar, add a secret named `GITHUB_TOKEN` with the token
   as its value, and enable notebook access. Never commit the token.
3. Create a new Colab notebook for git (it saves to `My Drive/Colab Notebooks/`, outside the repo, so it is
   never committed). Paste this cell, uncomment the first-time lines, and run it:

```python
from google.colab import drive, userdata
drive.mount("/content/drive")
token = userdata.get("GITHUB_TOKEN")
REPO = "/content/drive/MyDrive/cs559-project"
URL = f"https://{token}@github.com/byterand/cs559-project.git"

# First time only (set-url keeps the token out of the clone's saved settings):
# !git clone {URL} {REPO} && git -C {REPO} remote set-url origin https://github.com/byterand/cs559-project.git
# !git -C {REPO} config user.name "Your Name" && git -C {REPO} config user.email "you@example.com"

!git -C {REPO} pull {URL} main
```

After the first time, re-comment those lines. Run this cell whenever you start working, to get teammates' changes.

**First cell of every notebook you run in Colab.** It mounts Drive, moves into `notebooks/` so the `../data`
paths and `import preprocessing` work, and installs the pinned versions. It does nothing when run locally,
so it can stay in the notebook for everyone:

```python
# Colab setup: does nothing when run locally
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    import os, sys, subprocess
    from google.colab import drive
    drive.mount("/content/drive")
    os.chdir("/content/drive/MyDrive/cs559-project/notebooks")
    pins = dict(l.strip().split("==") for l in open("../requirements.txt")
                if "==" in l and not l.strip().startswith(("#", "ipykernel")))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    *(f"{p}=={v}" for p, v in pins.items())], check=True)
    mod = lambda p: {"scikit-learn": "sklearn"}.get(p, p)
    stale = [p for p, v in pins.items()
             if mod(p) in sys.modules and sys.modules[mod(p)].__version__ != v]
    if stale:
        raise RuntimeError(f"Old versions of {stale} were already loaded. "
                           "Runtime -> Restart session, then run all cells again.")
```

`ipykernel` is skipped on purpose: Colab manages its own kernel. Pip may warn about conflicts with Colab's
preinstalled packages; that's expected. If the cell stops with the "Restart session" error, do exactly that
and run all again. The second run is quick because everything is already installed.

Open notebooks from Drive: `My Drive/cs559-project/notebooks/`, right-click → Open with → Google Colaboratory.

**Committing from Colab:** save the notebook (Ctrl+S), then in the scratch notebook:

```python
!git -C {REPO} status
!git -C {REPO} add notebooks/<FirstLast>_<k>.ipynb models/subgroup_<k>.joblib
!git -C {REPO} commit -m "Subgroup <k>: <what changed>"
!git -C {REPO} pull --rebase {URL} main
!git -C {REPO} push {URL} main
```

Drive can take a minute to show files written by your working notebook to the scratch notebook. If `git status`
doesn't list your changes yet, wait and run it again.
Don't use Colab's **File → Save a copy in GitHub**: it commits only the notebook, not the model files it wrote.

## Working in the notebooks

- Notebooks run from `notebooks/`, so paths are relative to it: `../data/...`, `../models/...`.
  `import preprocessing` works for any notebook in `notebooks/`. In Colab, the first cell from the Colab section handles this.
- **§3.3.2 member notebooks:** copy `notebooks/TEMPLATE_Subgroup.ipynb` to `MemberName_SubgroupNumber.ipynb` (e.g. `FirstLast_3.ipynb` for subgroup 3),
  put them in `notebooks/`, read `../data/subgroups/subgroup_<k>.csv`, and save your model to
  `../models/subgroup_<k>.joblib`.
- **Don't rerun `1_TrainingData.ipynb` without telling the team.** It regenerates everything in
  `models/` and `data/subgroups/` that the other notebooks depend on.
- Propose changes to `requirements.txt` in the group chat before committing them.

## Committing

1. `git pull` before you start working.
2. Before committing a notebook, **restart the kernel and run all cells** (Colab: Runtime → Restart session and run all). Outputs are committed on purpose, so they must come from one clean top-to-bottom run.
3. Commit a notebook together with the files it writes (e.g. your `models/subgroup_<k>.joblib`), so the outputs and saved models always match.
4. Check `git status` before committing. `.venv/`, editor folders, zips and videos are ignored automatically.

Locally:

```bash
git pull
git add notebooks/<FirstLast>_<k>.ipynb models/subgroup_<k>.joblib
git commit -m "Subgroup <k>: <what changed>"
git pull --rebase    # pick up teammates' commits
git push
```

Line endings are handled by `.gitattributes`; no Git settings are needed.
