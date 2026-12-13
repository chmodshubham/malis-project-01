# MALIS Project 1: Fishing Season and Multi-Armed Bandits

Code for MALIS Project 1 by Soulaimen (log `bouazza`), Shubham Kumar (log `kumarsh`) and Adhitya
(log `kanakara`). `agents.py` holds every agent, and `experiment.ipynb` runs every experiment of
the report.

## Prerequisites

| Tool  | Check             | If missing                                                  |
| ----- | ----------------- | ----------------------------------------------------------- |
| conda | `conda --version` | Install Miniforge from https://conda-forge.org/download/      |

The environment created below brings Python 3.12, numpy, matplotlib and Jupyter. Nothing else is
needed. Creating it requires an internet connection.

## Setup

Unzip the submission, then run these commands. Replace `<submission folder>` with the folder that
holds `agents.py`.

```bash
cd <submission folder>

# Create the environment
conda create -n malis python=3.12 numpy matplotlib jupyter -y

# Turn the environment on
conda activate malis
```

## Running the experiments

```bash
cd <submission folder>

# Turn the environment on
conda activate malis

# Run the notebook from top to bottom and save its outputs
jupyter nbconvert --to notebook --execute experiment.ipynb --output experiment.ipynb
```

The run takes under a minute and writes the results back into `experiment.ipynb`. All figures of
the report appear in the notebook itself.

To work interactively instead, open the notebook in the browser, then use Kernel, Restart and Run
All:

```bash
cd <submission folder>

# Turn the environment on
conda activate malis

# Open the notebook in the browser
jupyter notebook experiment.ipynb
```

## Files

The notebook imports by plain name, so all these files must stay in one folder.

| Path                        | Content                                   |
| --------------------------- | ----------------------------------------- |
| `fishing.py`                | The provided simulator                    |
| `agents.py`                 | All agents                                |
| `experiment.ipynb`          | All experiments and figures               |
| `fishing_log_bouazza.json`  | Game log of Soulaimen                     |
| `fishing_log_kumarsh.json`  | Game log of Shubham Kumar                 |
| `fishing_log_kanakara.json` | Game log of Adhitya                       |
| `report.pdf`                | The report                                |
| `malis_project01.pdf`       | The assignment handout                    |

> [!NOTE]
> Every result is reproducible. The notebook evaluates each agent on fixed bay seeds
> (`SEEDS = range(N_BAYS)` with `N_BAYS = 1000`, and seeds `range(200)` for the contextual bays),
> and every agent draws its random choices from a seeded generator.

## Cleanup

```bash
# Turn the environment off
conda deactivate

# Delete the environment
conda env remove -n malis -y
```
