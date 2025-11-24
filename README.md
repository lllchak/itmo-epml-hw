# Titanic EPML

## Description

Repository with basic scripts and models for Titanic survival chance prediction.

## Quick start

```bash
$ git clone <REPO_URL>
$ cd <REPO_URL>

$ python -m venv venv
$ source venv/bin/activate

$ make (installs deps, run formatters & tests with report)
```

## Docker

```bash
$ make docker-build (builds docker image)
$ make docker-run   (builds & run daemon docker container)
$ make docker-clean (stops & removes running docker container)
```

## Project structure

```text
├── LICENSE
├── Makefile
├── README.md
├── pyproject.toml     <- Project configuration file with package metadata
├── docs               <- Project's docs with HW reports. Naming convention - hw(1|2|3|4|5|6).md
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── models             <- Trained and serialized models
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number,
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
└── src                <- Source code
    │
    ├── __init__.py
    │
    ├── config.py               <- Config file
    │
    ├── dataset.py              <- Data gathering & prep script
    │
    ├── features.py             <- Features engineering script
    │
    ├── modeling                <- Training & predicting scripts
    │   ├── __init__.py
    │   ├── predict.py          <- Model inference with trained model script
    │   └── train.py            <- Train models script
```

## cookiecutter

Repository can be used as cookicutter template

```bash
$ pip install cookiecutter-data-science

$ ccds lllchak/itmo-epml-hw
```
