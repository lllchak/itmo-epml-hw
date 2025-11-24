# ДЗ 1: Настройка рабочего места Data Scientist

---

## Содержание

1. [Структура проекта](#структура-проекта);
2. [Качество кода](#качество-кода);
3. [Управление зависимостями](#управление-зависимостями);
4. [Git worflow](#git-workflow).

---

## Структура проекта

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

## Качество кода

В проекте настроены основные pre-commit хуки, описанные в [.pre-commit-config.yaml](/.pre-commit-config.yaml).

Форматирование и линтинг настроены с помощью black, isort, ruff, mypy и bandit. Все проверки можно запустить через цели `format` и `lint` [Makefile'a](/Makefile) в корне проекта.

```bash
$ make format
$ make lint
```

Пример:
[format_lint.png](../img/hw1/format_lint.png)

## Управление зависимостями

Управление зависимостями настроено через Poetry, файлы конфигураций расположены в корне проекта: [pyproject.toml](/pyproject.toml) и [poetry.lock](/poetry.lock).

Для установки всех нужных зависимостей локально настроена цель `install` [Makefile'a](/Makefile) в корне проекта.

```bash
$ make install
```

Пример:
[install.png](../img/hw1/install.png)

## Git workflow

Создан публичный гит репозиторий, расположенный на [GitHub](https://github.com/lllchak/itmo-epml-hw), сдача работ осуществляется через заведение пул-реквеста из ветки с названием `hw/<number>`

Пример:
[pre_commit.png](../img/hw1/pre_commit.png)
