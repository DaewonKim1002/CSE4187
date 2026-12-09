# One image for every module: simulator, Uplift, Retention, CLV and Final Strategy.
# docker-compose.yml runs the whole pipeline in it (README "Docker").
# Python 3.12.3 is the version of the checked environment (requirements-lock.txt), and the
# Final Strategy block runner accepts no other version (final_strategy/block_runner.py).
FROM python:3.12.3-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/simulator/src:/app

# LightGBM (Retention) loads the system OpenMP runtime libgomp.so.1, which the slim image does
# not include. It is the only system library the installed packages need that the image lacks:
# the other wheels bundle their native libraries, matplotlib bundles its fonts, and sqlite3 is
# part of the Python build. The version is not pinned because the Debian archive keeps only the
# current bookworm version.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies are installed before the rest of the code is copied, so a code change does not
# reinstall them. The command is the README's; requirements.txt installs the simulator package
# from ./simulator, so its package definition and sources come first.
COPY requirements.txt requirements-lock.txt ./
COPY simulator/pyproject.toml simulator/
COPY simulator/src simulator/src
RUN python -m pip install -r requirements.txt -c requirements-lock.txt \
    && python -m pip check

COPY . .
