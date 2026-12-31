FROM node:22-bookworm-slim AS pi
RUN npm install -g @earendil-works/pi-coding-agent@1.12.0

FROM python:3.12.11-slim-bookworm
COPY --from=pi /usr/local/ /usr/local/
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 ca-certificates bash \
    && rm -rf /var/lib/apt/lists/* && groupadd -g 10001 agent \
    && useradd -u 10001 -g agent -M -d /work agent \
    && find / -xdev -type f -perm /6000 -exec chmod a-s {} +
COPY docker/ml-harbor/requirements.txt /opt/
RUN pip install --no-cache-dir -r /opt/requirements.txt
ENV PYTHONHASHSEED=0 PYTHONPATH=/opt PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    HOME=/work PI_CODING_AGENT_DIR=/tmp/pi-agent PI_OFFLINE=1 JEV_MODE=ml
COPY src/jev_tabular/data.py src/jev_tabular/errors.py src/jev_tabular/prediction.py \
     src/jev_tabular/evaluation.py /opt/jev_tabular/
COPY src/jev_tabular/hl_runtime/ /opt/jev_tabular/hl_runtime/
COPY src/jev_harbor/__init__.py src/jev_harbor/cli_common.py src/jev_harbor/cli_ml.py \
     src/jev_harbor/atomic.py src/jev_harbor/isolation.py src/jev_harbor/verifier.py /opt/jev_harbor/
COPY src/jev_tabular/agent_runtime/ /opt/jev_tabular/agent_runtime/
RUN ln -s /opt/jev_tabular/agent_runtime /opt/jev_tree_tools
COPY src/jev_harbor/skills/ml-modeling/ /opt/pi-agent/skills/ml-modeling/
RUN printf '%s\n' '#!/bin/sh' 'exec python -u -P -m jev_harbor.cli_ml "$@"' >/usr/local/bin/jev-ml \
    && chmod 755 /usr/local/bin/jev-ml && install -d -o agent -g agent -m 700 /work
RUN groupadd -g 10002 runner && useradd -u 10002 -g runner -M -d /nonexistent runner \
    && install -d -m 700 /tests && install -d -o agent -g agent -m 700 /tmp/pi-agent \
    && ln -s /opt/pi-agent/skills /tmp/pi-agent/skills
WORKDIR /work
USER agent
RUN pi --version && pi --help >/dev/null && jev-ml --help
CMD ["sleep", "infinity"]
