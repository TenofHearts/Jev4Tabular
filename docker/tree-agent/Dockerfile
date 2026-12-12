FROM python:3.12.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd -u 10001 -U -M agent && find / -xdev -type f -perm /6000 -exec chmod a-s {} +
COPY docker/tree-agent/requirements.txt /opt/
RUN pip install --no-cache-dir -r /opt/requirements.txt
COPY src/jev_tabular/agent_runtime/ /opt/jev_tree_tools/
ENV PYTHONPATH=/opt PYTHONDONTWRITEBYTECODE=1 HOME=/work
WORKDIR /work
USER 10001:10001
CMD ["sleep","infinity"]
