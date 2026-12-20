# Stock vLLM 0.32.0 plus our model registrations (no custom kernels).
# docker build -t classification-vllm:0.32.0 -f src/classification/serve/Dockerfile .
FROM vllm/vllm-openai:v0.32.0
COPY pyproject.toml /opt/classification/
COPY src /opt/classification/src
RUN pip install --no-cache-dir --no-deps /opt/classification
