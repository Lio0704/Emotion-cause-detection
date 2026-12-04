# CPU image for the Gradio demo (and for running tests / evaluation).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only PyTorch keeps the image small (~1.5 GB instead of ~6 GB).
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# Code, raw data and (if present) trained checkpoints in outputs/.
COPY . .

EXPOSE 7860
# MODEL=joint | pipeline | baseline (falls back to baseline if no checkpoint)
ENV MODEL=joint PORT=7860
CMD ["python", "app.py"]
