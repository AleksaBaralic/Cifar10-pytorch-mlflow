FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Zavisnosti se kopiraju i instaliraju pre koda, da Docker kesira ovaj sloj
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Samo ono sto aplikacija koristi pri pokretanju
COPY app.py .
COPY src/models.py src/inference.py ./src/
COPY configs/normalization.json ./configs/
COPY models ./models
COPY results/final ./results/final
COPY results/comparison/comparison_table.csv ./results/comparison/

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
