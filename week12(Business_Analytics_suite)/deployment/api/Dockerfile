FROM python:3.12-slim
WORKDIR /app

COPY deployment/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY data/raw/ data/raw/
COPY deployment/__init__.py deployment/__init__.py
COPY deployment/api/ deployment/api/

# Train inside the image so the models always match the installed scikit-learn version
RUN python -m src.train

EXPOSE 8000
CMD ["uvicorn", "deployment.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
