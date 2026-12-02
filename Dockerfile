FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so that this layer is cached when only code changes.
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . .

EXPOSE 8501

# Bind to all interfaces so the app is reachable from outside the container.
CMD ["streamlit", "run", "app/Home.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
