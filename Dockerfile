# ── Build Stage ───────────────────────────────────────────────────────────────
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Train the model during build so the image ships with model.pkl
RUN python train_model.py

# Expose port (Railway injects PORT env var)
EXPOSE 5000

# Run Flask app via gunicorn for production
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} app:app"]
