FROM python:3.12-slim
WORKDIR /app
COPY requirements-server.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt
COPY server.py face_detection.py ./
COPY models/ ./models/
COPY static/ ./static/
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
