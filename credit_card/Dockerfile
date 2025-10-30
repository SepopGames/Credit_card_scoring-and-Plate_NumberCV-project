FROM python:3.12-slim
WORKDIR /app
COPY credit_card/requirements_scoring.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY credit_card/ .
EXPOSE 9000
CMD ["uvicorn","service:app","--host","0.0.0.0","--port","9000"]