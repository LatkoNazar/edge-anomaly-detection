FROM python:3.12-slim
WORKDIR /app
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt
COPY demo/ demo/
COPY shared/ shared/
COPY quality/ quality/
COPY artifacts/site/ artifacts/site/
ENV STATION_HOST=0.0.0.0 STATION_THREADS=4
USER 65534:65534
EXPOSE 5050
CMD ["python","-m","demo.app"]
