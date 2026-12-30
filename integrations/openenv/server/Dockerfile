FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ENABLE_WEB_INTERFACE=true GRADIO_ANALYTICS_ENABLED=false HOME=/home/user
RUN useradd -m -u 1000 user
WORKDIR /app
RUN pip install --no-cache-dir openenv==1.2.0 gymnasium==1.4.0 numpy==2.5.5
COPY --chown=user:user . .
USER user
EXPOSE 8000
CMD ["python", "-m", "server.app"]
