FROM mambaorg/micromamba:1.5.8
SHELL ["/bin/bash", "-lc"]
WORKDIR /app


COPY PlateApp/Inference/environment_anpr.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml && micromamba clean --all --yes
ENV PATH=/opt/conda/bin:$PATH




COPY PlateApp/Inference/ .
RUN mkdir -p static
EXPOSE 8000
CMD ["uvicorn","app_anpr:app","--host","0.0.0.0","--port","8000"]