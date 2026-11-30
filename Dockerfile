FROM python:3.11-slim

WORKDIR /app

# Install the app's dependencies (not the dev tools) straight into the image's Python.
RUN pip install --no-cache-dir "poetry>=2.1,<3" \
    && poetry config virtualenvs.create false
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root --no-interaction

COPY . .

# Run as a regular user, not root. It owns /app so the agent can write its logs/ folder.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
# No recent-file copies in a container: on a shared host every visitor would see them.
ENV RECENT_FILES_DIR=""
# Your Mac's files aren't in the container, so opening and saving by path is off.
ENV ALLOW_FILE_PATHS=0
EXPOSE 8501

# The OpenAI key is passed in at run time (docker run --env-file .env), never baked in.
# PORT lets a host such as Render pick the port; locally it defaults to 8501.
# exec makes Streamlit the main process (PID 1), so it gets the stop signal from docker stop.
CMD ["sh", "-c", "exec streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]
