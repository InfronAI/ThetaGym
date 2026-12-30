"""Start an OpenEnv service for the twelve public development runs."""

from openenv.core.env_server.http_server import create_app
from .environment import TrainingAction, TrainingEnvironment, TrainingObservation

app = create_app(
    TrainingEnvironment,
    TrainingAction,
    TrainingObservation,
    env_name="thetagym_env",
    max_concurrent_envs=12,
)


def main():
    import os
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
