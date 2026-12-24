"""The codebase RepoScout's prompts and tool descriptions name.

The prompts were written for Apache Airflow. To run the same pipeline on another
codebase, set REPOSCOUT_PROJECT_NAME, REPOSCOUT_PROJECT_SHORT and
REPOSCOUT_EXAMPLE_PATH: `localize` swaps only those names, so the rest of every prompt
stays word for word the same. With the defaults it returns the text unchanged.
"""

from __future__ import annotations

AIRFLOW_NAME = "Apache Airflow"
AIRFLOW_SHORT = "Airflow"
AIRFLOW_EXAMPLE_PATH = "airflow-core/src/airflow/models/dagrun.py"


def localize_text(text: str, name: str = AIRFLOW_NAME, short: str = AIRFLOW_SHORT,
                  example_path: str = AIRFLOW_EXAMPLE_PATH) -> str:
    """Replace the Airflow names in `text` with another project's."""
    if (name, short, example_path) == (AIRFLOW_NAME, AIRFLOW_SHORT, AIRFLOW_EXAMPLE_PATH):
        return text
    text = text.replace(AIRFLOW_EXAMPLE_PATH, example_path)
    text = text.replace(AIRFLOW_NAME, name)
    return text.replace(AIRFLOW_SHORT, short)


def localize(text: str) -> str:
    """`localize_text` with the names from Settings (environment or .env)."""
    from reposcout.config import get_settings

    s = get_settings()
    return localize_text(text, s.project_name, s.project_short, s.example_path)
