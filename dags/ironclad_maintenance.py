"""Keeps the ranker fresh without a person in the loop.

Every day: has traffic drifted? If so, retrain and let the promotion gate decide.
Every week: retrain anyway, so new trusted clicks are used even when nothing drifted.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

IRONCLAD = "cd /opt/ironclad && .venv/bin/ironclad"
DEFAULTS = {"retries": 2, "retry_delay": timedelta(minutes=5), "execution_timeout": timedelta(hours=1)}

with DAG(
    "ironclad_daily",
    schedule="17 2 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULTS,
    doc_md=__doc__,
):
    index = BashOperator(task_id="rebuild_search_index", bash_command=f"{IRONCLAD} index")
    # Exit code 99 means "no drift", which skips the retraining below instead of failing it.
    drift = BashOperator(task_id="check_drift", bash_command=f"{IRONCLAD} drift", skip_on_exit_code=99)
    retrain = BashOperator(task_id="retrain_and_judge", bash_command=f"{IRONCLAD} autopilot --force", retries=0)
    index >> drift >> retrain

with DAG(
    "ironclad_weekly",
    schedule="43 3 * * 0",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULTS,
    doc_md=__doc__,
):
    BashOperator(task_id="retrain_and_judge", bash_command=f"{IRONCLAD} autopilot --force", retries=0)
