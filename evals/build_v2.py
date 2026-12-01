"""Build eval set v2: v1's 82 questions plus 218 from fixes across more of airflow-core.

v1 covers bug fixes that changed 1-3 files in airflow/models/. v2 widens the scope to
the packages listed in SCOPES and keeps every v1 question unchanged (ids v1-*).

The 218 new fixes were chosen like this, so the set isn't hand-picked for difficulty:
1. Commits on main from 2025-06-01 up to the indexed commit that changed 1-3 non-test
   .py files under airflow-core/src/airflow, all inside SCOPES, all present at the
   indexed commit.
2. Titles that describe a behavior fix; test-only, typo, typing, import, metric, UI-only,
   migration and refactor commits were dropped by reading each title (301 remained).
3. A seeded random sample of 218 (random.Random(2026)), so v1 + v2 = 300 questions.

Each question was drafted by Claude from the commit title and PR description, phrased
as a developer would ask about the behavior and avoiding the file name. Gold evidence =
the non-test .py files the commit changed, read from `git show`.

Usage: python evals/build_v2.py data/airflow > evals/airflow_v2.jsonl
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

SRC = "airflow-core/src/airflow/"
SCOPES = [
    "models", "jobs", "serialization", "dag_processing", "ti_deps", "executors", "callbacks",
    "triggers", "api_fastapi/core_api", "api_fastapi/execution_api", "assets", "timetables",
    "utils", "secrets", "listeners", "task",
]
INDEX_COMMIT = "d099acc6a4061d1f364785d3b6224c99c5cea704"
V1 = Path(__file__).with_name("airflow_v1.jsonl")

QUESTIONS = {
    "f9dca510f9": "In multi-team mode, why could a task or trigger read a global AIRFLOW_VAR_ environment variable instead of its team's secret?",
    "7e176c79bc": "Why could a Dag bundle sync lose updates when the bundle reads a connection while refreshing?",
    "322c178e05": "Why would the asset events API return each event several times when name_prefix_pattern is the match-all '~'?",
    "4495e92002": "How are values read from the asset and task state stores decoded, and what happens when a stored value is null?",
    "1d3d8f533f": "What happens when a queued Dag run's timetable fails to load while the scheduler tries to start it?",
    "1d1d17bb71": "How could the LocalExecutor deadlock while putting a workload on its queue, and how does it avoid that?",
    "20e4e57097": "How does the scheduler avoid building a huge IN list when it reads queued asset events?",
    "402ab11a4b": "Why would the Execution API load a Dag's timetable, and how is that avoided for endpoints that only need the serialized Dag?",
    "b99f4a9b3f": "Why could a task instance that failed while still queued show up under start_date_gte filters in the task instances API?",
    "6aee277d4a": "Why could syncing log templates fail when a custom SQLAlchemy schema is configured?",
    "b8db2af9cd": "Why would ordering the Dag list by state or start_date return a 500 error?",
    "f5038e6783": "Why could dynamically mapped tasks never run on scheduled Dag runs, and what does a SAVEPOINT have to do with it?",
    "098d017473": "What happens to a Dag whose timetable fails to load during parsing? Is it reported anywhere?",
    "cf839aca89": "Why could a long-running task fail with 'Signature has expired' even though the Execution API refreshes JWT tokens?",
    "e87c35e344": "Why did POST /connections/defaults return 400 or 500 errors in multi-team mode?",
    "ef9feefd83": "Why would the Grid and Graph views fail with a 500 error for a Dag with cyclic task group dependencies?",
    "1ab53cd8e3": "How does the UI's asset schedule for a Dag depend on which assets the viewing user can read?",
    "370606c106": "Why could a Dag stay blocked by max_active_runs until the next time its file is parsed?",
    "0ca87cb831": "In a mapped task group, why could a short-circuit task returning False skip only the next task and not later ones?",
    "40832901c5": "How does the LocalExecutor track which tasks are running, and why could tasks be missing from its running set?",
    "0def984b04": "What does a bulk API endpoint return when one action entry in the request is malformed?",
    "82f45f4226": "Why would testing a connection that has no port fail?",
    "568d6b3cce": "Why could airflow db clean silently skip some tables when it is limited to certain Dags?",
    "36a9a63ac0": "Why could the Calendar view show planned cron runs at the wrong times for a Dag with a non-UTC timezone?",
    "6d9cc2ed37": "Why could the Dag processor job crash with 'write to closed file' after killing an orphaned processor?",
    "4dd620f48d": "How does the Execution API's XCom slice endpoint handle start and stop bounds that cross each other?",
    "31117014f3": "Why could a Dag stop being scheduled after its cron schedule was changed to a coarser one, such as hourly to daily?",
    "5c40e73244": "How does the partitioned Dag runs UI listing avoid revealing whether a Dag the user cannot see exists?",
    "adaaf3a01e": "Why would setting grid_view_sorting_order to hierarchical_alphabetical break the Graph and Grid views?",
    "c1fcbefd71": "How does the Dag version inflation checker track whether code is inside a Dag context when with-statements are nested?",
    "13b2969c78": "What happens when one Dag callback request fails while the Dag processor is running a batch of callbacks?",
    "efec6ba352": "Why could the clearTaskInstances endpoint return a 500 instead of a 422 for an invalid request body?",
    "6194df6d70": "Why could a manually triggered run get a zero-length data interval around a DST change?",
    "d1e5f1a613": "Why could the Calendar view hang for a Dag with a high-frequency cron schedule like every five minutes?",
    "fe5107f1f8": "Why could the Grid view fail to load a large Dag on MySQL?",
    "dcd651c32a": "What error does Airflow raise when a task's executor is not configured, and which config option does it point to?",
    "ef54cd661c": "How are Dags from zip-packaged files deactivated when they become stale?",
    "5b04b42936": "What happens when one of the scheduler's periodic maintenance actions, like removing unreferenced triggers, raises an error?",
    "664e2a8b57": "Why could filtering asset events by an extra key containing a dot match the wrong events on SQLite?",
    "bc033da913": "What does the Execution API return when trigger_dag_run is called with values that raise a ValueError?",
    "4f6186db09": "How are trigger kwargs decoded for asset watcher triggers?",
    "2c1035a973": "Why could Trigger.clean_unused make the triggerer crash on large deployments, and how is the query written?",
    "ebe6c58d42": "Why could the triggerer crash-loop when json_logs is enabled?",
    "66ea88f0be": "Does the active runs count on the Dag details endpoint include queued runs?",
    "a564b789a6": "When a task instance's note and state are patched together, which is written first, and why does that matter for listeners?",
    "d4a4d853e9": "Why could the scheduler send duplicate callbacks when a task hits a heartbeat timeout?",
    "5820c02124": "Why could the triggerer report a negative trigger queue delay metric?",
    "d6cd4595db": "Why could airflow db clean hang on MySQL when a delete fails?",
    "87089a53a2": "Why could reading the logs of a running task fail with a TypeError when resuming from a log position?",
    "87bf0236d9": "Why could the Assets dependency graph in the UI come out blank?",
    "b56771c8c7": "Why could every parse of a Dag with a mapped task that has a retry_policy create a new Dag version?",
    "a1f81efde9": "Why could materializing an asset through the API drop the partition date on a partitioned Dag run?",
    "578c1a6183": "Why could the triggerer or Dag processor crash with SIGSEGV on macOS, and how do they start child processes?",
    "73700f08d0": "Why could data intervals drift for monthly or yearly schedules when catchup is disabled?",
    "7790bb5299": "Why would the Dag details page return a 500 for a Dag that has no fileloc?",
    "e886dfd05e": "Can the in-process Execution API start without api_auth.jwt_secret set?",
    "e761931699": "Why could the scheduler crash on an unpicklable pod_override when using the KubernetesExecutor?",
    "fa273d8307": "What happens in the triggerer when a trigger subclass does not call super().__init__()?",
    "49ef2f890b": "How many queries does bulk deleting Variables through the API run?",
    "4dc98451ba": "Why could an unmapped task deadlock when some of its mapped upstream tasks are removed?",
    "40b6796fac": "How does bulk Dag run authorization look up team names, and how many queries does it run?",
    "8f36246f45": "Why could the import errors API return the wrong total_entries when one file defines several Dags?",
    "16d95dd887": "How does the none_failed_min_one_success trigger rule decide whether a task can run?",
    "48029203f7": "How are Dag file names turned into Dag processor metric names, and why do they need sanitizing?",
    "4677e1e0c4": "Why could a KubernetesExecutor pod_override be stored as a string when the cncf.kubernetes provider is not installed?",
    "4b407142e5": "How are cron presets like @daily resolved before a cron expression is validated?",
    "0c2079585e": "Why could the Dag file processor manager hang silently when the database has lock contention?",
    "f4cc43d37c": "What does the REST API return for a Variable whose value can't be decrypted?",
    "862b647fac": "How is a ONE_FAILED trigger rule evaluated for a task inside a mapped task group?",
    "d9e5446aaa": "How does the Execution API avoid logging bearer tokens when authentication fails?",
    "66a1a64315": "Why could a callback's state never update from executor events?",
    "e31cca1258": "How many queries does the bulk task instance delete endpoint run?",
    "32e7000891": "Why could a bulk create with action_on_existence=overwrite bypass team-based authorization?",
    "93a078a20d": "What does the import errors API return for a file that has no registered Dag?",
    "eca91dc5c2": "Why could a Dag with fail_fast=True fail to stop sibling tasks when a reschedule date exceeds MySQL's TIMESTAMP limit?",
    "58cd0e05d2": "What redaction message does the import errors API show for a file with no registered Dag?",
    "ac39596bd5": "How does the scheduler handle a stale executor success event for a task that a trigger already moved back to scheduled?",
    "91806fd139": "How many queries does the bulk pool delete endpoint run?",
    "90051561e7": "How are callables inside a dict template field serialized, and why could the result differ between parses?",
    "692728371f": "How does the Dag processor clean up orphaned callbacks for files in versioned bundles?",
    "d8865dd424": "How does the log server extract the requested file name from the URL, and why is lstrip wrong there?",
    "a6798ab8d8": "Why could the triggerer leak file handles when uploading a trigger's log to remote storage fails?",
    "dcfa271563": "Why could the scheduler crash with a StaleDataError while verifying a Dag run's integrity?",
    "31d4837c5d": "Why could the API server leave temporary files in /tmp when streaming large task logs?",
    "38a51dc1fa": "Which bundle_version does the scheduler put on task callbacks for a Dag that disables bundle versioning?",
    "099fd2b03f": "Why could the triggerer crash when several triggers call synchronous SDK methods at the same time?",
    "403a1ebaa7": "Why could building the task run context fail when the Dag run's state is expired?",
    "9b18d230d3": "Do partitioned backfill runs get a partition_date?",
    "ff15983262": "How is a pod_override in executor_config serialized in Dag details responses and for the executor?",
    "504694ec67": "When clearing a Dag run with only_new, how are existing tasks handled?",
    "eba9b65a58": "How does the import errors API decide which files a user can see, and why did matching on fileloc fail?",
    "c4252ba97b": "Why could a task that uses a reserialized command keep creating new Dag versions?",
    "cf3452d76e": "Why could the asset graph view show Dags the user doesn't have permission to see?",
    "1e64f418ad": "Why did every Execution API request check out a database connection even with multi_team disabled?",
    "f089b5b2e9": "Why could rendering a trigger's templates fail when the operator's template_fields differ from the trigger's attributes?",
    "87d35caaf9": "How could multiple scheduler replicas create duplicate deadline callbacks for the same missed deadline?",
    "b91394aa4c": "How does the scheduler handle an asset-triggered Dag that has no serialized Dag yet?",
    "9504886608": "Why could PATCH /dags with a dag_id_pattern skip some Dags because of pagination?",
    "f5ccebc836": "How many queries do the Execution API's task instance states and count endpoints run?",
    "498acc8cf2": "Why could timeout_with_traceback crash on Windows or outside the main thread?",
    "37c43ddd99": "Why could a backfill be marked complete before its Dag runs were created?",
    "d15a756873": "How is the teardown scope evaluated in the trigger rule dependency, and why does lazy iteration matter there?",
    "6b5c64c814": "What does the Dag version inflation checker flag, and what caused false positives?",
    "b31231445c": "Which form is used when an asset is materialized from the API?",
    "acdd9da1ce": "What does the XCom API store when you POST or PATCH an XCom value?",
    "1baafd4865": "How are partitioned Dag runs ordered?",
    "20bb220423": "Why could partitioned asset events trigger Dags that are not partition-aware?",
    "4f2493d9b4": "How are '..' sequences in dag_id and run_id handled, and why do they matter for log paths?",
    "402fc1e85f": "What happens to the rest of the scheduling loop when scheduling one Dag run raises an exception?",
    "bc1bf43717": "Why could the backfills API fail to serialize a backfill whose dag_run_conf is null?",
    "b93d3798cf": "Why could parsing a file in one bundle update import errors for Dags in other bundles?",
    "00dc4203e7": "Why could the same log lines be returned twice when reading resumes from log_pos?",
    "06b74e0c48": "Why could decoding a timetable that uses a relativedelta fail?",
    "ed237dff7c": "Which task-level audit log events are recorded when a task starts running and when it succeeds?",
    "6e6c50f24e": "What happens when the scheduler builds a task callback for a task instance with no dag_version?",
    "44900b84a9": "Why could reading a connection or variable from the metastore secrets backend drop unrelated pending objects from the session?",
    "68afaa6e59": "How do the asset manager and scheduler decide whether a Dag is partitioned?",
    "43c17c6730": "Which task instance context is passed to a Dag-level success or failure callback?",
    "e17464882c": "Why could the triggerer's logger find its file descriptor closed after a trigger was removed?",
    "b196cf3d1c": "How is the JWT token kept out of logs when a workload is printed?",
    "ec751185e3": "Why could the task instances API look up a Dag run from a different Dag?",
    "25e9284a1d": "What happens when a worker's log server returns 404 for an older retry attempt's logs?",
    "db94869519": "Why could total_received be inflated in the partitioned Dag runs API?",
    "0f64abcee3": "What validation does the Execution API do on task instances in its human-in-the-loop routes?",
    "f1cdbcb971": "For POST requests on variables, connections and pools in multi-team mode, where does the team name for the auth check come from?",
    "54a2a662d4": "Why could manually triggering a Dag with a CronPartitionedTimetable fail?",
    "060532bddb": "Why could the Grid view crash when a task was turned into a task group between Dag versions?",
    "f504ba7e31": "How are asset events attached to a partitioned Dag run created from partitioned asset events?",
    "39a4dfc666": "Why could importing a Variable whose value is a list from a local file fail?",
    "a4a6eb2dd7": "Why could the scheduler create a Dag run from the wrong partitioned asset events when partition keys differ?",
    "71f84fa3d8": "Why could the scheduler crash when enqueuing a task instance with a null dag_version_id after an upgrade from Airflow 2?",
    "1ceb7ed47b": "How does the pools API represent unlimited slots?",
    "f5e70fc34f": "How does the Dag processor keep files with pending callbacks at the front of its queue when it re-sorts files?",
    "d54cf8e6d8": "What happens when the scheduler can't deserialize a Dag?",
    "73451c57ec": "How does asset-based scheduling handle Dags that are stale?",
    "1163e92068": "How is Dag-level access checked when the dag_id is passed as a query parameter?",
    "c064739d3a": "What permission checks does the event logs endpoint apply?",
    "0238244413": "What happens in the triggerer when a trigger event can't be serialized?",
    "efb27dc9e2": "When you test a connection that is already saved, how are its masked password and extra filled in?",
    "fbb200e415": "Why could a change in a Dag file's path create a new Dag version even when the Dag didn't change?",
    "4f0b7e9aca": "Why could sensitive fields in a connection's extra become required in the connection form?",
    "b7fe72676f": "Which characters can a pool name contain, and why are they limited?",
    "bca0a63ec3": "Is the abandoned attempt recorded in task instance history when the scheduler resets orphaned task instances?",
    "2838f04b89": "What heartbeat threshold does the Dag processor's health check use?",
    "c36e5ec71d": "How is concurrency handled when the asset manager updates partitioned asset Dag run records?",
    "6e3e51201e": "How are XCom keys with special characters like '/' handled in the API?",
    "d46a9d1206": "Why could a Dag get a different hash on every parse when a template field holds a dict?",
    "24e682c593": "Why could an asset used only as an inlet be marked orphaned?",
    "22af27ea5a": "How could two concurrent schedulers start more backfill Dag runs than max_active_runs allows?",
    "acfcba15c8": "Why could the Grid view show the wrong duration for a backfill that lasted more than a day?",
    "8d121e175d": "What happens to an Asset's extra when it is emitted through an AssetAlias?",
    "796b46ee8a": "Why could import errors stay in the database for files that parse successfully but no longer define any Dags?",
    "1c3ac6c6d0": "How is timeout_after applied when the triggerer runs a trigger?",
    "e95748a964": "How does logout work in the core API?",
    "e05849de0b": "When can the Execution API ignore a NotFullyPopulated error while scheduling downstream tasks?",
    "86c0848a30": "How are connection form fields from providers' hooks loaded when the FAB provider isn't installed?",
    "07d2892974": "How are task instances counted in a task group's header in the Grid view?",
    "27c9b9406d": "How does Airflow update a dynamic Dag that has no task instances without loading its whole serialized Dag?",
    "ae2a4fd504": "Why could the Dag processor fail to find a connection needed to initialize a Dag bundle?",
    "5013aad00b": "Why could the Dag processor crash on MySQL when only the letter case of a Dag tag changes?",
    "833717a53a": "How does the scheduler load the Dag run for task instances it validates for the Execution API?",
    "757db27391": "Why could fetching the latest serialized Dag fail with 'Out of sort memory' on MySQL?",
    "7cec2a78ac": "Why could the triggerer fail on deferred triggers that were created before an upgrade from Airflow 2?",
    "c3f53b1d59": "How is the Grid view's topological sort of task groups computed, and when does it stop?",
    "4791bbb520": "What shape do Dag params have in the Dag and task API responses?",
    "800f733c22": "How can you clear specific map indexes of a mapped task through the API?",
    "b7cb84e65f": "How can Dag processor callbacks call get_ti_count and get_task_states?",
    "da66c41726": "How do include and exclude patterns in .airflowignore take precedence over each other?",
    "9ef4f12a5b": "Why could the Dag processor crash when parsing_pre_import_modules is on and a provider has missing optional dependencies?",
    "04d3c440e3": "Which callback runs when a task that still has retries is killed externally?",
    "a18fc01dbd": "Why could the scheduler crash when an email notification callback was stored in the database?",
    "6d3e841d0c": "How does a mapped task handle a zero-length input when its Dag run is rerun?",
    "c6531bb063": "How is a cron expression described when it sets both day-of-month and day-of-week?",
    "130f4ae199": "How does the Grid view query serialized Dags, and why was it slow?",
    "1f976d00fc": "Why could the scheduler crash after an upgrade from Airflow 3.0 to 3.1 when retry_delay is None?",
    "8725fac36a": "Where does a Dag's timetable_summary come from in the serialized Dag?",
    "32995675d0": "How are serialized Dags converted when downgrading Airflow to an older serialization format?",
    "4394b8fdf1": "Why could the LocalExecutor start a task before its queued state was committed?",
    "f9400cc40c": "What does the assets UI endpoint return for last updated when an asset event is no longer in the queue?",
    "aece98b1f0": "Why could deserializing a Dag fail with 'Unknown priority strategy' when weight_rule is set to a non-default value?",
    "1492060884": "What is the user who responded to a human-in-the-loop request called in the public API?",
    "f5b1eb437f": "What happens when a trigger calls get_connection without wrapping it in sync_to_async?",
    "c9e1089fcb": "How does the scheduler adopt orphaned tasks that were started under Airflow 2?",
    "9bc58a20e5": "How is the 'next' URL checked after login, and why could relative URLs be rejected as unsafe?",
    "b069f1fdbf": "What logs are shown for a task that never ran because its upstream tasks failed?",
    "5cdbdc6712": "Why could downgrading the database to Airflow 2 stop when the FAB tables exist?",
    "98e2f6aed3": "Why could a Dag disappear after its file was processed only for callbacks?",
    "6dd02f9533": "In what order does the Dag processor fetch callbacks, and how does priority_weight affect it?",
    "ba120e2db1": "How can a notifier in a Dag processor callback read XComs?",
    "f9adaadfd5": "Why could tasks that were cleared while running stay in the RESTARTING state?",
    "e36a809ebd": "Why did the LocalExecutor only start every second task submitted to it?",
    "e790409e0c": "How are edges computed for the Graph view when a Dag has mapped operators?",
    "2821393915": "Which XCom endpoints support include_prior_dates across Execution API versions?",
    "723297fcf1": "When does Dag parsing fall back to default data for a Dag's fields?",
    "bec069c161": "Why could task_queued_timeout stop working after a Dag's first run?",
    "f685c61704": "Which map index is used when a task in a nested task group pulls XComs from a sibling in the same mapped group instance?",
    "bfd0bbe4ce": "Why does the triggerer log a warning that a trigger was added twice, and how often?",
    "815e983dc2": "How are empty options or chosen_options handled when writing a human-in-the-loop response?",
    "cdab6d73dd": "Why could some Dag import errors such as 'role does not exist' not be saved?",
    "0caa87b061": "How does the pools API handle pool names that contain a '/'?",
    "5964ab54ee": "Does the dashboard UI endpoint filter its counts by the Dags the user can access?",
    "3df18a07a1": "Why could reading served logs fail with a type error for a task instance history record?",
    "5619bf196e": "How does the Execution API find the human-in-the-loop details when a task instance has been cleared?",
    "94580537f5": "Why could the scheduler fail with a DetachedInstanceError while handling heartbeat timeouts?",
    "6cc2232a79": "How are human-in-the-loop details handled when a task instance is retried?",
    "d458554347": "How does the database downgrade check which Airflow version it can roll back to?",
    "0d6e4172e6": "What logs does the API return for a task that was skipped?",
    "bb93415b6e": "Which field name is used for a connection's schema when the triggerer retrieves a connection?",
    "11c132e75a": "Why could the bundle_name filter on the import errors endpoint have no effect?",
    "8ef792dafe": "Why could editing a connection that has a sensitive extra field break or lose the field?",
    "b1be383536": "How are multiple Dag owners parsed from the owners string, including whitespace?",
    "3df86abc26": "What happens when you view the details of a Dag version whose bundle is no longer configured?",
    "b8b7f4a112": "How does the Dag processor detect that a parsing subprocess has closed its output?",
    "4f26e456cb": "What happens to import errors when a Dag bundle becomes inactive?",
    "073fe2ea19": "How is a Dag run's data interval inferred when it's missing, such as for older runs?",
    "94bacc93bd": "How does the streaming log reader stop when the end-of-log mark never arrives?",
    "ce4e9e8ea2": "What does the extra links API return when the task instance isn't found?",
    "d8bfa4309d": "How does airflow db clean archive large tables without running out of memory?",
}

# Identifier-like tokens: snake_case, dotted names, CamelCase with 2+ capitals.
_SYMBOL = re.compile(r"\b(?:[a-z]+_[a-z_]+|\w+\.\w+\(?\)?|[A-Z][a-z]+[A-Z]\w*)\b")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def in_scope(path: str) -> bool:
    return any(path.startswith(f"{SRC}{s}/") or path == f"{SRC}{s}.py" for s in SCOPES)


def main(repo: Path) -> None:
    for line in V1.read_text(encoding="utf-8").splitlines():
        if line.strip():
            print(line)
    indexed = set(git(repo, "ls-tree", "-r", "--name-only", INDEX_COMMIT, "--", SRC).split())
    for i, (sha, question) in enumerate(QUESTIONS.items(), 1):
        meta = git(repo, "show", "-s", "--format=%H|%ad|%s", "--date=short", sha).strip()
        full, date, title = meta.split("|", 2)
        files = git(repo, "show", "--name-only", "--format=", sha).split()
        gold = sorted(
            f for f in files
            if f.endswith(".py") and in_scope(f) and "/tests/" not in f and f in indexed
        )
        if not gold:
            print(f"skip {sha}: no gold file exists at the indexed commit", file=sys.stderr)
            continue
        pr = re.findall(r"\(#(\d+)\)", title)
        print(json.dumps({
            "id": f"v2-{i:03d}",
            "question": question,
            "gold_files": gold,
            "commit": full,
            "pr": int(pr[-1]) if pr else None,
            "date": date,
            "title": title,
            "mentions_symbol": bool(_SYMBOL.search(question)),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
