"""Dispatch and chain training shards on GitHub Actions, never exceeding
MAX_ACTIVE concurrent runs of this repository (queued + waiting + pending +
requested + in_progress all count, whatever workflow they belong to).

State is kept in results/driver_state.json, so the driver can be stopped and
restarted at any time. Each run key is a chain of shards; a finished shard's
metrics artifact is copied into the run's result_dir; its run id becomes the
resume point for the next shard. Superseded checkpoint artifacts (two shards
back) are deleted to save storage.

Usage: python scripts/driver.py [--keys k1,k2] [--max-priority 1] [--targets cifar10-=40] [--deadline ISO] [--poll 240] [--once]
Selection: lowest priority first; within a priority, the run with the fewest
completed epochs first (so seeds/methods advance in lockstep).
"""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

REPO = "Frostbyrne/noprop-replication"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "results", "driver_state.json")
PLAN = os.path.join(ROOT, ".github", "plans", "runs.json")
MAX_ACTIVE = 2
MAX_FAILS = 3
ACTIVE = {"queued", "in_progress", "waiting", "pending", "requested"}


def log(*a):
    print(dt.datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def gh(*args, check=True):
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"runs": {}}


def save_state(s):
    tmp = STATE + ".tmp"
    json.dump(s, open(tmp, "w"), indent=1, sort_keys=True)
    os.replace(tmp, STATE)


def active_count():
    """All not-yet-completed runs of the repo (any workflow), newest 100."""
    out = json.loads(gh("api", f"repos/{REPO}/actions/runs?per_page=100", "--jq", "[.workflow_runs[] | .status]"))
    return sum(1 for s in out if s in ACTIVE)


def dispatch(key, epochs, resume):
    tag = uuid.uuid4().hex[:10]
    args = ["workflow", "run", "train.yml", "-R", REPO, "-f", f"run={key}", "-f", f"tag={tag}"]
    if epochs:
        args += ["-f", f"epochs={epochs}"]
    if resume:
        args += ["-f", f"resume_run_id={resume}"]
    gh(*args)
    for i in range(16):  # ~6 min; a dispatch that never shows its tag (e.g. startup_failure during an
        time.sleep(6 if i < 10 else 60)  # Actions outage) raises; a later re-dispatch supersedes it (concurrency group)
        try:
            runs = json.loads(gh("run", "list", "-R", REPO, "-w", "train.yml", "-L", "20", "--json", "databaseId,displayTitle"))
        except Exception as e:
            log("run lookup error (retrying):", str(e)[:200])
            continue
        for r in runs:
            if f"[{tag}]" in r["displayTitle"]:
                return r["databaseId"]
    raise RuntimeError(f"dispatched {key} (tag {tag}) but could not find its run id")


def collect(key, plan_run, rs, run_id):
    """Copy the metrics artifact of a finished shard into result_dir; return status.json dict."""
    tmp = tempfile.mkdtemp(prefix="noprop_art_")
    try:
        gh("run", "download", str(run_id), "-R", REPO, "-n", f"metrics-{key}", "-D", tmp)
        dst = os.path.join(ROOT, plan_run["result_dir"])
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(tmp):
            shutil.copy2(os.path.join(tmp, f), os.path.join(dst, f))
        return json.load(open(os.path.join(tmp, "status.json")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def delete_ckpt_artifacts(key, run_id):
    try:
        arts = json.loads(gh("api", f"repos/{REPO}/actions/runs/{run_id}/artifacts", "--jq", "[.artifacts[] | {id, name}]"))
        for a in arts:
            if a["name"] == f"ckpt-{key}":
                gh("api", "-X", "DELETE", f"repos/{REPO}/actions/artifacts/{a['id']}", check=False)
    except Exception as e:  # best effort
        log("artifact cleanup failed", key, run_id, e)


def refresh(state, plan):
    changed = False
    for key, rs in state["runs"].items():
        rid = rs.get("inflight")
        if not rid:
            continue
        info = json.loads(gh("run", "view", str(rid), "-R", REPO, "--json", "status,conclusion"))
        if info["status"] != "completed":
            continue
        changed = True
        rs["inflight"] = None
        if info["conclusion"] == "success":
            try:
                st = collect(key, plan["runs"][key], rs, rid)
            except Exception as e:
                log("collect failed", key, rid, e)
                rs["fails"] = rs.get("fails", 0) + 1
                rs.setdefault("failed_runs", []).append(rid)
                continue
            rs["shards"] = rs.get("shards", 0) + 1
            rs["epochs_done"] = st["epochs_done"]
            rs["done"] = st["done"] and st["epochs_done"] >= rs["target"]
            rs["last_rate"] = st.get("shard_block_steps_per_sec")
            prev = rs.get("prev_good")
            rs["prev_good"], rs["last_good"] = rs.get("last_good"), rid
            if prev:
                delete_ckpt_artifacts(key, prev)
            rs["fails"] = 0
            log(f"shard ok {key} run {rid}: epochs {st['epochs_done']}/{rs['target']} phase {st['phase']} "
                f"batch {st['batch']} rate {rs['last_rate']} block-steps/s")
        else:
            rs["fails"] = rs.get("fails", 0) + 1
            rs.setdefault("failed_runs", []).append(rid)
            log(f"shard FAILED {key} run {rid}: {info['conclusion']} (fails={rs['fails']})")
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="", help="restrict to these run keys")
    ap.add_argument("--max-priority", type=int, default=99)
    ap.add_argument("--epochs", type=int, default=0, help="override target epochs (else paper_epochs)")
    ap.add_argument("--targets", default="", help="per-key-prefix targets, e.g. cifar10-=40,mnist-=100 (first match wins)")
    ap.add_argument("--deadline", default="", help="ISO local time; no new dispatches after it")
    ap.add_argument("--poll", type=int, default=240)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(PLAN))
    state = load_state()
    keys = [k for k in a.keys.split(",") if k] or [k for k, r in plan["runs"].items() if r["priority"] <= a.max_priority]
    for k in keys:
        rs = state["runs"].setdefault(k, {"epochs_done": 0, "done": False, "inflight": None, "last_good": None})
        tgt = a.epochs or plan["runs"][k]["paper_epochs"]
        for item in filter(None, a.targets.split(",")):
            pre, ep = item.split("=")
            if k.startswith(pre):
                tgt = int(ep)
                break
        if rs.get("target") != tgt:
            rs["target"] = tgt
            rs["done"] = rs["epochs_done"] >= tgt
    save_state(state)
    deadline = dt.datetime.fromisoformat(a.deadline) if a.deadline else None
    while True:
        try:
            if step(a, state, plan, keys, deadline):
                break
        except Exception as e:  # API errors (rate limit is shared with other projects): back off, keep state
            log("ERROR (will retry):", str(e)[:300])
            wait_for_rate_limit()
        if a.once:
            break
        time.sleep(a.poll)


def wait_for_rate_limit():
    """Sleep until the core API quota has headroom (the rate_limit endpoint itself is free)."""
    while True:
        try:
            core = json.loads(gh("api", "rate_limit", "--jq", ".resources.core"))
        except Exception:
            time.sleep(300)
            continue
        if core["remaining"] > 200:
            return
        w = max(60, core["reset"] - time.time() + 30)
        log(f"rate limit: {core['remaining']} left, sleeping {w:.0f}s until reset")
        time.sleep(w)


def step(a, state, plan, keys, deadline):
    """One poll cycle. Returns True when the driver should exit."""
    if True:
        if refresh(state, plan):
            save_state(state)
        inflight = [k for k, r in state["runs"].items() if r.get("inflight")]
        past = deadline is not None and dt.datetime.now() >= deadline
        todo = [k for k in keys if not state["runs"][k]["done"] and not state["runs"][k].get("inflight")
                and state["runs"][k].get("fails", 0) < MAX_FAILS]
        todo.sort(key=lambda k: (plan["runs"][k]["priority"], state["runs"][k]["epochs_done"],
                                 state["runs"][k].get("shards", 0), keys.index(k)))
        paused = os.path.exists(os.path.join(ROOT, ".driver_pause"))  # touch to free a slot (e.g. before a push triggers Pages)
        if not past and todo and not paused:
            n = active_count()
            while n < MAX_ACTIVE and todo:
                k = todo.pop(0)
                rs = state["runs"][k]
                rid = dispatch(k, rs["target"], rs.get("last_good"))
                rs["inflight"] = rid
                save_state(state)
                log(f"dispatched {k} -> run {rid} (resume {rs.get('last_good')}, target {rs['target']}), active was {n}")
                n += 1
        if not paused and not inflight and not any(state["runs"][k].get("inflight") for k in keys) and (past or not todo):
            log("nothing in flight and nothing to dispatch; exiting")
            return True
        return False


if __name__ == "__main__":
    sys.exit(main())
