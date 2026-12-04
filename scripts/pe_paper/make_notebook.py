"""Write notebooks/colab_pe_judges.ipynb: the moderator-prompt study on a Colab GPU.

    python3 scripts/pe_paper/make_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Notebook helpers: run a shell command, release the GPU when done or on error, and drive Ollama.
HELPERS = r'''def sh(cmd):
    """Run a shell command in the repo, streaming its output; stop on failure.
    Stopping the cell stops the command too (it runs in its own process group)."""
    p = subprocess.Popen(cmd, shell=True, cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONPATH": str(REPO / "src")}, start_new_session=True)
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
    except BaseException:  # the stop button raises KeyboardInterrupt here
        os.killpg(p.pid, signal.SIGTERM)
        p.wait()
        print("\nstopped:", cmd, flush=True)
        raise
    if p.wait():
        raise RuntimeError(f"exit code {p.returncode}: {cmd}")




def release_gpu(reason):
    """Save progress to Drive. With DISCONNECT_WHEN_DONE, also wait until Drive has received it, then
    disconnect this runtime so it stops using compute units. Outputs stay visible."""
    if DISCONNECT_WHEN_DONE and "SYNC" in globals():
        SYNC.set()  # no autosave may start once Drive is unmounted; save_progress waits for one under way
    if "save_progress" in globals():
        n = save_progress()
        print(f"\nsaved to Drive ({n} file(s) copied just now)", flush=True)
    if not DISCONNECT_WHEN_DONE:
        return
    print(f"{reason}: waiting for Drive to finish uploading, then disconnecting the runtime so the GPU stops "
          "using compute units. The output above stays visible.", flush=True)
    try:
        from google.colab import drive
        drive.flush_and_unmount(timeout_ms=10 * 60 * 1000)  # Drive uploads in the background; wait for it
    except Exception as e:  # still disconnect: the autosaves before this one are already in Drive
        print(f"Drive did not confirm the last upload ({e}); earlier saves are in Drive", flush=True)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as e:  # never let the release itself fail a finished run
        print(f"could not disconnect automatically ({e}): use Runtime → Disconnect and delete runtime", flush=True)


def on_error(shell, etype, value, tb, tb_offset=None):
    """If a cell fails (not the stop button), show the error, then save progress and release the GPU."""
    shell.showtraceback((etype, value, tb), tb_offset=tb_offset)
    release_gpu("A cell failed")


'''

OLLAMA_HELPERS = r'''def ollama_api(path, payload=None, timeout=3600):
    """Call Ollama's HTTP API (clean JSON; the CLI prints terminal escape codes into notebooks)."""
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(f"http://localhost:11434{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def ollama_up():
    try:
        ollama_api("/api/version", timeout=2).read()
        return True
    except Exception:
        return False


def install_ollama():
    if subprocess.run("command -v ollama", shell=True, capture_output=True).returncode == 0:
        return
    print("installing Ollama (about 1.5 GB download, 1-2 minutes)...", flush=True)
    log = Path("/content/ollama_install.log")
    cmd = (f"(apt-get -qq update && apt-get -qq install -y zstd && curl -fsSL https://ollama.com/install.sh | sh)"
           f" > {log} 2>&1")
    if subprocess.run(cmd, shell=True).returncode:
        raise RuntimeError(f"Ollama install failed. Last lines of {log}:\n" + "".join(log.read_text().splitlines(True)[-15:]))
    v = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
    version = re.search(r"\d+\.\d+\.\d+", v.stdout + v.stderr)
    print("installed: Ollama", version.group(0) if version else "(version not reported)")


def pull(model):
    """Download a model, printing each stage once and large layers every 10%."""
    print(f"pulling {model}", flush=True)
    shown, step = set(), {}
    with ollama_api("/api/pull", {"model": model}) as resp:
        for line in resp:
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(f"pull failed: {msg['error']}")
            status, total, done = msg.get("status", ""), msg.get("total"), msg.get("completed")
            if total and total > 100_000_000:
                pct = int(100 * (done or 0) / total) // 10 * 10
                if pct > step.get(status, -1):
                    step[status] = pct
                    print(f"  {status[:20]}: {pct:3d}% of {total / 1e9:.1f} GB", flush=True)
            elif not status.startswith("pulling ") and status not in shown:
                shown.add(status)
                print(f"  {status}", flush=True)


def create_from_modelfile(name, modelfile):
    """Create a model variant from a Modelfile's FROM and PARAMETER lines."""
    base, params = None, {}
    for line in Path(modelfile).read_text().splitlines():
        parts = line.split()
        if parts[:1] == ["FROM"]:
            base = parts[1]
        elif parts[:1] == ["PARAMETER"]:
            params[parts[1]] = int(parts[2]) if parts[2].isdigit() else parts[2]
    msg = json.load(ollama_api("/api/create", {"model": name, "from": base, "parameters": params, "stream": False}))
    if msg.get("status") != "success":
        raise RuntimeError(f"create failed: {msg}")
    print(f"created {name} from {base} with {params}", flush=True)


'''

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n")})

md("""
# Moderator-prompt study on Colab

Re-judges the **logged round-1 panel transcripts** with six versions of the moderator prompt
(`prompts/pe1`, frozen), each differing from the original in one component. Only the moderator is
called: no panel is re-run, so this is a fraction of the first experiment's GPU time.

**Before the session:** on the Mac, `bash scripts/pe_paper/make_pe_bundle.sh` writes
`dist/pe-judges.zip`; upload it to Google Drive as `MyDrive/pramana-panel/pe-judges.zip`.

**In the session:** *Runtime → Change runtime type → A100*, set `MAX_MINUTES` below, then
*Runtime → Run all*. Any GPU works, but only a 40 GB+ GPU (A100) runs the 32B moderator; a T4
is about 2-4x slower and skips it. Phases run most important first; each reply is saved as it arrives, and the
state goes to `MyDrive/pramana-panel/state_pe/` every few minutes. When the time budget is used up
(or everything is done, or a cell fails) the notebook saves, then disconnects the runtime so the GPU
stops using compute units. Running it again later continues where it stopped.

**Afterwards:** download `MyDrive/pramana-panel/state_pe/cache/pe_judge_cache.sqlite` and put it in
the repo at `cache/pe_judge_cache.sqlite`.
""")
md("## 1. Settings")
code("""
DRIVE_DIR = "/content/drive/MyDrive/pramana-panel"
MAX_MINUTES = 180          # time budget for the model calls; 240 on an A100 also covers "expertise"
# Most important first. Done already (their replies are in the cache on Drive): llama-pramana, qwen-generic,
# llama-generic, qwen-pramana, qwen-rep and most of cross. A phase with nothing left is skipped without
# loading its model; add a finished phase back here only to re-check it.
PHASES = ["cross", "llama-resample", "big", "expertise"]
DISCONNECT_WHEN_DONE = True
SYNC_MINUTES = 4
import time
DEADLINE = time.time() + 60 * MAX_MINUTES + 10 * 60  # model setup time is not charged to the budget
print(f"budget {MAX_MINUTES} min of calls; phases {PHASES}")
""")
md("""
## 2. GPU and request slots
Each parallel request needs its own context memory at 8k tokens, so the slots depend on the model
and the GPU memory.
""")
code("""
import subprocess
gpu, mem_mib = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.strip().split("\\n")[0].split(", ")
mem_gb = int(mem_mib) / 1024
big = mem_gb > 60
if mem_gb > 35:    # A100 / H100
    SLOTS = {"llama": 16, "qwen": 12 if big else 8, "qwen32b": 8 if big else 4}
elif mem_gb > 20:  # L4
    SLOTS = {"llama": 8, "qwen": 4, "qwen32b": 0}
else:              # T4 (16 GB): qwen2.5:32b does not fit
    SLOTS = {"llama": 4, "qwen": 2, "qwen32b": 0}
FLASH_ATTENTION = "T4" not in gpu
print(f"{gpu}, {mem_gb:.0f} GB: slots {SLOTS}; flash attention {FLASH_ATTENTION}")
if SLOTS["qwen32b"] == 0 and "big" in PHASES:
    PHASES.remove("big")
    print("too little GPU memory for qwen2.5:32b: phase 'big' skipped")
""")
md("## 3. Unpack the bundle and install")
code("""
import json, os, re, signal, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
REPO = Path("/content/pramana-panel")
BUNDLE = Path(DRIVE_DIR) / "pe-judges.zip"
STATE = Path(DRIVE_DIR) / "state_pe"
assert BUNDLE.exists(), f"Upload the bundle first: {BUNDLE}"
with zipfile.ZipFile(BUNDLE) as z:
    z.extractall(REPO)
!"{sys.executable}" -m pip install -q -e "{REPO}"
sys.path.insert(0, str(REPO / "src"))
os.chdir(REPO)
PY = f'"{sys.executable}"'


""" + HELPERS + """
get_ipython().set_custom_exc((Exception,), on_error)
print("repo ready; pe1 prompts frozen:", (REPO / "prompts/pe1/FROZEN.json").exists())
""")
md("## 4. Restore progress and start autosave")
code("""
from pramana_panel import persist

KW = dict(cache_rel="cache/pe_judge_cache.sqlite", runs_rel="results/pe_paper/colab")
(REPO / "results/pe_paper/colab").mkdir(parents=True, exist_ok=True)
persist.restore(STATE, REPO, **KW)
print("cache restored from Drive:", (REPO / KW["cache_rel"]).exists())
if "SYNC" in globals():
    SYNC.set()
SYNC = persist.start_autosync(REPO, STATE, minutes=SYNC_MINUTES, **KW)


def save_progress():
    try:
        return persist.save(REPO, STATE, **KW)
    except Exception as e:
        print(f"[save] {type(e).__name__}: {e}; autosave will retry", flush=True)
        return 0
""")
md("""
## 5. Ollama
`serve(judge)` (re)starts Ollama with that model's slot count, downloads the model, creates the
8k-context variant from the repo's Modelfile (the same weights and window as the logged runs) and
checks that it sits entirely on the GPU.
""")
code("""
MODELS = {"llama": ("llama3.1:8b", "configs/ollama/llama3.1-8b-8k.Modelfile"),
          "qwen": ("qwen2.5:14b", "configs/ollama/qwen2.5-14b-8k.Modelfile"),
          "qwen32b": ("qwen2.5:32b", "configs/ollama/qwen2.5-32b-8k.Modelfile")}
SETTINGS_FILE = Path("/content/ollama_settings.json")


""" + OLLAMA_HELPERS + """
def serve(judge):
    name, modelfile = MODELS[judge]
    variant = name + "-8k"
    settings = {"OLLAMA_NUM_PARALLEL": str(SLOTS[judge]), "OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_MAX_LOADED_MODELS": "1",
                "OLLAMA_FLASH_ATTENTION": "1" if FLASH_ATTENTION else "0"}
    install_ollama()
    if ollama_up() and (not SETTINGS_FILE.exists() or json.loads(SETTINGS_FILE.read_text()) != settings):
        subprocess.run(["pkill", "-f", "ollama serve"])
        time.sleep(3)
    if not ollama_up():
        subprocess.Popen(["ollama", "serve"], env={**os.environ, **settings},
                         stdout=open("/content/ollama.log", "a"), stderr=subprocess.STDOUT)
        SETTINGS_FILE.write_text(json.dumps(settings))
        for _ in range(60):
            if ollama_up():
                break
            time.sleep(1)
        else:
            raise RuntimeError("Ollama did not start; see /content/ollama.log")
    pull(name)
    create_from_modelfile(variant, modelfile)
    ollama_api("/api/generate", {"model": variant, "prompt": "hi", "options": {"num_predict": 1}, "stream": False},
               timeout=1800).read()
    loaded = next((m for m in json.load(ollama_api("/api/ps"))["models"] if m["name"] == variant), None)
    if loaded is None:
        raise RuntimeError(f"{variant} did not load; see /content/ollama.log")
    share = loaded["size_vram"] / loaded["size"]
    print(f"{variant}: {loaded['size'] / 1e9:.1f} GB, {share:.0%} on GPU, {SLOTS[judge]} slots, "
          f"context {loaded.get('context_length', '?')}", flush=True)
    if share < 0.999:
        raise RuntimeError("Part of the model is on the CPU. Lower its entry in SLOTS (section 2) and re-run.")
""")
md("""
## 6. Run the phases
Each phase is a set of moderator calls; within a phase the items of all three datasets are
interleaved, so a phase stopped by the time budget still covers every dataset and variant equally.
Stopping this cell is safe: finished replies are in the cache.
""")
code("""
import gzip
JOBS = REPO / "results/pe_paper/judge_jobs.jsonl.gz"
plan = []  # (phase, judge) in the jobs file's order
for line in gzip.open(JOBS, "rt"):
    j = json.loads(line)
    if j["phase"] in PHASES and (j["phase"], j["judge"]) not in plan:
        plan.append((j["phase"], j["judge"]))
plan.sort(key=lambda pj: PHASES.index(pj[0]))
print("plan:", plan)
current = None
for phase, judge in plan:
    if time.time() > DEADLINE:
        print("time budget used up; stopping before", phase, judge)
        break
    left = subprocess.run([sys.executable, "scripts/pe_paper/run_judges.py", "--judge", judge, "--phase", phase,
                           "--count-missing"], capture_output=True, text=True, check=True).stdout.strip()
    print(f"{phase} / {judge}: {left}", flush=True)
    if left.startswith("MISSING 0 "):
        continue
    if judge != current:
        serve(judge)
        current = judge
    print(f"\\n=== {phase}: moderator {judge} ===", flush=True)
    sh(f"{PY} scripts/pe_paper/run_judges.py --judge {judge} --phase {phase} --concurrency {SLOTS[judge]} "
       f"--deadline {DEADLINE}")
    save_progress()
""")
md("## 7. Results so far")
code("""
sh(f"{PY} scripts/pe_paper/collect_judges.py --out results/pe_paper/colab/judge_results.jsonl")
""")
md("## 8. Final save, then release the GPU")
code("""
get_ipython().set_custom_exc((), None)
print(f"Cache and results are in {STATE}")
release_gpu("The run is finished")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks/colab_pe_judges.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out.relative_to(ROOT))
