# Who Decides Matters

**Moderator Prompts Confound Role-Prompt Comparisons in Multi-Agent LLM Claim Verification**

Chhavi Pareek, Hitarth Mehra, Manonmani S. Dept of CSE, RV College of Engineering, Bangalore.
Prompt Engineering (CS375TGF). Paper: [`paper_pe/main.pdf`](paper_pe/main.pdf)

Large language models are increasingly used in teams: several copies of one model get different
roles, and a moderator, itself a prompted model, reads their answers and makes the final decision.
Studies of such teams ask which roles work best and treat the moderator as a neutral referee. This
repository asks whether it really is neutral. Because the team members first answer without seeing
one another, their logged answers let us swap the moderator for another decision maker, such as a
simple vote, without running any model again. We then re-run only the moderator with parts of its
prompt removed or reworded.

## Demo (Screen Recording)

https://github.com/user-attachments/assets/62330304-a0c7-4771-acda-1f27d3d4e0bd

## The system: the Pramāṇa Panel

A four-member panel checks whether a claim is backed by an evidence packet. Each member has its own
role prompt; code checks their citations; a moderator prompt decides a verdict or abstains.

```mermaid
flowchart LR
    A["Claim + evidence packet<br/>(snippets S1, S2, ...)"] --> M1["Member 1"] & M2["Member 2"] & M3["Member 3"] & M4["Member 4"]
    M1 & M2 & M3 & M4 --> C["Automatic checks<br/>(code: citations, grounds)"]
    C --> J["Moderator prompt<br/>decide or abstain"]
    J --> S{"Settled?"}
    S -- yes --> F["Final answer<br/>verdict, or insufficient"]
    S -- "no: next round, members see<br/>each other and the notes" --> M1 & M2 & M3 & M4
```

Round 1 is blind: every member answers alone. The panel stops when the members agree, when nobody
changes, or after three rounds. Four role-prompt families share one moderator prompt:

| Family | Members |
|---|---|
| Evidence-type roles (`pramana`) | each relies on one kind of grounds: observation, inference, analogy, testimony |
| Expert personas (`expertise`) | physician, agricultural scientist, hydrologist, research methodologist |
| Experts, told not to conform (`expertise-indep`) | the same experts, told not to change a verdict just because others disagree |
| No roles (`generic`) | four identical members |

## The study

```mermaid
flowchart TB
    L["Logged panel runs<br/>2 models x 4 role families x 260 claims"] --> R["Round-1 answers (blind):<br/>any decision rule or sub-panel can be replayed exactly"]
    R --> A["Replay decision rules<br/>moderator, vote, ceiling<br/><i>no model calls</i>"]
    R --> B["Compare role families<br/>under each rule<br/><i>no model calls</i>"]
    R --> C["Re-run only the moderator<br/>with six prompt variants<br/><i>16,234 calls</i>"]
    A --> Q1["RQ1: what does the<br/>moderator lose?"]
    B --> Q2["RQ2: does it change which<br/>roles look best?"]
    C --> Q3["RQ3: which part of its<br/>prompt matters?"]
```

Models: Qwen2.5-14B-Instruct and Llama-3.1-8B-Instruct (4-bit, Ollama, 8k context, temperature 0.7).
Claims: the first 100 test claims of SciFact and of AVeriTeC, and 60 Indian traditional-knowledge
claims (farming, water, health) with adjudicated human labels; Qwen test claims 101–170 are a
held-out replication. Gemma 4 31B (Google's API) also moderated four of the panels.

## Findings

- **RQ1.** At least one member was right on 80–90% of claims, but moderated panels reached only
  62–77% (Qwen) and 45–64% (Llama). A plain vote over the same first-round answers matched or beat
  the moderator in six of eight panels, by up to 13.5 points, with fewer calls. The moderator lost
  accuracy mostly by abstaining when the members agreed.
- **RQ2.** The moderator widened the gap between evidence-type roles and no roles by about 12 points
  in both models, in opposite directions, and this replicated on held-out claims. Under the vote the
  role families nearly converge.
- **RQ3.** No single rule of the moderator prompt explains the loss. A three-sentence moderator beat the
  full prompt in all six panels re-judged (significantly in three, by 8 to 21 points) and came within 2.3
  points of the vote or beat it; on Llama's expert panel it gained only 0.8. Naming the decisions in plain
  English raised abstention by 9 to 19 points.
- **A larger moderator.** With the three-sentence prompt, Gemma 4 31B beat the vote in all four panels it
  moderated (13.0 points pooled), but it did as well answering alone (82.7%), without the panel. With the full
  prompt it scored 7.2 points below its own single answer, and Llama's evidence-type roles trailed no roles by
  16.3 points under Llama's own moderator but led by 6.2 under Gemma's.

Recommendation: report a prompt-free vote beside every moderated result.

## Repository

| Path | What it is |
|---|---|
| `paper_pe/` | the paper (`main.tex`, `main.pdf`), its figures and tables, `make_figs.py` |
| `scripts/pe_paper/` | every analysis behind the paper, and the moderator re-run pipeline ([README](scripts/pe_paper/README.md)) |
| `results/pe_paper/` | the logged runs exported to `logs.json`, the analysis outputs, the moderator jobs and replies |
| `results/iks_labels/iks_gold_human.csv` | the adjudicated human labels of the 60 traditional-knowledge claims |
| `src/pramana_panel/` | the panel: LangGraph graph, conditions, model client with cache, data loaders, metrics |
| `prompts/v1/` | the panel's prompts, frozen by hash (`FROZEN.json`) before any test run |
| `prompts/pe1/` | the six moderator-prompt variants, made from `v1` by exact text edits, also frozen |
| `configs/` | model configs and the Ollama Modelfiles (8k context) |
| `data/processed/` | the claim sets as the code reads them, with fixed dev/test splits |
| `notebooks/colab_pe_judges.ipynb` | re-runs the moderator calls on a Colab GPU |
| `tests/` | unit tests (no model needed) |

Raw run folders and the model-reply caches are large and are not in the repository;
`results/pe_paper/logs.json` holds everything the analyses read.

## Setup

```bash
uv sync --extra dev                  # creates .venv with all dependencies
export PYTHONPATH=src                # see Troubleshooting
.venv/bin/python -m pytest -q        # unit tests, no model needed
```

## Reproduce the paper (no model calls)

```bash
# analyses of the logged runs: decision rules, McNemar and Holm, role-gap interaction, Shapley, replay checks
cd results/pe_paper
uv run --with numpy --with scipy --with scikit-learn python ../../scripts/pe_paper/analyze.py logs.json first100 > analysis_first100.txt
uv run --with numpy --with scipy --with scikit-learn python ../../scripts/pe_paper/analyze.py logs.json rep > analysis_rep.txt
uv run --with numpy --with scipy python ../../scripts/pe_paper/extra_stats.py logs.json first100 > stats_first100.txt
uv run --with numpy --with scipy python ../../scripts/pe_paper/extra_stats.py logs.json rep > stats_rep.txt
uv run --with numpy python ../../scripts/pe_paper/replay_checks.py > replay_checks.txt
cd ../..

# moderator-prompt ablation (Table III, Figure 4) from the collected replies
uv run --with numpy --with scipy --with matplotlib python scripts/pe_paper/analyze_judges.py

# Figure 3, then the PDF
uv run --with numpy --with matplotlib python paper_pe/make_figs.py
cd paper_pe && pdflatex main.tex && pdflatex main.tex
```

## Re-running model calls

**The moderator variants** (RQ3): `scripts/pe_paper/make_pe_bundle.sh` packs what Colab needs, and
`notebooks/colab_pe_judges.ipynb` sends the calls, resumably, to `cache/pe_judge_cache.sqlite`.
`collect_judges.py` then reads the replies back. Details in
[`scripts/pe_paper/README.md`](scripts/pe_paper/README.md).

**The panel itself**, with any OpenAI-compatible server. With [Ollama](https://ollama.com):

```bash
ollama pull qwen2.5:14b && ollama pull llama3.1:8b
ollama create qwen2.5:14b-8k -f configs/ollama/qwen2.5-14b-8k.Modelfile   # configs/default.toml
ollama create llama3.1:8b-8k -f configs/ollama/llama3.1-8b-8k.Modelfile   # configs/llama.toml

p() { .venv/bin/python -m pramana_panel "$@"; }
p conditions                                                         # lists the panel families and baselines
p run --items data/processed/scifact.jsonl --condition pramana --split test --limit 100
p eval runs/qwen2.5-14b-8k/scifact/pramana
```

Use the `-8k` variants: Ollama's default 4,096-token window is too small for a round-2 moderator
prompt, and Ollama silently drops the start of an over-long prompt. A test-split run refuses to start
if any prompt changed since it was frozen.

Smoke test without a model (random, schema-valid replies):

```bash
p run --config configs/fake.toml --items data/toy/toy.jsonl --condition pramana --split all --allow-unfrozen
```

## Troubleshooting

**`ModuleNotFoundError: No module named 'pramana_panel'`.** On macOS, Python 3.13+ skips `.pth` files
that carry the "hidden" flag, which iCloud syncing of `~/Documents` can set on the editable install.
Either `export PYTHONPATH=src`, or keep the environment outside iCloud:
`export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/pramana-panel" && uv sync --extra dev`.
