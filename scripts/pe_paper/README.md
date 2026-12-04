# Scripts: moderator prompts vs. a vote, on the logged panels

Round 1 of every panel is blind, so any decision rule and any sub-panel can be scored from the logged
replies with no model calls (checked: replaying the pramāṇa panel without one member gives the same
round-1 replies as the real minus-member runs on 400 of 400 claims). Run from the repo root.

## Results in the paper (no model calls)

```sh
# 1. export the logged runs to one JSON (needs the raw runs/, which are not in the repository; logs.json is)
PYTHONPATH=src .venv/bin/python scripts/pe_paper/export_logs.py "$PWD" results/pe_paper/logs.json

# 2. analyses: decision rules, McNemar, per dataset, Shapley, abstention, cost
cd results/pe_paper
uv run --with numpy --with scipy --with scikit-learn python ../../scripts/pe_paper/analyze.py logs.json first100 > analysis_first100.txt
uv run --with numpy --with scipy --with scikit-learn python ../../scripts/pe_paper/analyze.py logs.json rep > analysis_rep.txt
uv run --with numpy --with scipy python ../../scripts/pe_paper/extra_stats.py logs.json first100 > stats_first100.txt   # Holm, role-gap interaction
uv run --with numpy --with scipy python ../../scripts/pe_paper/extra_stats.py logs.json rep > stats_rep.txt
uv run --with numpy python ../../scripts/pe_paper/replay_checks.py > replay_checks.txt                                 # replay validity
cd ../..

# 3. Figure 3, then the PDF: see paper_pe/README.md
```

Claims: Qwen test claims 1–170 and Llama 1–100 of SciFact and AVeriTeC, plus the 60 traditional-knowledge
(IKS) claims with the human gold labels. `first100` = test claims 1–100 plus IKS (260 per model); `rep` = Qwen claims
101–170, SciFact and AVeriTeC (the held-out replication).

## Moderator-prompt ablation (Section V-C, Table III, Figure 4; ran on Colab GPUs)

Only the moderator is called again, on the logged round-1 transcripts, with six prompt variants.

| Step | Script |
|---|---|
| write the variants in `prompts/pe1/` from `prompts/v1` (frozen) | `make_judge_prompts.py` |
| render all 18,320 moderator calls; `--check-cache` confirms the rebuilt prompts match the original run's requests (180 of 180) | `build_judge_jobs.py` |
| write the Colab notebook / the upload bundle | `make_notebook.py`, `make_pe_bundle.sh` |
| on Colab: send the calls (resumable; replies go to `cache/pe_judge_cache.sqlite`) | `run_judges.py` |
| read the replies back from the cache, then the table, Figure 4 and statistics | `collect_judges.py`, `analyze_judges.py` |

```sh
PYTHONPATH=src .venv/bin/python scripts/pe_paper/collect_judges.py --out results/pe_paper/judge_results.jsonl
uv run --with numpy --with scipy --with matplotlib python scripts/pe_paper/analyze_judges.py   # judge_analysis.txt, table, Figure 4
```

Done (16,234 calls: 14,154 on Colab A100, L4 and T4 GPUs, 2,080 on Google's API): each model re-judging its own
evidence-type, expert and role-free panels (9,354), Qwen re-judging its held-out claims 101–170 (1,680), each
model judging the other's answers with FULL (1,040), two more samples of FULL and MINIMAL on Llama's
evidence-type and role-free panels (2,080), and Gemma 4 31B judging both models' evidence-type and role-free
panels with FULL and MINIMAL (2,080). Table III and Figure 4 average over the samples of a call. Not run: the
32B Qwen moderator (`big`, needs a 40 GB+ GPU). The Gemma command, with its spending stop (rupees, worst case):
`run_judges.py --judge gemma31b --phase gemma --max-inr 125` (needs `GEMINI_API_KEY` in the environment).
`run_gemma_alone.py` asks Gemma the same 260 claims without the members' answers (the frozen single-answer prompt).
