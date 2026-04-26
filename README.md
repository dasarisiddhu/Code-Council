# The Code Council

Three local coding models debate your request as peers. A separate judge model picks one winner, and the winning model writes the final answer.

## Current Architecture

```text
DeepSeek   -> peer proposal
Qwen       -> peer proposal
Devstral   -> peer proposal
              |
              v
          shared discussion
              |
              v
       Judge chooses one winner
              |
              v
   winner writes the final answer
```

This is a terminal-first project. There is no web UI.

## Current Default Models

| Role | Model | Purpose |
|------|-------|---------|
| Debater | `deepseek-coder-v2:16b` | Strong code reasoning and long-context code work |
| Debater | `qwen2.5-coder:14b` | Strong general code generation and repair |
| Debater | `devstral:24b` | Strong agentic software-engineering behavior |
| Judge | `qwen3:4b` | Lightweight reasoning judge that selects the winner |

Current lineup notes:
- The three debaters are **not** tied to fixed specialist roles anymore.
- They all use the same peer-style system prompt and compete on the same task.
- The judge does not write the final answer.
- The judge only selects the winner.
- The winning debater writes the final user-facing result.

## How It Works

### Round 1: Initial Proposals
Each model answers the user request independently with an implementation plan.

Round 1 is intentionally not supposed to produce the full final code. This keeps the debate faster and avoids the common failure mode where three large local models each begin writing a long program and hit the token limit before finishing.

### Round 2: Peer Discussion
Each model sees the other proposals and posts a short requirement audit in a shared discussion transcript.

The discussion format is:
- `Keep`: one useful idea that should survive
- `Fix`: one missing or broken requirement
- `Merge`: one specific improvement for the final answer

Models are told not to vote for themselves or praise a model generally. The goal is useful critique, not a popularity contest.

### Judge Decision
The judge model reads:
- the user request
- all three proposals
- the full discussion transcript

It then picks exactly one winner.

If the judge returns an empty, incomplete, or invalid decision, the app uses a lightweight fallback scorer over the usable proposals and prints that fallback reason visibly.

### Final Answer
The winning model gets:
- its own original proposal
- the other proposals
- the discussion transcript
- the judge notes

It then writes the single final answer shown to the user.

## Why This Changed

Earlier versions of this project used fixed specialties and a synthesizer model. The current version is intentionally different:

- Debaters are peers instead of hard-coded roles.
- The system does not force DeepSeek to be "logic", Qwen to be "quality", and Devstral to be "performance".
- The final answer is not a blended synthesis written by a separate model.
- Instead, the best-performing debater wins and writes the final output.

That matches the goal better: let the strongest model for that request take over.

## Terminal Experience

The terminal UI shows:
- streaming proposals in Round 1
- a live shared discussion window in Round 2
- the judge decision and winner
- the winner writing the final answer
- a final summary table

The UI also includes a Windows-safe ASCII fallback for terminals that are not using UTF-8.

## Failure Handling

If one model crashes or returns an Ollama 500 error during Round 1:
- The error is shown directly in the terminal.
- That model is marked as failed instead of `OK`.
- The failed model is skipped during the discussion round.
- The judge can only choose from models that produced usable proposals.
- If only one model produced a usable proposal, that model wins automatically.
- If all models fail, the app stops the debate gracefully and prints Ollama recovery steps.

This prevents the council from repeatedly calling a crashed model and getting stuck.

If a model returns an incomplete answer, such as an unclosed code block, the app marks that response as incomplete so the judge can penalize it instead of treating a half-answer as complete.

## Quick Start

### 1. Install dependencies

```powershell
pip install -r requirements.txt
```

### 2. Start Ollama

```powershell
ollama serve
```

### 3. Pull the current models

```powershell
ollama pull deepseek-coder-v2:16b
ollama pull qwen2.5-coder:14b
ollama pull devstral:24b
ollama pull qwen3:4b
```

### 4. Check model availability

```powershell
python council.py --check
```

`--check` verifies all three debaters plus the judge.

### 5. Run the council

Interactive mode:

```powershell
python council.py
```

Single prompt:

```powershell
python council.py --prompt "Build a Python binary search tree with insert and search"
```

Read prompt from file:

```powershell
python council.py --file task.txt
```

Auto-save outputs:

```powershell
python council.py --save
```

## Commands Inside Interactive Mode

- `exit` or `quit`: leave the app
- `save`: toggle auto-save on and off

## Saved Outputs

When saving is enabled, the app writes files to `outputs/`:

- Markdown file with:
  - the user request
  - the judge decision
  - the winner
  - the final answer
  - the full proposal and discussion transcript
- JSON file with structured result data

## Important Files

### `council.py`
CLI entry point. Runs the interactive loop, single-prompt mode, save mode, and model checks.

### `core/config.py`
Central configuration for:
- debater models
- judge model
- peer prompt
- judge prompt
- generation settings

### `core/agent.py`
Ollama chat wrapper with:
- streaming support
- per-agent history
- Ollama HTTP error details
- per-round generation settings
- repetition guardrails
- blocking and streaming chat calls

### `core/debate.py`
Debate engine. Handles:
- proposal round
- discussion round
- skipped turns for failed models
- judge selection
- winner-authored final answer

### `ui/terminal.py`
Rich terminal UI for:
- banner
- streaming output
- live discussion panel
- judge decision panel
- summary table

### `finetune/finetune.py`
Legacy QLoRA fine-tuning script.

Important note:
- This script still targets older base names like `deepseek`, `qwen`, and `codellama`.
- It has **not** been updated yet to match the current live council lineup of `deepseek-coder-v2`, `qwen2.5-coder:14b`, `devstral:24b`, and `qwen3:4b`.

## Judge Prompt

The current judge prompt is designed to be brief, strict, and decisive.

It prioritizes:
- correctness
- groundedness
- completeness
- code quality
- usefulness

It penalizes:
- hallucinated APIs
- broken logic
- vague pseudo-code
- padding
- unjustified claims

It always returns exactly one winner.

## Configuration Tips

If you want to change the lineup, edit `core/config.py`.

Most useful knobs:
- `AGENTS`: the three debaters
- `JUDGE_MODEL`: the judge model
- `PEER_SYSTEM_PROMPT`: common prompt for all debaters
- `JUDGE_PROMPT`: winner-selection prompt
- `DRAFT_GENERATION`
- `DISCUSSION_GENERATION`
- `JUDGE_GENERATION`
- `SYNTHESIS_GENERATION`

## Current Default Pull Commands

```powershell
ollama pull deepseek-coder-v2:16b
ollama pull qwen2.5-coder:14b
ollama pull devstral:24b
ollama pull qwen3:4b
```

## Current Default Philosophy

- Use stronger local models instead of tiny placeholders.
- Let the three debaters compete as peers.
- Let a separate judge pick the winner.
- Let the winning model write the final answer.
- Keep everything in the terminal.

## Troubleshooting

If the app says it cannot connect to Ollama:

```powershell
ollama serve
```

If `--check` reports missing models, pull them with the commands above.

If you see this error:

```text
llama runner process has terminated: %!w(<nil>)
```

that means Ollama's local model runner crashed. The Python app did not cause the crash; it came from Ollama while loading or running the model. Common causes are RAM/VRAM pressure, a corrupted or incomplete model pull, or an Ollama runner issue.

Try this cleanup sequence:

```powershell
ollama ps
ollama stop deepseek-coder-v2:16b
ollama stop qwen2.5-coder:14b
ollama stop devstral:24b
ollama stop qwen3:4b
```

Then restart Ollama:

```powershell
ollama serve
```

If the same model keeps crashing, re-pull that model:

```powershell
ollama pull qwen2.5-coder:14b
```

If it still crashes after re-pulling, use a smaller replacement temporarily, such as:

```powershell
ollama pull qwen2.5-coder:7b
```

Then update `core/config.py` for that one model.

If your terminal renders odd symbols on Windows, the app will fall back to ASCII automatically.

## Notes

- Runs locally through Ollama.
- No web frontend required.
- No API keys required for the local council flow.
