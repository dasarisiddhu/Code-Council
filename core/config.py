"""
Configuration for The Code Council.

Three peer coding models draft and discuss a request. A separate judge model
selects the strongest debater, and that winner writes the final answer.
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class AgentConfig:
    name: str
    model: str
    role: str
    color: str
    emoji: str
    system_prompt: str


PEER_SYSTEM_PROMPT = """You are a peer coding model in The Code Council.

Your job is to produce useful, grounded software-engineering work for the
user's request. Be direct, practical, and careful about requirements.

Rules:
- Do not invent APIs, files, or project details you have not been given.
- Prefer complete, runnable code when code is requested.
- Keep explanations concise and focused on implementation choices.
- In discussion rounds, critique the work rather than the author.
- Do not vote for yourself or lobby for yourself.
"""


AGENTS: List[AgentConfig] = [
    AgentConfig(
        name="DeepSeek",
        model="deepseek-coder-v2:16b",
        role="Peer coding model with strong code reasoning and long-context work",
        color="cyan",
        emoji="DS",
        system_prompt=PEER_SYSTEM_PROMPT,
    ),
    AgentConfig(
        name="Qwen",
        model="qwen2.5-coder:14b",
        role="Peer coding model with strong generation, repair, and code quality",
        color="green",
        emoji="QW",
        system_prompt=PEER_SYSTEM_PROMPT,
    ),
    AgentConfig(
        name="Devstral",
        model="devstral:24b",
        role="Peer coding model with strong agentic software-engineering behavior",
        color="yellow",
        emoji="DV",
        system_prompt=PEER_SYSTEM_PROMPT,
    ),
]


JUDGE_MODEL = "qwen3:4b"

JUDGE_PROMPT = """You are the Code Council judge.

Read the user's request, the three initial proposals, and the council
discussion transcript. Pick exactly one eligible winner.

Prioritize:
- correctness
- groundedness
- completeness
- code quality
- usefulness to the user

Penalize:
- hallucinated APIs or project details
- broken logic
- vague pseudocode when runnable code was requested
- padding
- incomplete or truncated answers

Return exactly this format:
Winner: <DeepSeek|Qwen|Devstral>
Why:
- <specific reason>
- <specific reason>
Concerns:
- <specific caveat, or "None">
"""


INITIAL_RESPONSE_TEMPLATE = """User request:
{user_request}

You are {agent_name}. Your role for this round: {agent_role}.

Write an initial proposal for solving the request. Focus on the concrete
implementation approach and any important edge cases. Do not write a long final
answer yet; this round is for a useful draft plan or compact solution sketch.
"""


DISCUSSION_PROMPT_TEMPLATE = """User request:
{user_request}

Your initial proposal:
{own_proposal}

Other proposals:
{other_proposals}

Discussion so far:
{discussion_so_far}

Post one short council discussion turn in exactly this format:
Keep: <one useful idea that should survive>
Fix: <one missing or broken requirement>
Merge: <one specific improvement for the final answer>
"""


FINAL_RESPONSE_TEMPLATE = """User request:
{user_request}

Your winning proposal:
{own_proposal}

Other proposals:
{other_proposals}

Council discussion:
{discussion_text}

Judge notes:
{judge_notes}

You were selected as the winner. Write the single best final answer for the
user. Make it complete, directly usable, and avoid prefacing it with judge or
council commentary.
"""


DRAFT_GENERATION: Dict[str, object] = {
    "temperature": 0.25,
    "top_p": 0.9,
    "num_ctx": 8192,
    "num_predict": 900,
    "repeat_penalty": 1.15,
    "repeat_last_n": 256,
}

DISCUSSION_GENERATION: Dict[str, object] = {
    "temperature": 0.2,
    "top_p": 0.9,
    "num_ctx": 8192,
    "num_predict": 350,
    "repeat_penalty": 1.15,
    "repeat_last_n": 256,
}

JUDGE_GENERATION: Dict[str, object] = {
    "temperature": 0.0,
    "top_p": 0.8,
    "num_ctx": 8192,
    "num_predict": 300,
    "repeat_penalty": 1.1,
    "repeat_last_n": 128,
}

SYNTHESIS_GENERATION: Dict[str, object] = {
    "temperature": 0.2,
    "top_p": 0.9,
    "num_ctx": 12288,
    "num_predict": 1800,
    "repeat_penalty": 1.12,
    "repeat_last_n": 256,
}


OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT = 300
REQUEST_TIMEOUT = 120
