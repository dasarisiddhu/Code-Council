"""
Debate engine for The Code Council.

Workflow:
1. Each model writes an initial proposal.
2. Each model joins a visible discussion turn after seeing the others.
3. A judge selects the winner.
4. The winning model writes the final answer.
"""
import re
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from core.agent import Agent
from core.config import (
    AGENTS,
    DISCUSSION_GENERATION,
    DISCUSSION_PROMPT_TEMPLATE,
    DRAFT_GENERATION,
    FINAL_RESPONSE_TEMPLATE,
    INITIAL_RESPONSE_TEMPLATE,
    JUDGE_GENERATION,
    JUDGE_MODEL,
    JUDGE_PROMPT,
    SYNTHESIS_GENERATION,
)


@dataclass
class AgentResponse:
    agent_name: str
    agent_color: str
    agent_emoji: str
    round: int
    content: str
    duration_s: float


@dataclass
class DebateResult:
    user_request: str
    proposal_responses: List[AgentResponse]
    discussion_responses: List[AgentResponse]
    winner_name: str
    winner_model: str
    winner_reason: str
    final_synthesis: str
    total_duration_s: float


class CouncilDebate:
    """
    Runs the full debate pipeline.

    The on_event callback receives dictionaries with event types such as:
    - start_agent
    - token
    - end_agent
    - winner_selected
    - synthesis_start
    - done
    """

    def __init__(self, on_event: Optional[Callable] = None):
        self.agents = [Agent(cfg) for cfg in AGENTS]
        self.on_event = on_event or (lambda event: None)

        from core.config import AgentConfig

        judge_cfg = AgentConfig(
            name="Judge",
            model=JUDGE_MODEL,
            role="Select the strongest debater",
            color="magenta",
            emoji="⚖",
            system_prompt=JUDGE_PROMPT,
        )
        self.judge = Agent(judge_cfg)

    def run(self, user_request: str) -> DebateResult:
        """Run the full debate and return a DebateResult."""
        started_at = time.perf_counter()

        for agent in self.agents:
            agent.reset()
        self.judge.reset()

        proposals: List[AgentResponse] = []
        for agent in self.agents:
            prompt = INITIAL_RESPONSE_TEMPLATE.format(
                user_request=user_request,
                agent_name=agent.name,
                agent_role=agent.cfg.role,
            )
            proposals.append(
                self._run_agent_turn(
                    agent=agent,
                    prompt=prompt,
                    round_number=1,
                    message="Drafting proposal...",
                    generation=DRAFT_GENERATION,
                )
            )

        eligible_agents = self._eligible_agents(proposals)

        discussion: List[AgentResponse] = []
        if not eligible_agents:
            for agent in self.agents:
                discussion.append(
                    self._skip_agent_turn(
                        agent=agent,
                        round_number=2,
                        reason="all Round 1 model calls failed.",
                    )
                )

            final_text = self._build_all_failed_message(proposals)
            result = DebateResult(
                user_request=user_request,
                proposal_responses=proposals,
                discussion_responses=discussion,
                winner_name="No winner",
                winner_model="All model calls failed",
                winner_reason="No model produced a usable Round 1 proposal.",
                final_synthesis=final_text,
                total_duration_s=time.perf_counter() - started_at,
            )
            self._emit(
                {
                    "type": "notice",
                    "title": "No Usable Model Response",
                    "message": final_text,
                    "style": "yellow",
                }
            )
            self._emit({"type": "done", "result": result})
            return result

        for index, agent in enumerate(self.agents):
            if not self._is_usable_response(proposals[index]):
                discussion.append(
                    self._skip_agent_turn(
                        agent=agent,
                        round_number=2,
                        reason="this model failed during Round 1.",
                    )
                )
                continue

            prompt = DISCUSSION_PROMPT_TEMPLATE.format(
                user_request=user_request,
                own_proposal=proposals[index].content.strip(),
                other_proposals=self._format_other_proposals(proposals, index),
                discussion_so_far=self._format_discussion_transcript(discussion),
            )
            discussion.append(
                self._run_agent_turn(
                    agent=agent,
                    prompt=prompt,
                    round_number=2,
                    message="Discussing with council...",
                    generation=DISCUSSION_GENERATION,
                )
            )

        judge_notes = self._run_judge(
            user_request,
            proposals,
            discussion,
            eligible_agents,
        )
        winner_agent = self._select_winner(judge_notes, eligible_agents)

        self._emit(
            {
                "type": "winner_selected",
                "winner": winner_agent.cfg,
                "winner_reason": judge_notes,
            }
        )
        self._emit({"type": "synthesis_start", "winner": winner_agent.cfg})

        final_response = self._run_agent_turn(
            agent=winner_agent,
            prompt=self._build_final_input(
                user_request=user_request,
                winner_agent=winner_agent,
                proposals=proposals,
                discussion=discussion,
                judge_notes=judge_notes,
            ),
            round_number=3,
            message="Writing final answer...",
            generation=SYNTHESIS_GENERATION,
        )

        result = DebateResult(
            user_request=user_request,
            proposal_responses=proposals,
            discussion_responses=discussion,
            winner_name=winner_agent.name,
            winner_model=winner_agent.model,
            winner_reason=judge_notes,
            final_synthesis=self._clean_output(final_response.content),
            total_duration_s=time.perf_counter() - started_at,
        )
        self._emit({"type": "done", "result": result})
        return result

    def _run_agent_turn(
        self,
        agent: Agent,
        prompt: str,
        round_number: int,
        message: str,
        generation,
    ) -> AgentResponse:
        self._emit(
            {
                "type": "start_agent",
                "agent": agent.cfg,
                "round": round_number,
                "message": message,
            }
        )

        started_at = time.perf_counter()
        chunks: List[str] = []

        try:
            for chunk in agent.chat(prompt, stream=True, generation=generation):
                chunks.append(chunk)
                self._emit(
                    {
                        "type": "token",
                        "agent": agent.cfg,
                        "round": round_number,
                        "token": chunk,
                    }
                )
        except Exception as error:
            error_msg = f"[Error: {error}]"
            chunks.append(error_msg)
            self._emit(
                {
                    "type": "token",
                    "agent": agent.cfg,
                    "round": round_number,
                    "token": error_msg,
                }
            )

        response = AgentResponse(
            agent_name=agent.name,
            agent_color=agent.cfg.color,
            agent_emoji=agent.cfg.emoji,
            round=round_number,
            content="".join(chunks),
            duration_s=time.perf_counter() - started_at,
        )
        self._emit(
            {
                "type": "end_agent",
                "agent": agent.cfg,
                "round": round_number,
                "response": response,
            }
        )
        return response

    def _skip_agent_turn(
        self,
        agent: Agent,
        round_number: int,
        reason: str,
    ) -> AgentResponse:
        message = f"[Skipped: {reason}]"
        self._emit(
            {
                "type": "start_agent",
                "agent": agent.cfg,
                "round": round_number,
                "message": "Skipping failed model...",
            }
        )
        self._emit(
            {
                "type": "token",
                "agent": agent.cfg,
                "round": round_number,
                "token": message,
            }
        )
        response = AgentResponse(
            agent_name=agent.name,
            agent_color=agent.cfg.color,
            agent_emoji=agent.cfg.emoji,
            round=round_number,
            content=message,
            duration_s=0.0,
        )
        self._emit(
            {
                "type": "end_agent",
                "agent": agent.cfg,
                "round": round_number,
                "response": response,
            }
        )
        return response

    def _run_judge(
        self,
        user_request: str,
        proposals: List[AgentResponse],
        discussion: List[AgentResponse],
        eligible_agents: List[Agent],
    ) -> str:
        if len(eligible_agents) == 1:
            winner = eligible_agents[0]
            return (
                f"Winner: {winner.name}\n"
                "Why:\n"
                "- This was the only model that produced a usable Round 1 proposal.\n"
                "- Failed model calls are ineligible to write the final answer."
            )

        prompt = self._build_judge_input(
            user_request,
            proposals,
            discussion,
            eligible_agents,
        )
        try:
            judge_notes = self.judge.chat(
                prompt,
                stream=False,
                generation=JUDGE_GENERATION,
            ).strip()
            if self._judge_notes_are_valid(judge_notes, eligible_agents):
                return judge_notes

            fallback = self._heuristic_winner(proposals, eligible_agents)
            return self._fallback_judge_notes(
                winner=fallback,
                reason="Judge returned an empty, incomplete, or invalid decision.",
            )
        except Exception as error:
            fallback = self._heuristic_winner(proposals, eligible_agents)
            return self._fallback_judge_notes(
                winner=fallback,
                reason=f"Judge error: {error}",
            )

    def _build_judge_input(
        self,
        user_request: str,
        proposals: List[AgentResponse],
        discussion: List[AgentResponse],
        eligible_agents: List[Agent],
    ) -> str:
        proposal_text = "\n\n".join(
            f"## {response.agent_name} proposal ({self._response_status(response)})\n"
            f"{response.content.strip()}"
            for response in proposals
        )
        discussion_text = "\n\n".join(
            f"## {response.agent_name} discussion turn ({self._response_status(response)})\n"
            f"{response.content.strip()}"
            for response in discussion
        )
        agent_names = ", ".join(agent.name for agent in eligible_agents)

        return (
            f"Eligible winners: {agent_names}\n"
            "Do not choose agents whose proposal is marked failed.\n\n"
            f"User request:\n{user_request}\n\n"
            "Initial council proposals:\n"
            f"{proposal_text}\n\n"
            "Council discussion transcript:\n"
            f"{discussion_text}\n"
        )

    def _judge_notes_are_valid(
        self,
        judge_notes: str,
        eligible_agents: List[Agent],
    ) -> bool:
        if not judge_notes.strip():
            return False

        match = re.search(r"Winner:\s*([A-Za-z0-9_-]+)", judge_notes, re.IGNORECASE)
        if not match:
            return False

        winner_name = match.group(1).strip().lower()
        if not any(agent.name.lower() == winner_name for agent in eligible_agents):
            return False

        has_reason_section = re.search(r"Why:\s*", judge_notes, re.IGNORECASE)
        has_bullet_reason = re.search(r"(?m)^\s*-\s+\S+", judge_notes)
        return bool(has_reason_section and has_bullet_reason)

    def _fallback_judge_notes(self, winner: Agent, reason: str) -> str:
        return (
            f"Winner: {winner.name}\n"
            "Why:\n"
            f"- {reason}\n"
            "- A lightweight proposal-quality fallback selected the strongest usable candidate.\n"
            "Concerns:\n"
            "- Treat this as a fallback decision; review the final answer carefully."
        )

    def _heuristic_winner(
        self,
        proposals: List[AgentResponse],
        eligible_agents: List[Agent],
    ) -> Agent:
        responses_by_name = {response.agent_name: response for response in proposals}

        def score(agent: Agent) -> int:
            response = responses_by_name[agent.name]
            content = response.content.lower()
            total = min(len(content) // 250, 8)

            required_terms = (
                "account",
                "pin",
                "deposit",
                "withdraw",
                "transfer",
                "admin",
                "total",
                "average",
                "balance",
                "menu",
                "insufficient",
                "positive",
            )
            total += sum(2 for term in required_terms if term in content)

            if "guardrail" in content or "token limit" in content:
                total -= 8
            if self._has_unclosed_code_fence(content):
                total -= 6
            if content.strip().lower().startswith("[error:"):
                total -= 100
            return total

        return max(eligible_agents, key=score)

    def _select_winner(self, judge_notes: str, eligible_agents: List[Agent]) -> Agent:
        match = re.search(r"Winner:\s*([A-Za-z0-9_-]+)", judge_notes, re.IGNORECASE)
        if match:
            winner_name = match.group(1).strip()
            for agent in eligible_agents:
                if agent.name.lower() == winner_name.lower():
                    return agent

        lowered = judge_notes.lower()
        for agent in eligible_agents:
            if agent.name.lower() in lowered:
                return agent

        return eligible_agents[0]

    def _build_final_input(
        self,
        user_request: str,
        winner_agent: Agent,
        proposals: List[AgentResponse],
        discussion: List[AgentResponse],
        judge_notes: str,
    ) -> str:
        own_proposal = next(
            response.content.strip()
            for response in proposals
            if response.agent_name == winner_agent.name
        )
        other_proposals = "\n\n".join(
            f"{response.agent_name} proposal ({self._response_status(response)}):\n"
            f"{response.content.strip()}"
            for response in proposals
            if response.agent_name != winner_agent.name
        )
        discussion_text = "\n\n".join(
            f"{response.agent_name} ({self._response_status(response)}):\n"
            f"{response.content.strip()}"
            for response in discussion
        )

        return FINAL_RESPONSE_TEMPLATE.format(
            user_request=user_request,
            own_proposal=own_proposal,
            other_proposals=other_proposals,
            discussion_text=discussion_text,
            judge_notes=judge_notes.strip(),
        )

    def _format_other_proposals(
        self,
        proposals: List[AgentResponse],
        current_index: int,
    ) -> str:
        blocks = []
        for index, response in enumerate(proposals):
            if index == current_index:
                continue
            blocks.append(
                f"{response.agent_name} proposal ({self._response_status(response)}):\n"
                f"{response.content.strip()}"
            )
        return "\n\n".join(blocks)

    def _format_discussion_transcript(
        self,
        discussion: List[AgentResponse],
    ) -> str:
        if not discussion:
            return "No discussion yet."

        return "\n\n".join(
            f"{response.agent_name} ({self._response_status(response)}):\n"
            f"{response.content.strip()}"
            for response in discussion
        )

    def _eligible_agents(self, proposals: List[AgentResponse]) -> List[Agent]:
        return [
            agent
            for agent, response in zip(self.agents, proposals)
            if self._is_usable_response(response)
        ]

    @staticmethod
    def _is_usable_response(response: AgentResponse) -> bool:
        content = response.content.strip()
        return bool(content) and not content.lower().startswith("[error:")

    def _response_status(self, response: AgentResponse) -> str:
        if response.content.strip().lower().startswith("[skipped:"):
            return "skipped"
        if "council guardrail" in response.content.lower():
            return "truncated"
        if self._has_unclosed_code_fence(response.content):
            return "incomplete"
        if self._is_usable_response(response):
            return "usable"
        return "failed"

    @staticmethod
    def _has_unclosed_code_fence(text: str) -> bool:
        return text.count("```") % 2 == 1

    def _build_all_failed_message(self, proposals: List[AgentResponse]) -> str:
        failures = "\n".join(
            f"- {response.agent_name}: {response.content.strip()}"
            for response in proposals
        )
        return (
            "All three model calls failed before the council could form a usable answer.\n\n"
            "This points to an Ollama runtime/model-loading problem rather than a Python "
            "debate bug. Unload the models, restart Ollama, then try again:\n\n"
            "```powershell\n"
            "ollama ps\n"
            "ollama stop deepseek-coder-v2:16b\n"
            "ollama stop qwen2.5-coder:14b\n"
            "ollama stop devstral:24b\n"
            "ollama stop qwen3:4b\n"
            "ollama serve\n"
            "python council.py --check\n"
            "python council.py\n"
            "```\n\n"
            "Model failures:\n"
            f"{failures}"
        )

    def _clean_output(self, text: str) -> str:
        cleaned = text.lstrip()
        patterns = [
            r"^#{1,6}\s*(?:final\s+answer(?:\s+for\s+user\s+request)?|solution)\s*:?\s*",
            r"^\*\*+\s*",
            r"^(?:the\s+single\s+best\s+final\s+answer\s+is|the\s+best\s+final\s+answer\s+is|here\s+is\s+the\s+final\s+answer|final\s+answer)\s*:?\s*",
            r"^\*\*+\s*",
        ]

        for pattern in patterns:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

        return cleaned.lstrip()

    def _emit(self, event: dict):
        try:
            self.on_event(event)
        except Exception:
            pass
