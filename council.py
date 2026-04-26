"""
The Code Council terminal entry point.

Usage:
    python council.py
    python council.py --prompt "..."
    python council.py --file task.txt
    python council.py --save
    python council.py --check
"""
import argparse
import datetime
import json
import os
import sys

from rich.panel import Panel


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config import AGENTS, AgentConfig, JUDGE_MODEL, JUDGE_PROMPT
from core.agent import Agent
from core.debate import CouncilDebate, DebateResult
from ui.terminal import (
    DiscussionWindow,
    check_ollama_status,
    console,
    get_user_input,
    print_agent_end,
    print_agent_start,
    print_banner,
    print_discussion_start,
    print_error,
    print_final_summary,
    print_round_header,
    print_synthesis_start,
    print_synthesis_token,
    print_token,
    print_winner_selection,
)


def build_status_agents():
    agents = [Agent(cfg) for cfg in AGENTS]
    judge_cfg = AgentConfig(
        name="Judge",
        model=JUDGE_MODEL,
        role="Judge",
        color="magenta",
        emoji="⚖",
        system_prompt=JUDGE_PROMPT,
    )
    agents.append(Agent(judge_cfg))
    return agents


class DebateEventHandler:
    """Receive events from CouncilDebate and drive the terminal UI."""

    def __init__(self):
        self._current_round = 0
        self._discussion_window = DiscussionWindow()

    def __call__(self, event: dict):
        event_type = event.get("type")

        if event_type == "start_agent":
            agent = event["agent"]
            round_number = event["round"]

            if round_number != self._current_round:
                self._current_round = round_number
                titles = {
                    1: "Initial Proposals",
                    2: "Council Discussion",
                    3: "Winner Final Answer",
                }
                print_round_header(round_number, titles.get(round_number, ""))
                if round_number == 2:
                    print_discussion_start()
                    self._discussion_window.start()

            if round_number == 1:
                print_agent_start(agent.name, agent.color, agent.emoji, round_number)
            elif round_number == 2:
                self._discussion_window.begin_turn(
                    agent_name=agent.name,
                    color=agent.color,
                    emoji=agent.emoji,
                )

        elif event_type == "token":
            agent = event["agent"]
            round_number = event["round"]

            if round_number == 1:
                print_token(event["token"], agent.color)
            elif round_number == 2:
                self._discussion_window.append(event["token"])
            elif round_number == 3:
                print_synthesis_token(event["token"])

        elif event_type == "end_agent":
            response = event["response"]
            if response.round == 1:
                content = response.content.strip().lower()
                status = "OK"
                if content.startswith("[error:"):
                    status = "FAILED"
                elif content.startswith("[skipped:"):
                    status = "SKIPPED"
                print_agent_end(
                    response.agent_name,
                    response.agent_color,
                    response.duration_s,
                    status=status,
                )
            elif response.round == 2:
                self._discussion_window.finish_turn(response)

        elif event_type == "synthesis_start":
            self._discussion_window.stop()
            self._current_round = 3
            print_round_header(3, "Winner Final Answer")
            print_synthesis_start(event["winner"].name)

        elif event_type == "winner_selected":
            self._discussion_window.stop()
            winner = event["winner"]
            print_winner_selection(
                agent_name=winner.name,
                model=winner.model,
                reason=event["winner_reason"],
                color=winner.color,
                emoji=winner.emoji,
            )

        elif event_type == "done":
            self._discussion_window.stop()
            print_final_summary(event["result"])

        elif event_type == "notice":
            self._discussion_window.stop()
            console.print()
            console.print(
                Panel(
                    event.get("message", ""),
                    title=f"[bold white]{event.get('title', 'Notice')}[/bold white]",
                    border_style=event.get("style", "yellow"),
                )
            )


def save_result(result: DebateResult, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(output_dir, f"council_{timestamp}")

    markdown_path = f"{base}_synthesis.md"
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write("# Council Result\n\n")
        handle.write(f"**Request:** {result.user_request}\n\n")
        handle.write(f"**Winner:** {result.winner_name} ({result.winner_model})\n\n")
        handle.write("## Judge Decision\n\n")
        handle.write(f"{result.winner_reason}\n\n")
        handle.write("## Final Answer\n\n")
        handle.write(f"{result.final_synthesis}\n\n")
        handle.write("## Initial Proposals\n\n")
        for response in result.proposal_responses:
            handle.write(f"### {response.agent_name}\n\n{response.content}\n\n")
        handle.write("## Council Discussion\n\n")
        for response in result.discussion_responses:
            handle.write(f"### {response.agent_name}\n\n{response.content}\n\n")

    json_path = f"{base}_full.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "request": result.user_request,
                "synthesis": result.final_synthesis,
                "winner_name": result.winner_name,
                "winner_model": result.winner_model,
                "winner_reason": result.winner_reason,
                "proposals": [response.__dict__ for response in result.proposal_responses],
                "discussion": [
                    response.__dict__ for response in result.discussion_responses
                ],
                "total_time_s": result.total_duration_s,
                "timestamp": timestamp,
            },
            handle,
            indent=2,
        )

    console.print(f"[dim]  Saved -> {markdown_path}[/dim]")
    console.print(f"[dim]  Saved -> {json_path}[/dim]")
    return markdown_path


def run_council(
    user_request: str,
    save: bool = False,
    output_dir: str = "outputs",
) -> DebateResult:
    handler = DebateEventHandler()
    debate = CouncilDebate(on_event=handler)

    try:
        result = debate.run(user_request)
    except ConnectionError as error:
        print_error(str(error))
        console.print("\n[yellow]Start Ollama:[/yellow] [dim]ollama serve[/dim]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[dim]Interrupted.[/dim]")
        sys.exit(0)

    if save:
        save_result(result, output_dir=output_dir)

    return result


def interactive_mode(save: bool = False, output_dir: str = "outputs"):
    print_banner()

    agents = build_status_agents()
    try:
        check_ollama_status(agents)
    except Exception:
        console.print("[dim]Could not reach Ollama. Make sure it is running.[/dim]")

    console.print("[dim]Commands: 'exit' to quit, 'save' to toggle auto-save[/dim]")
    console.print(
        "[dim]Example: 'Build a Python binary search tree with insert and search'[/dim]"
    )

    auto_save = save
    while True:
        try:
            user_input = get_user_input().strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break
        if user_input.lower() == "save":
            auto_save = not auto_save
            console.print(f"[dim]Auto-save: {'ON' if auto_save else 'OFF'}[/dim]")
            continue

        run_council(user_input, save=auto_save, output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="The Code Council - three AI models debate your request"
    )
    parser.add_argument("--prompt", help="Coding request (single run)")
    parser.add_argument("--file", help="Read prompt from a text file")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save outputs to the outputs/ folder",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check model availability and exit",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs",
        help="Where to save results (default: outputs/)",
    )
    args = parser.parse_args()

    if args.check:
        print_banner()
        agents = build_status_agents()
        check_ollama_status(agents)
        return

    if args.file:
        with open(args.file, encoding="utf-8") as handle:
            prompt = handle.read().strip()
        print_banner()
        run_council(prompt, save=args.save, output_dir=args.output_dir)
        return

    if args.prompt:
        print_banner()
        run_council(args.prompt, save=args.save, output_dir=args.output_dir)
        return

    interactive_mode(save=args.save, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
