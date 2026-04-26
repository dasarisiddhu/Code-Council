"""
Rich-powered terminal UI for The Code Council.
"""
import sys
from typing import List, Optional

from rich import box
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text


def _supports_unicode_output() -> bool:
    encoding = (getattr(sys.stdout, "encoding", None) or "").lower()
    return "utf" in encoding or "65001" in encoding


UNICODE_OK = _supports_unicode_output()
console = Console(safe_box=not UNICODE_OK)

DIVIDER = "─" if UNICODE_OK else "-"
DISCUSSION_ICON = "💬" if UNICODE_OK else "CHAT"
SYNTHESIS_ICON = "⚡" if UNICODE_OK else "FINAL"

UNICODE_BANNER = r"""
 ██████╗ ██████╗ ██╗   ██╗███╗   ██╗ ██████╗██╗██╗
██╔════╝██╔═══██╗██║   ██║████╗  ██║██╔════╝██║██║
██║     ██║   ██║██║   ██║██╔██╗ ██║██║     ██║██║
██║     ██║   ██║██║   ██║██║╚██╗██║██║     ██║██║
╚██████╗╚██████╔╝╚██████╔╝██║ ╚████║╚██████╗██║███████╗
 ╚═════╝ ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝ ╚═════╝╚═╝╚══════╝
"""

ASCII_BANNER = r"""
  ______          _        ______                      _ _
 / _____)        | |      / _____)                    (_|_)
| /      ___   __| | ____| /      ___  _   _ ____   __ _ _
| |     / _ \ / _  |/ _  | |     / _ \| | | |  _ \ / _  | |
| \____| |_| | (_| ( (/ /| \____| |_| | |_| | | | ( (_| | |
 \______)___/ \____|\____| \______)___/ \____|_| |_|\____|_|
"""

BANNER = UNICODE_BANNER if UNICODE_OK else ASCII_BANNER


def safe_icon(icon: str, fallback: str) -> str:
    return icon if UNICODE_OK else fallback


def agent_icon(agent_name: str, emoji: str) -> str:
    fallbacks = {
        "DeepSeek": "DS",
        "Qwen": "QW",
        "Devstral": "DV",
        "Synthesizer": "FX",
    }
    return safe_icon(emoji, fallbacks.get(agent_name, agent_name[:2].upper()))


def print_banner():
    console.print(BANNER, style="bold cyan")
    console.print(
        Panel(
            "[bold]Three coding models debate as peers. A judge picks the winner, and the winner writes the final answer.[/bold]\n\n"
            f"[cyan]{safe_icon('🔵', 'DS')} DeepSeek[/cyan]  - Peer coding model\n"
            f"[green]{safe_icon('🟢', 'QW')} Qwen[/green]      - Peer coding model\n"
            f"[yellow]{safe_icon('🟡', 'DV')} Devstral[/yellow]  - Peer coding model",
            title="[bold white]The Code Council[/bold white]",
            border_style="cyan",
        )
    )
    console.print()


def print_round_header(round_num: int, title: str):
    console.print()
    console.rule(
        f"[bold white] Round {round_num}: {title} [/bold white]",
        style="dim white",
    )
    console.print()


def print_discussion_start():
    console.print(
        "[dim]The shared council transcript below updates as each model critiques the others as a peer.[/dim]"
    )
    console.print()


def print_agent_start(agent_name: str, color: str, emoji: str, round_num: int):
    del round_num
    icon = agent_icon(agent_name, emoji)
    console.print()
    console.print(f"[{color}]{DIVIDER * 60}[/{color}]")
    console.print(
        f"[bold {color}]{icon} {agent_name}[/bold {color}] [dim]is writing...[/dim]"
    )
    console.print(f"[{color}]{DIVIDER * 60}[/{color}]")


def print_token(token: str, color: str):
    console.print(token, end="", style=color, highlight=False)


def print_agent_end(agent_name: str, color: str, duration: float, status: str = "OK"):
    console.print()
    status_style = "red" if status == "FAILED" else color
    console.print(
        f"[dim {status_style}]  {status} {agent_name} done in {duration:.1f}s[/dim {status_style}]"
    )


def print_winner_selection(agent_name: str, model: str, reason: str, color: str, emoji: str):
    icon = agent_icon(agent_name, emoji)
    console.print()
    console.print(
        Panel(
            f"[bold {color}]{icon} {agent_name} wins[/bold {color}]\n"
            f"[dim]{model}[/dim]\n\n"
            f"{reason.strip()}",
            title="[bold white]Judge Decision[/bold white]",
            border_style="magenta",
        )
    )


def print_synthesis_start(agent_name: str):
    console.print(
        f"[dim]{SYNTHESIS_ICON} {agent_name} is writing the final answer...[/dim]"
    )
    console.print()


def print_synthesis_token(token: str):
    console.print(token, end="", style="bold white", highlight=False)


class DiscussionWindow:
    def __init__(self):
        self.messages: List[dict] = []
        self.current_agent: Optional[str] = None
        self.current_color: str = "white"
        self.current_icon: str = ""
        self.current_text: str = ""
        self.live: Optional[Live] = None

    def start(self):
        if self.live is not None:
            return

        self.live = Live(
            self._render(),
            console=console,
            refresh_per_second=8,
            transient=False,
            vertical_overflow="visible",
        )
        self.live.start()

    def stop(self):
        if self.live is None:
            return

        self.live.update(self._render())
        self.live.stop()
        self.live = None
        console.print()

    def begin_turn(self, agent_name: str, color: str, emoji: str):
        self.current_agent = agent_name
        self.current_color = color
        self.current_icon = agent_icon(agent_name, emoji)
        self.current_text = ""
        self._refresh()

    def append(self, token: str):
        self.current_text += token
        self._refresh()

    def finish_turn(self, response):
        self.messages.append(
            {
                "agent_name": response.agent_name,
                "agent_color": response.agent_color,
                "agent_icon": agent_icon(response.agent_name, response.agent_emoji),
                "content": response.content.strip() or "[No response]",
                "duration_s": response.duration_s,
            }
        )
        self.current_agent = None
        self.current_icon = ""
        self.current_text = ""
        self._refresh()

    def _refresh(self):
        if self.live is not None:
            self.live.update(self._render())

    def _render(self):
        layout = Layout()
        layout.split_column(
            Layout(
                Panel(
                    self._render_transcript(),
                    title=f"[bold white]{DISCUSSION_ICON} Council Discussion[/bold white]",
                    border_style="blue",
                ),
                ratio=2,
            ),
            Layout(
                Panel(
                    self._render_current_turn(),
                    title=self._current_title(),
                    border_style=self.current_color if self.current_agent else "white",
                ),
                ratio=1,
            ),
        )
        return layout

    def _render_transcript(self):
        transcript = Text()

        if not self.messages:
            transcript.append(
                "The council transcript will appear here as each model critiques and tightens the answer.",
                style="dim",
            )
            return transcript

        for index, message in enumerate(self.messages[-6:]):
            transcript.append(
                f"{message['agent_icon']} {message['agent_name']}",
                style=f"bold {message['agent_color']}",
            )
            transcript.append(
                f"  {message['duration_s']:.1f}s\n",
                style="dim",
            )
            transcript.append(
                message["content"],
                style=message["agent_color"],
            )
            if index != len(self.messages[-6:]) - 1:
                transcript.append("\n\n")

        return transcript

    def _render_current_turn(self):
        if not self.current_agent:
            return Text("Waiting for the next council member...", style="dim")

        style = self.current_color
        body = self.current_text.strip() or "Thinking..."
        return Text(body, style=style)

    def _current_title(self) -> str:
        if not self.current_agent:
            return "[bold white]Current Turn[/bold white]"
        return (
            f"[bold {self.current_color}]"
            f"{self.current_icon} {self.current_agent} is speaking"
            f"[/bold {self.current_color}]"
        )


def print_final_summary(result):
    console.print()
    console.rule("[bold green] COUNCIL COMPLETE [/bold green]", style="green")

    table = Table(box=box.SIMPLE, show_header=True, header_style="bold white")
    table.add_column("Agent", style="bold")
    table.add_column("Proposal", justify="right")
    table.add_column("Discussion", justify="right")

    for proposal, discussion in zip(
        result.proposal_responses,
        result.discussion_responses,
    ):
        color = proposal.agent_color
        icon = agent_icon(proposal.agent_name, proposal.agent_emoji)
        table.add_row(
            f"[{color}]{icon} {proposal.agent_name}[/{color}]",
            f"[dim]{proposal.duration_s:.1f}s[/dim]",
            f"[dim]{discussion.duration_s:.1f}s[/dim]",
        )

    console.print(table)
    console.print(
        f"[bold]Winner:[/bold] {result.winner_name} [dim]({result.winner_model})[/dim]"
    )
    console.print(f"[dim]Total debate time: {result.total_duration_s:.1f}s[/dim]")
    console.print()


def print_error(msg: str):
    console.print(f"[bold red]Error:[/bold red] {msg}")


def get_user_input() -> str:
    console.print()
    return Prompt.ask("[bold cyan]Your coding request[/bold cyan]")


def check_ollama_status(agents) -> bool:
    console.print("\n[dim]Checking Ollama models...[/dim]")
    all_ok = True

    for agent in agents:
        available = agent.is_available()
        status = "[green]OK[/green]" if available else "[red]NOT PULLED[/red]"
        icon = agent_icon(agent.name, agent.cfg.emoji)
        console.print(
            f"  {icon} [{agent.cfg.color}]{agent.name}[/{agent.cfg.color}] "
            f"({agent.model})  {status}"
        )
        if not available:
            all_ok = False

    if not all_ok:
        console.print("\n[yellow]Some models are not pulled. Run setup:[/yellow]")
        console.print("[dim]  ollama pull deepseek-coder-v2:16b[/dim]")
        console.print("[dim]  ollama pull qwen2.5-coder:14b[/dim]")
        console.print("[dim]  ollama pull devstral:24b[/dim]")
        console.print("[dim]  ollama pull qwen3:4b[/dim]")

    console.print()
    return all_ok
