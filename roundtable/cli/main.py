"""CLI interface for Roundtable."""

import asyncio
import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.markup import escape

from roundtable.core import Roundtable
from roundtable.config import RoundtableConfig

app = typer.Typer(help="Roundtable: Multi-LLM collaborative discussion system")
console = Console()


@app.command()
def discuss(
    topic: str = typer.Argument(..., help="Topic for the roundtable discussion"),
    config_file: Path = typer.Option(
        "roundtable.yaml",
        "--config",
        "-c",
        help="Path to configuration file",
    ),
    context: Optional[str] = typer.Option(
        None,
        "--context",
        help="Additional context for the discussion",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Path to save discussion output (JSON)",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Show detailed discussion progress",
    ),
):
    """Run a roundtable discussion on a given topic."""

    # Load configuration
    if not config_file.exists():
        console.print(f"[red]Error: Config file not found: {config_file}[/red]")
        console.print(f"[yellow]Create one with: roundtable init-config[/yellow]")
        raise typer.Exit(1)

    config = RoundtableConfig(config_file)

    # Display header
    console.print(
        Panel.fit(
            f"[bold cyan]Roundtable Discussion[/bold cyan]\n\n[white]Topic:[/white] {topic}",
            border_style="cyan",
        )
    )

    # Run discussion
    asyncio.run(_run_discussion(topic, context, config, output, verbose))


async def _run_discussion(
    topic: str,
    context: Optional[str],
    config: RoundtableConfig,
    output: Optional[Path],
    verbose: bool,
):
    """Async function to run the discussion."""

    # Create participants
    console.print("\n[bold]Setting up participants...[/bold]")
    participants = config.create_participants()

    # Display participants
    table = Table(title="Participants")
    table.add_column("Name", style="cyan")
    table.add_column("Role", style="green")
    table.add_column("Provider", style="yellow")

    for p in participants:
        table.add_row(p.name, p.role.value, p.provider.get_provider_name())

    console.print(table)

    # Create roundtable
    rt_config = config.get_roundtable_config()
    roundtable = Roundtable(
        participants=participants,
        max_rounds=rt_config.get("max_rounds", 3),
        parallel_responses=rt_config.get("parallel_responses", True),
    )

    # Conduct discussion
    console.print("\n[bold]Starting discussion...[/bold]\n")

    current_round = [0]  # Use list to allow mutation in nested function

    def show_thinking(participant_name: str, round_num: int):
        """Show thinking indicator."""
        if verbose:
            # Show round separator when round changes
            if round_num != current_round[0]:
                current_round[0] = round_num
                console.print(f"\n[bold yellow]━━━ Round {current_round[0]} ━━━[/bold yellow]\n")

            console.print(f"[dim italic]💭 {participant_name} is thinking...[/dim italic]")

    def display_message(msg):
        """Display a message as it arrives."""
        if verbose:
            # Display the message with escaped markup
            safe_content = escape(msg.content)
            console.print(
                Panel(
                    safe_content,
                    title=f"[bold cyan]{msg.participant_name}[/bold cyan] [dim]• {msg.role.value}[/dim]",
                    border_style="blue",
                    padding=(0, 1),
                )
            )
            console.print()  # Add spacing between messages
        else:
            # Show a simple indicator for non-verbose mode
            console.print(f"[dim]💬 {msg.participant_name}[/dim]")

    discussion = await roundtable.discuss(
        topic, context, on_message=display_message, on_thinking=show_thinking
    )

    # Synthesize verdict
    console.print("\n[bold]Synthesizing verdict...[/bold]\n")

    with console.status("[bold green]Analyzing discussion..."):
        verdict = await roundtable.synthesize_verdict(topic)

    # Display verdict
    _display_verdict(verdict)

    # Save output if requested
    if output:
        output_data = {
            "topic": topic,
            "context": context,
            "discussion": [msg.to_dict() for msg in discussion],
            "verdict": verdict.to_dict(),
        }

        with open(output, "w") as f:
            json.dump(output_data, f, indent=2)

        console.print(f"\n[green]Output saved to: {output}[/green]")


def _display_verdict(verdict):
    """Display the final verdict in a nice format."""

    # Main conclusion - escape markup to prevent interpretation of special characters
    console.print(
        Panel.fit(
            f"[bold white]{escape(verdict.conclusion)}[/bold white]\n\n"
            f"[dim]Confidence: {verdict.confidence:.0%}[/dim]",
            title="[bold green]Final Verdict[/bold green]",
            border_style="green",
        )
    )

    # Key points
    if verdict.key_points:
        console.print("\n[bold cyan]Key Points:[/bold cyan]")
        for point in verdict.key_points:
            console.print(f"  • {escape(point)}")

    # Supporting evidence
    if verdict.supporting_evidence:
        console.print("\n[bold cyan]Supporting Evidence:[/bold cyan]")
        for evidence in verdict.supporting_evidence:
            console.print(f"  • {escape(evidence)}")

    # Dissenting opinions
    if verdict.dissenting_opinions:
        console.print("\n[bold yellow]Dissenting Opinions:[/bold yellow]")
        for opinion in verdict.dissenting_opinions:
            console.print(f"  • {escape(opinion)}")


@app.command()
def init_config(
    output: Path = typer.Option(
        "roundtable.yaml",
        "--output",
        "-o",
        help="Output path for config file",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite existing config file",
    ),
):
    """Generate an example configuration file."""

    if output.exists() and not force:
        console.print(f"[red]Error: Config file already exists: {output}[/red]")
        console.print(f"[yellow]Use --force to overwrite[/yellow]")
        raise typer.Exit(1)

    RoundtableConfig.create_example_config(output)
    console.print(f"[green]Created example config: {output}[/green]")
    console.print(f"\n[yellow]Remember to set your API keys:[/yellow]")
    console.print("  export OPENAI_API_KEY=your_key_here")
    console.print("  export ANTHROPIC_API_KEY=your_key_here")


@app.command()
def version():
    """Show version information."""
    from roundtable import __version__

    console.print(f"Roundtable version {__version__}")


if __name__ == "__main__":
    app()
