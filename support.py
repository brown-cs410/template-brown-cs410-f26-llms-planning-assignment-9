from html import escape
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from groq import Groq
from IPython.display import HTML, display
from mcts import mcts
from pyperplan.grounding import ground
from pyperplan.pddl.parser import Parser
from pyperplan.search import breadth_first_search

MODEL = "openai/gpt-oss-20b"
REASONING_EFFORT = "low"
MAX_COMPLETION_TOKENS = 7168

HERE = Path(__file__).resolve().parent

def show_text(summary: str, content: str) -> None:
    display(HTML(f"<details><summary>{escape(summary)}</summary><pre>"
                 + escape(content) + "</pre></details>"))


class GroqModel:
    """Minimal LLM wrapper exposing `model.generate(prompt)`."""

    def __init__(self, api_key: str, model: str = MODEL,
                 reasoning_effort: str | None = REASONING_EFFORT) -> None:
        self.client = Groq(api_key=api_key)
        self.model = model
        self.reasoning_effort = reasoning_effort

    def generate(self, prompt: str) -> str:
        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
        }
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


# ==============================================================================
# Parts 1 & 2: PDDL Parsing & Solving
# ==============================================================================

def extract_pddl(text: str) -> dict[str, str]:
    """Extract one domain and one problem PDDL definition from an LLM response."""
    fenced = re.findall(r"```[^\r\n]*\r?\n(.*?)```", text, flags=re.DOTALL)
    files = {}
    for block in fenced or [text]:
        starts = list(re.finditer(r"^\s*\(define\s*\((domain|problem)\b", block,
                                  flags=re.IGNORECASE | re.MULTILINE))
        for match in starts:
            start = block.index("(", match.start())
            depth = 0
            for token in re.finditer(r";[^\r\n]*|[()]", block[start:]):
                if token.group() == "(":
                    depth += 1
                elif token.group() == ")":
                    depth -= 1
                    if depth == 0:
                        end = start + token.end()
                        break
            else:
                raise ValueError("A PDDL definition has unbalanced parentheses.")
            if re.match(r"\s*\)", block[end:]):
                raise ValueError("A PDDL definition has an extra closing parenthesis.")
            kind = match.group(1).lower()
            if kind in files:
                raise ValueError(f"Found more than one {kind} definition.")
            files[kind] = block[start:end]
    if set(files) != {"domain", "problem"}:
        raise ValueError("Expected one complete domain and one complete problem.")
    return files


def solve_pddl_text(text: str) -> list[str]:
    """Extract domain and problem PDDL from text and solve using Pyperplan BFS."""
    files = extract_pddl(text)
    with TemporaryDirectory() as directory:
        paths = {kind: Path(directory) / f"{kind}.pddl" for kind in files}
        for kind, contents in files.items():
            paths[kind].write_text(contents, encoding="utf-8")
        parser = Parser(str(paths["domain"]), str(paths["problem"]))
        domain = parser.parse_domain()
        problem = parser.parse_problem(domain)
        task = ground(problem)
        plan = breadth_first_search(task)
        if plan is None:
            raise ValueError("Pyperplan could not find a solution.")
        return [op.name.strip().strip("()").upper() for op in plan]


def save_plan(plan_text: str, filename: str = "part1_direct_plan.txt") -> Path:
    """Save a generated plan to `generated/plans/<filename>`."""
    out_dir = HERE / "generated" / "plans"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    out_path.write_text(plan_text, encoding="utf-8")
    return out_path


BLOCKS_PROBLEMS = {
    "part1": (
        {"A": "TABLE", "B": "A", "C": "B"},
        {"A": "TABLE", "C": "A", "B": "C"},
    ),
    "part2_zero_shot": (
        {"A": "TABLE", "B": "A", "C": "TABLE", "D": "C"},
        {"B": "TABLE", "A": "B", "D": "A", "C": "D"},
    ),
    "part2_few_shot": (
        {"A": "TABLE", "B": "A", "C": "TABLE", "D": "C"},
        {"B": "TABLE", "A": "B", "D": "A", "C": "D"},
    ),
}


def verify_blocks_plan(actions: list[str], part: str) -> None:
    """Verify a plan against ground-truth Blocks World rules and the target goal."""
    initial_on, goal_on = BLOCKS_PROBLEMS[part]
    on = dict(initial_on)
    holding: str | None = None

    def is_clear(block: str) -> bool:
        return holding != block and block not in on.values()

    for step, action_str in enumerate(actions, 1):
        tokens = action_str.strip().upper().split()
        if not tokens:
            raise ValueError(f"Step {step}: empty action.")
        op = tokens[0]
        args = tokens[1:]
        # Strip optional hand/robot argument if the LLM parameterized the robot hand
        if op in {"PICKUP", "PUTDOWN"} and len(args) == 2 and args[0] not in initial_on:
            args = args[1:]
        elif op in {"UNSTACK", "STACK"} and len(args) == 3 and args[0] not in initial_on:
            args = args[1:]

        if op == "PICKUP" and len(args) == 1:
            x = args[0]
            if holding is not None or on.get(x) != "TABLE" or not is_clear(x):
                raise ValueError(f"Blocks World violation at step {step} ({action_str}).")
            holding = x
            del on[x]
        elif op == "PUTDOWN" and len(args) == 1:
            x = args[0]
            if holding != x:
                raise ValueError(f"Blocks World violation at step {step} ({action_str}).")
            holding = None
            on[x] = "TABLE"
        elif op == "UNSTACK" and len(args) == 2:
            x, y = args
            if holding is not None or on.get(x) != y or y == "TABLE" or not is_clear(x):
                raise ValueError(f"Blocks World violation at step {step} ({action_str}).")
            holding = x
            del on[x]
        elif op == "STACK" and len(args) == 2:
            x, y = args
            if holding != x or y not in on or not is_clear(y):
                raise ValueError(f"Blocks World violation at step {step} ({action_str}).")
            holding = None
            on[x] = y
        else:
            raise ValueError(f"Unrecognized action at step {step} ({action_str}).")

    if holding is not None or on != goal_on:
        raise ValueError("Plan is legal in PDDL, but final state does not match the Blocks World goal.")


def solve_pddl(response: str, part: str | None = None) -> None:
    """Display generated PDDL, optionally save it, and solve it with Pyperplan."""
    if response:
        show_text("Show generated PDDL response", response)

    if part:
        pddl_dir = HERE / "generated" / "pddl" / part
        pddl_dir.mkdir(parents=True, exist_ok=True)
        try:
            files = extract_pddl(response)
            for kind, contents in files.items():
                (pddl_dir / f"{kind}.pddl").write_text(contents, encoding="utf-8")
            print(f"Saved PDDL files to generated/pddl/{part}/")
        except Exception:
            (pddl_dir / "raw_response.txt").write_text(response, encoding="utf-8")
            print(f"Saved raw response to generated/pddl/{part}/raw_response.txt")

    try:
        actions = solve_pddl_text(response)
        if part in BLOCKS_PROBLEMS:
            verify_blocks_plan(actions, part)
        plan_text = "\n".join(actions)
        if part == "part1":
            save_plan(plan_text, "part1_pddl_plan.txt")
        print("Valid PDDL. Pyperplan found this legal plan:\n" + plan_text)
    except Exception as error:
        print(f"Failed check: {error}\nRerun this cell to try again.")


# ==============================================================================
# Part 3: Connect Four `Connect4State` Loader, MCTS & LLM Comparison
# ==============================================================================


def extract_python_code(text: str) -> str:
    """Extract Python source code from a markdown ```python ... ``` block."""
    blocks = re.findall(r"```(?:python)?\s*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return (blocks[0] if blocks else text).strip()


def load_c4_state(response: str):
    """Display, save, and load the generated `Connect4State` class without running tests."""
    code = extract_python_code(response)
    if code:
        show_text("Show generated Connect4State code", code)

    c4_dir = HERE / "generated" / "connect4"
    c4_dir.mkdir(parents=True, exist_ok=True)
    if code:
        (c4_dir / "connect4_state.py").write_text(code + "\n", encoding="utf-8")
        print("Saved Connect4State code to generated/connect4/connect4_state.py")
    else:
        (c4_dir / "raw_response.txt").write_text(response, encoding="utf-8")
        print("Saved raw response to generated/connect4/raw_response.txt")

    ns = {}
    exec(code, ns)
    if "Connect4State" not in ns:
        raise ValueError("Generated code did not define class `Connect4State`.")
    return ns["Connect4State"]


def mcts_move(state, simulations: int = 150) -> int:
    """Select an action directly on `Connect4State` using the external `mcts` library."""
    return mcts(iterationLimit=simulations).search(initialState=state)


def _format_c4_board(board) -> str:
    symbols = {1: "X", -1: "O", 0: "."}
    rows = [" ".join(symbols[cell] for cell in row) for row in board]
    return "\n".join(rows) + "\n0 1 2 3 4 5 6"


def llm_c4_move(state, model: GroqModel, move_prompt: str | None = None) -> int:
    """Ask the LLM to choose a single legal column (0..6) on `Connect4State`."""
    player_sym = "X" if state.getCurrentPlayer() == 1 else "O"
    legal = list(state.getPossibleActions())
    template = move_prompt or (
        "You are playing 6x7 Connect Four as {player}.\n"
        "Current board ('.' = empty, columns 0..6 at bottom):\n{board}\n\n"
        "Legal columns: {legal}\n"
        "Reply with ONLY a single integer from {legal} for your next column."
    )
    prompt = template.format(player=player_sym, board=_format_c4_board(state.board), legal=legal)
    reply = model.generate(prompt).strip()
    match = re.search(r"\b([0-6])\b", reply)
    if not match:
        raise ValueError(f"Could not parse column from LLM reply: {reply!r}")
    return int(match.group(1))


def compare_llm_vs_mcts(state_cls, model: GroqModel, games: int = 2,
                        simulations: int = 150, move_prompt: str | None = None) -> dict:
    """Play `games` matches of MCTS (X) vs Direct LLM (O) directly on `Connect4State`."""
    stats = {"mcts_wins": 0, "llm_wins": 0, "draws": 0, "llm_illegal_moves": 0}

    for g in range(games):
        state = state_cls()
        while not state.isTerminal():
            if state.getCurrentPlayer() == 1:
                action = mcts_move(state, simulations=simulations)
                state = state.takeAction(action)
            else:
                try:
                    action = llm_c4_move(state, model, move_prompt=move_prompt)
                    state = state.takeAction(action)
                except Exception as err:
                    stats["llm_illegal_moves"] += 1
                    stats["mcts_wins"] += 1
                    print(f"Game {g + 1}: LLM forfeited ({err})")
                    break
        else:
            reward = state.getReward()
            if reward == 1.0:
                stats["mcts_wins"] += 1
                outcome = "MCTS (X) wins"
            elif reward == -1.0:
                stats["llm_wins"] += 1
                outcome = "LLM (O) wins"
            else:
                stats["draws"] += 1
                outcome = "Draw"
            print(f"Game {g + 1}: {outcome}")

    print(f"\nSummary: {stats}")
    return stats
