"""Usage: uv run python scripts/run_agent.py "Frage"  -> prints every graph step"""

import asyncio
import re
import sys

from langgraph.errors import GraphRecursionError

from project_assistant.agent import build_agent


async def main(question: str) -> None:
    agent = build_agent()
    answer = ""
    try:
        async for update in agent.astream(
            {"messages": [("user", question)]},
            config={"recursion_limit": 12},
            stream_mode="updates",
        ):
            for node, payload in update.items():
                for message in payload["messages"]:
                    if node == "agent" and message.tool_calls:
                        for call in message.tool_calls:
                            print(f"[agent] calls {call['name']} {call['args']}")
                    elif node == "agent":
                        answer = message.content
                        print("[agent] final answer")
                    else:
                        content = str(message.content)
                        if message.name == "search_documents":
                            ids = re.findall(
                                r"^\[([^\s|\]]+) \|", content, re.MULTILINE
                            )
                            print(f"[tools] search_documents -> {ids}")
                        else:
                            print(f"[tools] {message.name}: {content[:120]!r}")
    except GraphRecursionError:
        answer = "(stopped: the agent kept calling tools and hit the step limit)"
    print(f"\n{answer}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    asyncio.run(main(sys.argv[1]))
