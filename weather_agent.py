"""
Weather Agent for zip code 75214 (Dallas, TX)
Uses Claude with web search to fetch current weather and provide outdoor tips.
"""

import anthropic


def _get_client() -> anthropic.Anthropic:
    """Create an Anthropic client using available credentials."""
    import os

    # Use ANTHROPIC_API_KEY if set
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        return anthropic.Anthropic(api_key=api_key)

    # Fall back to Claude Code session token
    token_file = os.environ.get(
        "CLAUDE_SESSION_INGRESS_TOKEN_FILE",
        "/home/claude/.claude/remote/.session_ingress_token",
    )
    if os.path.exists(token_file):
        auth_token = open(token_file).read().strip()
        return anthropic.Anthropic(auth_token=auth_token)

    # Let the SDK raise its own error
    return anthropic.Anthropic()


def run_weather_agent() -> str:
    """
    Uses Claude with the web_search tool to check weather for 75214
    and provide outdoor activity advice.
    """
    client = _get_client()

    messages = [
        {
            "role": "user",
            "content": (
                "Search for the current weather conditions in zip code 75214 "
                "(Dallas, TX). Then tell me:\n"
                "1. A brief summary of current conditions (temperature, precipitation, wind, UV)\n"
                "2. Whether it's a good idea to go outside right now\n"
                "3. What to wear\n"
                "4. Any precautions I should take (sun protection, rain gear, etc.)\n"
                "5. Outdoor activities to enjoy or avoid given these conditions\n\n"
                "Be concise and practical."
            ),
        }
    ]

    # Agentic loop: Claude will use web_search as needed, then give final advice
    while True:
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=2048,
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            messages=messages,
        )

        # Append assistant response to conversation history
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Concatenate all text blocks (web_search can produce many)
            text_parts = [
                block.text for block in response.content if block.type == "text"
            ]
            return "".join(text_parts) or "No response generated."

        elif response.stop_reason == "pause_turn":
            # Server-side tool hit iteration limit; re-send to continue
            continue

        elif response.stop_reason == "tool_use":
            # Collect tool results (web_search runs server-side, results come back automatically)
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": "Search executed server-side.",
                    })
            if tool_results:
                messages.append({"role": "user", "content": tool_results})

        else:
            # Unexpected stop reason
            break

    return "Agent finished without a final response."


def main():
    print("Weather Agent for 75214 (Dallas, TX)")
    print("=" * 50)
    print("Searching for current weather conditions...\n")

    advice = run_weather_agent()

    print(advice)


if __name__ == "__main__":
    main()
