"""Web search tool for participants to access real-world data."""

import aiohttp
import json
from typing import Dict, Any, Optional


class WebSearchTool:
    """Tool for searching the web and retrieving current information."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize web search tool.

        Args:
            api_key: Optional API key for search service (e.g., Serper, Tavily)
        """
        self.api_key = api_key
        self.search_provider = "duckduckgo"  # Default to DuckDuckGo

        if api_key:
            self.search_provider = "tavily"  # Use Tavily if API key provided

    def get_tool_definition(self) -> Dict[str, Any]:
        """Get the tool definition for LLM function calling."""
        return {
            "type": "function",
            "function": {
                "name": "search_web",
                "description": (
                    "Search the web for current information, statistics, and real-world data. "
                    "Use this when you need recent facts, numbers, or evidence to support your arguments. "
                    "Returns relevant search results with sources."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query (e.g., 'AI investment statistics 2024', 'social media user count')",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of results to return (default: 3)",
                            "default": 3,
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    async def search(self, query: str, max_results: int = 3) -> str:
        """
        Execute a web search.

        Args:
            query: Search query string
            max_results: Maximum number of results to return

        Returns:
            Formatted search results as a string
        """
        if self.search_provider == "tavily" and self.api_key:
            return await self._search_tavily(query, max_results)
        else:
            return await self._search_duckduckgo(query, max_results)

    async def _search_duckduckgo(self, query: str, max_results: int) -> str:
        """Search using DuckDuckGo's instant answer API."""
        try:
            async with aiohttp.ClientSession() as session:
                # Use DuckDuckGo's instant answer API
                url = "https://api.duckduckgo.com/"
                params = {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}

                async with session.get(
                    url, params=params, timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    if response.status == 200:
                        data = await response.json()

                        results = []

                        # Abstract text
                        if data.get("Abstract"):
                            results.append(f"Summary: {data['Abstract']}")
                            if data.get("AbstractURL"):
                                results.append(f"Source: {data['AbstractURL']}")

                        # Related topics
                        if data.get("RelatedTopics"):
                            for i, topic in enumerate(data["RelatedTopics"][:max_results]):
                                if isinstance(topic, dict) and "Text" in topic:
                                    results.append(f"\nResult {i + 1}: {topic['Text']}")
                                    if "FirstURL" in topic:
                                        results.append(f"URL: {topic['FirstURL']}")

                        if results:
                            return "\n".join(results)
                        else:
                            return f"No detailed results found for '{query}'. Try a more specific query or include year/context."
                    else:
                        return f"Search failed with status {response.status}"
        except Exception as e:
            return f"Search error: {str(e)}"

    async def _search_tavily(self, query: str, max_results: int) -> str:
        """Search using Tavily API (requires API key)."""
        try:
            async with aiohttp.ClientSession() as session:
                url = "https://api.tavily.com/search"
                headers = {"Content-Type": "application/json"}
                payload = {
                    "api_key": self.api_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                    "include_answer": True,
                }

                async with session.post(
                    url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    if response.status == 200:
                        data = await response.json()

                        results = []

                        # Answer summary
                        if data.get("answer"):
                            results.append(f"Summary: {data['answer']}")

                        # Search results
                        if data.get("results"):
                            for i, result in enumerate(data["results"][:max_results]):
                                results.append(
                                    f"\nResult {i + 1}: {result.get('title', 'No title')}"
                                )
                                results.append(f"{result.get('content', 'No content')}")
                                results.append(f"Source: {result.get('url', 'No URL')}")

                        if results:
                            return "\n".join(results)
                        else:
                            return f"No results found for '{query}'"
                    else:
                        return f"Search failed with status {response.status}"
        except Exception as e:
            return f"Search error: {str(e)}"
