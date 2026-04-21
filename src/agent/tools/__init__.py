from src.agent.tools.WebSearch import tool_search_on_the_web

tools = [tool_search_on_the_web]
tools_by_name = {tool.name: tool for tool in tools}