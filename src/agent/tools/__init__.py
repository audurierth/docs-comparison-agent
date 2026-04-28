from src.agent.tools.RagTool import tool_search_in_documents

tools = [tool_search_in_documents]
tools_by_name = {tool.name: tool for tool in tools}

class SingleResult:
    """
    Single result is an object defining one information resulting from a web search.
    Source: the link where the piece of information has been retrieved
    Results: the piece of information as a text.
    """
    def __init__(self):
        self.source = ""
        self.results = ""