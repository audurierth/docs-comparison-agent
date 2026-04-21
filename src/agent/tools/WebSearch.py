from langchain_core.tools import tool

class SingleResult:
    """
    Single result is an object defining one information resulting from a web search.
    Source: the link where the piece of information has been retrieved
    Results: the piece of information as a text.
    """
    def __init__(self):
        self.source = ""
        self.results = ""

@tool
def tool_search_on_the_web(context: str):
    """

    Search more information about a specific context.
    :param context: the context to search from.
    :return: a table containing 1 to multiple SingleResult object (which has source and results fields).
    """
    pass