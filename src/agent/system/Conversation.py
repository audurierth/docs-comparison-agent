from typing import TypedDict, Annotated, List

from langgraph.graph import add_messages


class ConversationState(TypedDict):
    objective: str
    messages: Annotated[List, add_messages]
    llm_calls: int
    uuid: str