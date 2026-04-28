import os
from typing import Optional, Callable, Any

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.constants import START, END
from langgraph.graph import StateGraph

from src.agent.system.Conversation import ConversationState
from src.agent.tools import tools, tools_by_name

load_dotenv()

llm = ChatAnthropic(
    api_key=os.environ.get("CLAUDE_API_KEY"),
    model_name=os.environ.get("CLAUDE_MODEL")
)
llm_with_tools = llm.bind_tools(tools)

class MainAgent:
    def __init__(self):
        agent_builder = StateGraph(ConversationState)
        agent_builder.add_node("llm_call", self.llm_call)
        agent_builder.add_node("tool_node", self.tool_node)
        agent_builder.add_edge(START, "llm_call")
        agent_builder.add_conditional_edges(
            "llm_call",
            self.should_continue,
            {
                "tool_node": "tool_node",
                END:END
            }
        )
        agent_builder.add_edge("tool_node", "llm_call")
        self.agent = agent_builder.compile()
        self.nbToolsCalled = 0

    def invoke_with_stream(self, messages, on_update: Optional[Callable[[Any], None]] = None):
        """Exécute le LLM.

        IMPORTANT: pour LangGraph + tool calling, on a besoin d'un message final (AIMessage)
        avec tool_calls renseigné. Le streaming Anthropic peut renvoyer uniquement des
        fragments, ce qui rend l'état incohérent. On fait donc un invoke() classique.
        """
        final = llm_with_tools.invoke(messages)
        if on_update:
            on_update(final)
        return final

    def print_update(self, fragment):
        try:
            content = getattr(fragment, "content", None)
            if content is None:
                content = fragment if isinstance(fragment, str) else str(fragment)
        except Exception:
            content = str(fragment)
        print(f"[AI update] {content}")


    def llm_call(self, state:ConversationState):
        """LLM decides whether to call a tool or not"""
        user_uuid = state.get('uuid', 'unknown')
        should_stop = self.nbToolsCalled >= int(os.environ["MAX_TOOLS_CALLS"])

        msg = ""
        if should_stop:
            msg = "Do not call any tool now."

        system_msg = SystemMessage(
            content = os.environ["SYSTEM_PROMPT"] + msg
        )

        messages = [system_msg] + state["messages"]

        final = self.invoke_with_stream(messages, on_update=self.print_update)
        return {
            # IMPORTANT: on concatène à l'historique pour garder l'état
            "messages": state.get("messages", []) + [final],
            "llm_calls": state.get("llm_calls", 0)+1,
            "uuid": state.get("uuid"),
            "objective": state.get("objective", "User statement unclear")
        }

    def should_continue(self, state: ConversationState):
        """
        Decide if the LLM should continue the loop or stop based upon whether a tool should be called.
        """
        messages = state["messages"]
        last_message = messages[-1]

        #If the LLM makes a tool call, then perform an action
        if last_message.tool_calls:
            return "tool_node"
        else:
            return END #answer to the user

    def tool_node(self, state: ConversationState):
        """Performs the tool call"""
        tool_messages = []
        if self.nbToolsCalled >= int(os.environ["MAX_TOOLS_CALLS"]):
            tool_messages.append(ToolMessage(content="No tools can be executed now.", tool_call_id=-1))
        else:
            for tool_call in state["messages"][-1].tool_calls:
                tool = tools_by_name[tool_call["name"]]
                tool_input = (
                        tool_call.get("input")
                        or tool_call.get("args")
                        or tool_call.get("arguments")
                        or {}
                )
                observation = tool.invoke(tool_input)
                tool_messages.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))

        return {
            # IMPORTANT: on concatène pour que le LLM voie les sorties tools
            "messages": state.get("messages", []) + tool_messages,
            "uuid": state.get('uuid'),
            "objective": state.get("objective", "User statement unclear"),
            "llm_calls": state.get("llm_calls", 0),
        }