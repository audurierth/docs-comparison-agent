import os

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

    def llm_call(self, state:ConversationState):
        """LLM decides whether to call a tool or not"""
        user_uuid = state.get('uuid', 'unknown')
        system_msg = SystemMessage(
            content = os.environ["SYSTEM_PROMPT"].format(objective=state.get('objective', "User statement unclear"), uuid=user_uuid)
        )

        return {
            "messages": [
                llm_with_tools.invoke(
                    [system_msg] + state["messages"]
                )
            ],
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

        result = []
        for tool_call in state["messages"][-1].tool_calls:
            tool = tools_by_name[tool_call["name"]]
            observation = tool.invoke(tool_call["args"])
            result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))

        return {
            "messages": result,
            "uuid": state.get('uuid')
        }