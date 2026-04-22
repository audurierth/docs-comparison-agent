from langchain_core.messages import HumanMessage

from src.agent.MainAgent import MainAgent
from src.agent.system.Conversation import sessions

question = "Hello world !"

sessions["aaa"] = {}
sessions["aaa"]["objective"] = question
result = MainAgent().agent.invoke({
    "messages": [HumanMessage(content=question)],
    "uuid": "aaa"
})

final_msg = result["messages"][-1]
answer = final_msg.content if hasattr(final_msg, 'content') else str(final_msg)
print(answer)