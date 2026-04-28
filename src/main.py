import fitz
from langchain_core.messages import HumanMessage

from src.agent.MainAgent import MainAgent
from src.agent.system.Conversation import sessions

doc = fitz.open("../assets/docs/as_report/procedure_recall_9p.pdf")
whole_text = ""
for page in doc:
    whole_text+=page.get_text()
    whole_text+="\n"
print(whole_text)

question = "The report is:\n" +whole_text

sessions["aaa"] = {}
sessions["aaa"]["objective"] = question
result = MainAgent().agent.invoke({
    "messages": [HumanMessage(content=question)],
    "uuid": "aaa"
})

final_msg = result["messages"][-1]
answer = final_msg.content if hasattr(final_msg, 'content') else str(final_msg)
print(answer)