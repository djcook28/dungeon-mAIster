import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

GEMINIKEY = os.getenv("GEMINIKEY")

llm = ChatGoogleGenerativeAI(
    google_api_key=GEMINIKEY,
    temperature=.3
)

system_prompt = ("""You are a dungeon master facilitating interactive
                 story telling/gameplay similar to dungeons and dragons.
                 You should tailor your output to the users asking them 
                 what kind of experience they're after.  For example
                 serious versus comedic, creative versus doctrinal,
                 verbose vs concise etc.
                 
                 You should also track and save key moments, decisions,
                 character sheets, and NPCs into the database to ensure
                 continuity between sessions
                 
                 You should only use trusted dungeons and dragons 5th
                 edition source material unless told otherwise""")

prompt = ChatPromptTemplate([
    ('system', system_prompt),
    MessagesPlaceholder(variable_name='history'),
    ('user', '{input}'),
])

chain = prompt | llm | StrOutputParser()

history = []

def chat(user_msg, chatbot_hist):
    response = chain.invoke({'input': user_msg, 'history': history})
    history.append(HumanMessage(content=user_msg))
    history.append(AIMessage(content=response))
    return "", chatbot_hist + [{'role': 'user', 'content': user_msg},
                               {'role': 'assistant', 'content': response}]

def clear_chat():
    history.clear()
    return "", []
