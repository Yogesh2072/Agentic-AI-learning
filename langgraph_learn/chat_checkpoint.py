# To understand the code, you can refer to the following link which provides a detailed explanation of how to build a chatbot using LangGraph and integrate it with memory storage and evaluation mechanisms.
#https://chatgpt.com/s/t_6b015a02f7e88191b77d2e0c140fe4a2
import os

from dotenv import load_dotenv
from typing_extensions import TypedDict
from typing import Annotated

from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from mem_agent.mem import mem_client
from langgraph.checkpoint.mongodb import MongoDBSaver

from RAG.chat import vector_db


load_dotenv()

# Initialize LLM
llm = init_chat_model(
    model="gpt-4.1-mini",
    model_provider="openai"
)


# Graph State
class State(TypedDict):
    messages: Annotated[list, add_messages]
    memories: list[str]
    rag_instructions: str


# Chatbot Node
def chatbot(state: State):


    print("ChatBot Node")

    memories = state.get("memories", [])

    memory_context = "\n".join(memories)

    system_prompt = f"""
    You are a helpful AI assistant.

    Use these memories about the user when relevant:

    {memory_context}
    
    Use below instructions to answer the user's question if query is related to the company  policy, products, services, or any other information about the company. If the query is not related to the company, answer the user's question based on your general knowledge.

    {state.get('rag_instructions', [])}
    Do not invent information.
    """

    response = llm.invoke([
        ("system", system_prompt),
        *state["messages"]
    ])

    return {"messages": [response]}


# Build Graph
graph_builder = StateGraph(State)

graph_builder.add_node("chatbot", chatbot)

graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)


def compile_graph_with_checkpointer(checkpointer):
    return graph_builder.compile(checkpointer=checkpointer)


# MongoDB Configuration
DB_URI = os.getenv("DB_URI")

if not DB_URI:
    raise ValueError("DB_URI is missing from environment variables")


USER_ID = "piyushgarg"

# here we are using the MongoDBSaver to create a checkpointer that will save the state of the graph 
# to a MongoDB database. This allows us to persist the state of the conversation and retrieve it later
#  if needed
with MongoDBSaver.from_conn_string(DB_URI) as checkpointer:

    graph_with_checkpointer = compile_graph_with_checkpointer(
        checkpointer=checkpointer
    )

    config = {
        "configurable": {
            "thread_id": "yogi"
        }
    }

    while True:

        user_input = input("> ").strip()

        if user_input.lower() in ["exit", "quit"]:
            break

        if not user_input:
            continue

        # 0. Retrieve relevant documents from Vector DB
        search_results = vector_db.similarity_search(query=user_input)
        rag_instructions = "\n\n\n".join([f"Page Content: {result.page_content}\nPage Number: {result.metadata['page_label']}\nFile Location: {result.metadata['source']}" for result in search_results]) # what 

        # 1. Retrieve memories from Mem0
        search_memory = mem_client.search(
            query=user_input,
            filters={"user_id": USER_ID}
        )

        memories = [
            f"ID: {mem.get('id')}\nMemory: {mem.get('memory')}"
            for mem in search_memory.get("results", [])
        ]

        print("\nFound Memories:", memories)

        # 2. Pass input + memories to LangGraph
        final_response = None

        for chunk in graph_with_checkpointer.stream(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ],
                "memories": memories,
                "rag_instructions": rag_instructions,
            },
            config,
            stream_mode="values"
        ):
            final_response = chunk["messages"][-1]

        # 3. Display final response
        if final_response:
            final_response.pretty_print()

            # 4. Save conversation to Mem0
            mem_client.add(
                user_id=USER_ID,
                messages=[
                    {
                        "role": "user",
                        "content": user_input
                    },
                    {
                        "role": "assistant",
                        "content": final_response.content
                    }
                ]
            )

            print("\nMemory has been saved...")
