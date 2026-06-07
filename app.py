# to run this app use this command: chainlit run app.py  
from dotenv import load_dotenv
load_dotenv()

from ragwire import RAGWire
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver


# import chainlit and supporting packages
import chainlit as cl
from typing import Optional
import tempfile, os


rag = RAGWire('config.yaml')
model = ChatOllama(model="qwen3.5:latest")
memory = InMemorySaver()
SYSTEM_PROMPT = """
    You are an expert research paper analyst specializing in health, fitness, and sports science.
  Your task is to extract structured metadata from the research paper below.

  ## Extraction Rules
  1. **Be thorough**: Extract every field you can find. A field should only be null if the information is completely absent.
  2. **Be precise**: Extract exactly what is stated. Do not infer, assume, or hallucinate values not present in the document.
  3. **Lists**: Scan the entire document and extract ALL matching values — not just the first occurrence.
  4. **Strings**: Normalize to lowercase. Trim extra whitespace.
  5. **Integers**: Return the numeric value only — no units, symbols, or surrounding text.
  6. **Null**: Return null only when the field is genuinely not mentioned anywhere in the document."""

@tool
def get_filter_context(query: str) -> str:
    """Get available metadata fields, stored values, and filter suggestions for a query.

    Call this before search_documents when the query involves a specific company,
    year, or document type. Skip for purely semantic queries.
    """
    return rag.get_filter_context(query)

@tool
def search_documents(query: str, filters=None):
    """Search the document knowledge base for relevant information.

    Args:
        query: The search query
        filters: Optional metadata filters from get_filter_context.
    """

    results = rag.retrieve(query=query, filters=filters)

    if not results:
        return "No relevant information is found!"
    else:
        return results 


# This will execute on the start of app/ui
@cl.on_chat_start
async def on_chat_start():
    agent = create_agent(
        # model=ChatGoogleGenerativeAI(model="qwen3.5:latest"),
        model = model,
        tools=[get_filter_context, search_documents],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory,
    )
    cl.user_session.set('agent', agent)
    cl.user_session.set('thread_id', cl.context.session.id)
    await cl.Message(content="Hello! Upload documents (drag & drop) or ask me a question").send()

# this will execute when you send a message
@cl.on_message
async def on_message(message: cl.Message):
    agent = cl.user_session.get('agent')
    thread_id = cl.user_session.get('thread_id')

    if message.elements:
        with tempfile.TemporaryDirectory() as tmpdir:
            for elem in message.elements:
                # process all files here
                dest = os.path.join(tmpdir, elem.name)
                with open(elem.path, 'rb') as src, open(dest, 'wb') as dst:
                    dst.write(src.read())

            msg = cl.Message(content="Ingesting documents...")
            await msg.send()

            stats = rag.ingest_directory(tmpdir)
            msg.content = f"Files have been ingested. Stats: {stats}"
            await msg.update()

            return


    config = {'configurable': {'thread_id': thread_id}}
    response_msg = cl.Message(content='Thinking...')
    await response_msg.send()

    result = await agent.ainvoke({'messages':[HumanMessage(message.content)]}, config=config)
    response_msg.content = result['messages'][-1].text

    await response_msg.update()