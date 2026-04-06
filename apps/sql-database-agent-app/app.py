# BUSINESS SCIENCE
# SQL Database Agent App
# -----------------------

# This app is designed to help you query your SQL database and return data frames that you can interactively inspect and download.

# Imports
# !pip install git+https://github.com/business-science/ai-data-science-team.git --upgrade

import streamlit as st
import sqlalchemy as sql
import pandas as pd

from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_openai import ChatOpenAI

from ai_data_science_team.agents import SQLDatabaseAgent

# * APP INPUTS ----

# MODIFY THIS TO YOUR DATABASE PATH IF YOU WANT TO USE A DIFFERENT DATABASE
DB_OPTIONS = {
    "Northwind Database": "sqlite:///data/northwind.db",
}

MODEL_LIST = ['gpt-4o-mini', 'gpt-4o']

TITLE = "Your SQL Database Agent"

# * STREAMLIT APP SETUP ----

st.set_page_config(page_title=TITLE, page_icon="📊", )
st.title(TITLE)

st.markdown("""
Welcome to the SQL Database Agent. This AI agent is designed to help you query your SQL database and return data frames that you can interactively inspect and download.
""")

with st.expander("Example Questions", expanded=False):
    st.write(
        """
        - What tables exist in the database?
        - What are the first 10 rows in the territory table?
        - Aggregate sales for each territory. 
        - Aggregate sales by month for each territory.
        """
    )

# * STREAMLIT APP SIDEBAR ----

# Database Selection

db_option = st.sidebar.selectbox(
    "Select a Database",
    list(DB_OPTIONS.keys()),
)

st.session_state["PATH_DB"] = DB_OPTIONS.get(db_option)


# Cache the DB engine so it's created once per session (prevents connection leaks)
@st.cache_resource
def get_db_connection(db_path: str):
    """Create and cache a SQLAlchemy engine + connection for the session."""
    engine = sql.create_engine(db_path)
    return engine.connect()


try:
    conn = get_db_connection(st.session_state["PATH_DB"])
except Exception as db_err:
    st.error(f"Could not connect to database: {db_err}")
    st.stop()

# ---------------------------
# LLM PROVIDER SELECTION (OpenAI / Groq / Ollama)
# ---------------------------

# Initialize session state defaults
if "OPENAI_API_KEY" not in st.session_state:
    st.session_state["OPENAI_API_KEY"] = ""
if "API_KEY_VALID" not in st.session_state:
    st.session_state["API_KEY_VALID"] = False

# --- Provider selector ---
st.sidebar.header("🧠 AI Model Provider", divider=True)
provider = st.sidebar.selectbox(
    "Choose AI Provider",
    ["OpenAI (paid)", "Groq (free tier)", "Ollama (free, local)"],
    index=0,
    help="Select your AI provider. Groq and Ollama are free alternatives to OpenAI."
)

if provider == "OpenAI (paid)":
    OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o"]
    st.sidebar.header("OpenAI API Key")
    _current_key = st.sidebar.text_input("API Key", type="password", help="Your OpenAI API key (starts with sk-...)")
    if _current_key != st.session_state.get("OPENAI_API_KEY", ""):
        st.session_state["OPENAI_API_KEY"] = _current_key
        st.session_state["API_KEY_VALID"] = False
    
    if st.session_state["OPENAI_API_KEY"]:
        if not st.session_state.get("API_KEY_VALID", False):
            try:
                from openai import OpenAI as _OAI
                _OAI(api_key=st.session_state["OPENAI_API_KEY"]).models.list()
                st.session_state["API_KEY_VALID"] = True
                st.success("✅ OpenAI API Key is valid!")
            except Exception as e:
                st.session_state["API_KEY_VALID"] = False
                st.error(f"Invalid API Key: {e}")
        else:
            st.success("✅ OpenAI API Key is valid!")
    else:
        st.info("🔑 Please enter your OpenAI API Key to proceed.")
        st.stop()
    model_option = st.sidebar.selectbox("Model", OPENAI_MODELS, index=0)
    llm = ChatOpenAI(model=model_option, api_key=st.session_state["OPENAI_API_KEY"])

elif provider == "Groq (free tier)":
    GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"]
    st.sidebar.header("Groq API Key (Free)")
    groq_key = st.sidebar.text_input("Groq API Key", type="password", help="Your free Groq API key (starts with gsk_...)")
    if not groq_key:
        st.info("🔑 Please enter your free Groq API Key to proceed.")
        st.stop()
    model_option = st.sidebar.selectbox("Model", GROQ_MODELS, index=0)
    try:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=model_option,
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
        )
        st.success("✅ Groq is ready!")
    except Exception as e:
        st.error(f"Could not connect to Groq: {e}")
        st.stop()

else:  # Ollama
    OLLAMA_MODELS = ["llama3.2", "llama3.1", "mistral", "gemma2"]
    st.sidebar.header("🦙 Ollama (Local)")
    ollama_url = st.sidebar.text_input("Ollama URL", value="http://localhost:11434")
    model_option = st.sidebar.selectbox("Model", OLLAMA_MODELS, index=0)
    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=model_option, base_url=ollama_url)
        st.success(f"✅ Ollama ready! ({model_option})")
    except Exception as e:
        st.error(f"Could not connect to Ollama: {e}")
        st.stop()

# * STREAMLIT 

# Set up memory
msgs = StreamlitChatMessageHistory(key="langchain_messages")
if len(msgs.messages) == 0:
    msgs.add_ai_message("How can I help you?")

# Initialize dataframe storage in session state
if "dataframes" not in st.session_state:
    st.session_state.dataframes = []

# Function to display chat messages including Plotly charts and dataframes
def display_chat_history():
    for i, msg in enumerate(msgs.messages):
        with st.chat_message(msg.type):
            if "DATAFRAME_INDEX:" in msg.content:
                df_index = int(msg.content.split("DATAFRAME_INDEX:")[1])
                st.dataframe(st.session_state.dataframes[df_index])
            else:
                st.write(msg.content)

# Render current messages from StreamlitChatMessageHistory
display_chat_history()

# Create the SQL Database Agent
sql_db_agent = SQLDatabaseAgent(
    model = llm,
    connection=conn,
    n_samples=1,
    log = False,
    bypass_recommended_steps=True,
)


if st.session_state["PATH_DB"] and (question := st.chat_input("Enter your question here:", key="query_input")):
    
    if provider == "OpenAI (paid)" and not st.session_state.get("OPENAI_API_KEY"):
        st.error("Please enter your OpenAI API Key to proceed.")
        st.stop()
    
    with st.spinner("Thinking..."):
        
        st.chat_message("human").write(question)
        msgs.add_user_message(question)
        
        # Run the agent synchronously to avoid asyncio/Tornado event loop conflicts
        error_occured = False
        try: 
            print(st.session_state["PATH_DB"])
            sql_db_agent.invoke_agent(user_instructions=question)
            result = sql_db_agent
        except Exception as e:
            error_occured = True
            print(f"SQL Agent error: {e}")
            # Show a safe generic message to the user (do not expose internal errors)
            response_text = (
                "I'm sorry. I am having difficulty answering that question. "
                "You can try providing more details and I'll do my best to provide an answer."
            )
            msgs.add_ai_message(response_text)
            st.chat_message("ai").write(response_text)
            st.error("An error occurred while processing your request. Check server logs for details.")
        
        # Generate the Results
        if not error_occured:
            
            sql_query = result.get_sql_query_code()
            response_df = result.get_data_sql()
            
            if sql_query:
                
                # Store the SQL
                response_1 = f"### SQL Results:\n\nSQL Query:\n\n```sql\n{sql_query}\n```\n\nResult:"
                
                # Store the forecast df and keep its index
                df_index = len(st.session_state.dataframes)
                st.session_state.dataframes.append(response_df)

                # Store response
                msgs.add_ai_message(response_1)
                msgs.add_ai_message(f"DATAFRAME_INDEX:{df_index}")
                
                # Write Results
                st.chat_message("ai").write(response_1)
                st.dataframe(response_df)
        
