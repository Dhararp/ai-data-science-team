# BUSINESS SCIENCE
# Exploratory Data Analysis (EDA) Copilot App
# -----------------------

# This app helps you search for data and produces exploratory analysis reports.

# Imports
# !pip install git+https://github.com/business-science/ai-data-science-team.git --upgrade

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
from pathlib import Path
import html

from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_openai import ChatOpenAI

from ai_data_science_team.ds_agents import EDAToolsAgent
from ai_data_science_team.utils.matplotlib import matplotlib_from_base64
from ai_data_science_team.utils.plotly import plotly_from_dict

# Helpers


def render_report_iframe(
    report_src, src_type="url", height=620, title="Interactive Report"
):
    """
    Render a report iframe with expandable fullscreen functionality.

    Parameters:
    ----------
    report_src : str
        Either the URL of the report (for src_type='url') or the raw HTML (for src_type='html').

    src_type : str
        Type of the source: 'url' or 'html'.

    height : int
        Height of the iframe component.
    """

    if src_type == "html":
        iframe_src = f'srcdoc="{html.escape(report_src, quote=True)}"'
    else:
        iframe_src = f'src="{report_src}"'

    # Sanitize title to prevent XSS injection via the <title> tag
    safe_title = html.escape(title)

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>{safe_title}</title>
        <style>
            body, html {{
                margin: 0;
                padding: 0;
                height: 100%;
            }}
            #iframe-container {{
                position: relative;
                width: 100%;
                height: {height}px;
            }}
            #myIframe {{
                width: 100%;
                height: 100%;
                border: none;
            }}
            #fullscreen-btn {{
                position: absolute;
                top: 10px;
                right: 10px;
                z-index: 1000;
                padding: 8px 12px;
                background-color: #007bff;
                color: white;
                border: none;
                border-radius: 4px;
                cursor: pointer;
            }}
        </style>
    </head>
    <body>
        <div id="iframe-container">
            <button id="fullscreen-btn" onclick="toggleFullscreen()">Full Screen</button>
            <iframe id="myIframe" {iframe_src} allowfullscreen></iframe>
        </div>
        <script>
            function toggleFullscreen() {{
                var container = document.getElementById("iframe-container");
                if (!document.fullscreenElement) {{
                    container.requestFullscreen().catch(err => {{
                        alert("Error attempting to enable full-screen mode: " + err.message);
                    }});
                    document.getElementById("fullscreen-btn").innerText = "Exit Full Screen";
                }} else {{
                    document.exitFullscreen();
                    document.getElementById("fullscreen-btn").innerText = "Full Screen";
                }}
            }}
            document.addEventListener('fullscreenchange', () => {{
                if (!document.fullscreenElement) {{
                    document.getElementById("fullscreen-btn").innerText = "Full Screen";
                }}
            }});
        </script>
    </body>
    </html>
    """
    components.html(html_code, height=height, scrolling=True)


# =============================================================================
# SIDEBAR: LLM PROVIDER SELECTION (OpenAI / Groq / Ollama)
# =============================================================================

# Initialize session state defaults
if "DATA_RAW" not in st.session_state:
    st.session_state["DATA_RAW"] = None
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
    st.sidebar.markdown("""
    Don't have a key? [Get one here →](https://platform.openai.com/api-keys)
    """)
    _current_key = st.sidebar.text_input("API Key", type="password",
        help="Your OpenAI API key (starts with sk-...)")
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
    st.sidebar.markdown("""
    Groq is **FREE** with a generous daily limit.
    1. Go to [console.groq.com](https://console.groq.com)
    2. Sign up (free)
    3. Create an API key
    4. Paste it below
    """)
    groq_key = st.sidebar.text_input("Groq API Key", type="password",
        help="Your free Groq API key (starts with gsk_...)")
    if not groq_key:
        st.info("🔑 Please enter your free Groq API Key to proceed. Sign up at [console.groq.com](https://console.groq.com)")
        st.stop()
    model_option = st.sidebar.selectbox("Model", GROQ_MODELS, index=0)
    try:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=model_option,
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
        )
        st.success("✅ Groq is ready! (Free tier)")
    except Exception as e:
        st.error(f"Could not connect to Groq: {e}")
        st.stop()

else:  # Ollama — 100% free, runs locally
    OLLAMA_MODELS = ["llama3.2", "llama3.1", "mistral", "gemma2", "qwen2.5", "phi3"]
    st.sidebar.header("🦙 Ollama (100% Free, Local)")
    st.sidebar.markdown("""
    Ollama runs AI models **on your own computer** for free.
    1. Install: [ollama.com/download](https://ollama.com/download)
    2. Run in terminal: `ollama pull llama3.2`
    3. Select the model below and start chatting!
    """)
    ollama_url = st.sidebar.text_input("Ollama URL", value="http://localhost:11434",
        help="URL where Ollama is running. Default is http://localhost:11434")
    model_option = st.sidebar.selectbox("Model", OLLAMA_MODELS, index=0,
        help="Make sure you have pulled this model first: ollama pull model-name")
    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=model_option, base_url=ollama_url)
        st.success(f"✅ Ollama ready! Using model: {model_option}")
    except Exception as e:
        st.error(f"Could not connect to Ollama: {e}. Make sure Ollama is running.")
        st.stop()


# =============================================================================
# CHAT MESSAGE HISTORY AND ARTIFACT STORAGE
# =============================================================================

msgs = StreamlitChatMessageHistory(key="langchain_messages")
if len(msgs.messages) == 0:
    msgs.add_ai_message("How can I help you?")

if "chat_artifacts" not in st.session_state:
    st.session_state["chat_artifacts"] = {}


def display_chat_history():
    """
    Renders the entire chat history along with any artifacts attached to messages.
    Artifacts (e.g., plots, dataframes, Sweetviz reports) are rendered inside expanders.
    """
    for i, msg in enumerate(msgs.messages):
        with st.chat_message(msg.type):
            st.write(msg.content)
            if (
                "chat_artifacts" in st.session_state
                and i in st.session_state["chat_artifacts"]
            ):
                for artifact in st.session_state["chat_artifacts"][i]:
                    with st.expander(artifact["title"], expanded=True):
                        if artifact["render_type"] == "dataframe":
                            st.dataframe(artifact["data"])
                        elif artifact["render_type"] == "matplotlib":
                            st.pyplot(artifact["data"])
                        elif artifact["render_type"] == "plotly":
                            st.plotly_chart(artifact["data"])
                        elif artifact["render_type"] == "sweetviz":
                            report_file = artifact["data"].get("report_file")
                            report_html = artifact["data"].get("report_html")
                            if not report_html:
                                try:
                                    if report_file:
                                        file_path = Path(report_file).resolve()
                                        safe_dir = Path.cwd().resolve()
                                        if not str(file_path).startswith(str(safe_dir)):
                                            raise Exception("Path boundary violation.")
                                        if file_path.suffix.lower() != ".html":
                                            raise Exception("Invalid file extension.")
                                        with open(file_path, "r", encoding="utf-8") as f:
                                            report_html = f.read()
                                    else:
                                        raise Exception("No report file provided.")
                                except Exception as e:
                                    st.error(f"Could not open report: {e}")
                                    report_html = "<h1>Report not found</h1>"

                            render_report_iframe(
                                report_html,
                                src_type="html",
                                height=620,
                                title="Sweetviz Report",
                            )
                        elif artifact["render_type"] == "dtale":
                            dtale_url = artifact["data"].get("dtale_url", "")
                            if str(dtale_url).startswith("http://") or str(dtale_url).startswith("https://"):
                                render_report_iframe(
                                    dtale_url,
                                    src_type="url",
                                    height=620,
                                    title="Dtale Report",
                                )
                            else:
                                st.error("Invalid Dtale URL returned.")

                        else:
                            st.write("Artifact of unknown type.")


# =============================================================================
# PROCESS AGENTS AND ARTIFACTS
# =============================================================================


def process_exploratory(question: str, llm, data: pd.DataFrame) -> dict:
    """
    Initializes and calls the EDA agent using the provided question and data.
    Processes any returned artifacts (plots, dataframes, etc.) and returns a result dict.
    """
    eda_agent = EDAToolsAgent(
        llm,
        invoke_react_agent_kwargs={"recursion_limit": 10},
    )

    question += " Don't return hyperlinks to files in the response."

    eda_agent.invoke_agent(
        user_instructions=question,
        data_raw=data,
    )

    tool_calls = eda_agent.get_tool_calls()
    ai_message = eda_agent.get_ai_message(markdown=False)
    artifacts = eda_agent.get_artifacts(as_dataframe=False)

    result = {
        "ai_message": ai_message,
        "tool_calls": tool_calls,
        "artifacts": artifacts,
    }

    if tool_calls:
        last_tool_call = tool_calls[-1]
        result["last_tool_call"] = last_tool_call
        tool_name = last_tool_call

        print(f"Tool Name: {tool_name}")

        if tool_name == "explain_data":
            result["explanation"] = ai_message

        elif tool_name == "describe_dataset":
            if artifacts and isinstance(artifacts, dict) and "describe_df" in artifacts:
                try:
                    df = pd.DataFrame(artifacts["describe_df"])
                    result["describe_df"] = df
                except Exception as e:
                    st.error(f"Error processing describe_dataset artifact: {e}")

        elif tool_name == "visualize_missing":
            if artifacts and isinstance(artifacts, dict):
                try:
                    matrix_fig = matplotlib_from_base64(artifacts.get("matrix_plot"))
                    bar_fig = matplotlib_from_base64(artifacts.get("bar_plot"))
                    heatmap_fig = matplotlib_from_base64(artifacts.get("heatmap_plot"))
                    result["matrix_plot_fig"] = matrix_fig[0]
                    result["bar_plot_fig"] = bar_fig[0]
                    result["heatmap_plot_fig"] = heatmap_fig[0]
                except Exception as e:
                    st.error(f"Error processing visualize_missing artifact: {e}")

        elif tool_name == "generate_correlation_funnel":
            if artifacts and isinstance(artifacts, dict):
                if "correlation_data" in artifacts:
                    try:
                        corr_df = pd.DataFrame(artifacts["correlation_data"])
                        result["correlation_data"] = corr_df
                    except Exception as e:
                        st.error(f"Error processing correlation_data: {e}")
                if "plotly_figure" in artifacts:
                    try:
                        corr_plotly = plotly_from_dict(artifacts["plotly_figure"])
                        result["correlation_plotly"] = corr_plotly
                    except Exception as e:
                        st.error(
                            f"Error processing correlation funnel Plotly figure: {e}"
                        )

        elif tool_name == "generate_sweetviz_report":
            if artifacts and isinstance(artifacts, dict):
                result["report_file"] = artifacts.get("report_file")
                result["report_html"] = artifacts.get("report_html")

        elif tool_name == "generate_dtale_report":
            if artifacts and isinstance(artifacts, dict):
                result["dtale_url"] = artifacts.get("dtale_url")

        else:
            if artifacts and isinstance(artifacts, dict):
                if "plotly_figure" in artifacts:
                    try:
                        plotly_fig = plotly_from_dict(artifacts["plotly_figure"])
                        result["plotly_fig"] = plotly_fig
                    except Exception as e:
                        st.error(f"Error processing Plotly figure: {e}")
                if "plot_image" in artifacts:
                    try:
                        fig = matplotlib_from_base64(artifacts["plot_image"])
                        result["matplotlib_fig"] = fig
                    except Exception as e:
                        st.error(f"Error processing matplotlib image: {e}")
                if "dataframe" in artifacts:
                    try:
                        df = pd.DataFrame(artifacts["dataframe"])
                        result["dataframe"] = df
                    except Exception as e:
                        st.error(f"Error converting artifact to dataframe: {e}")
    else:
        result["plain_response"] = ai_message

    return result


# =============================================================================
# MAIN INTERACTION: GET USER QUESTION AND HANDLE RESPONSE
# =============================================================================

# =============================================================================
# FINAL RENDER: DISPLAY THE COMPLETE CHAT HISTORY WITH ARTIFACTS
# =============================================================================

# Render history FIRST so the user sees previous messages immediately.
# New responses generated below will be appended and shown on the same rerun.
display_chat_history()

# =============================================================================
# MAIN INTERACTION: GET USER QUESTION AND HANDLE RESPONSE
# =============================================================================

if st.session_state["DATA_RAW"] is not None:
    # Use the built-in chat input widget
    question = st.chat_input("Enter your question here:", key="query_input")
    if question:
        if not st.session_state["OPENAI_API_KEY"]:
            st.error("Please enter your OpenAI API Key to proceed.")
            st.stop()

        with st.spinner("Thinking..."):
            # Add the user's question to the message history
            msgs.add_user_message(question)
            result = process_exploratory(question, llm, st.session_state["DATA_RAW"])

            tool_name = None
            if "last_tool_call" in result:
                tool_name = result["last_tool_call"]

            # Append the AI response and (if available) tool usage info
            ai_msg = result.get("ai_message", "")
            if tool_name:
                ai_msg += f"\n\n*Tool Used: {tool_name}*"

            msgs.add_ai_message(ai_msg)

            # Build an artifact list to attach to the latest AI message
            artifact_list = []
            if "last_tool_call" in result:
                tool_name = result["last_tool_call"]
                if tool_name == "describe_dataset":
                    if "describe_df" in result:
                        artifact_list.append(
                            {
                                "title": "Dataset Description",
                                "render_type": "dataframe",
                                "data": result["describe_df"],
                            }
                        )
                elif tool_name == "visualize_missing":
                    if "matrix_plot_fig" in result:
                        artifact_list.append(
                            {
                                "title": "Missing Data Matrix",
                                "render_type": "matplotlib",
                                "data": result["matrix_plot_fig"],
                            }
                        )
                    if "bar_plot_fig" in result:
                        artifact_list.append(
                            {
                                "title": "Missing Data Bar Plot",
                                "render_type": "matplotlib",
                                "data": result["bar_plot_fig"],
                            }
                        )
                    if "heatmap_plot_fig" in result:
                        artifact_list.append(
                            {
                                "title": "Missing Data Heatmap",
                                "render_type": "matplotlib",
                                "data": result["heatmap_plot_fig"],
                            }
                        )
                elif tool_name == "generate_correlation_funnel":
                    if "correlation_data" in result:
                        artifact_list.append(
                            {
                                "title": "Correlation Data",
                                "render_type": "dataframe",
                                "data": result["correlation_data"],
                            }
                        )
                    if "correlation_plotly" in result:
                        artifact_list.append(
                            {
                                "title": "Correlation Funnel (Interactive Plotly)",
                                "render_type": "plotly",
                                "data": result["correlation_plotly"],
                            }
                        )
                elif tool_name == "generate_sweetviz_report":
                    artifact_list.append(
                        {
                            "title": "Sweetviz Report",
                            "render_type": "sweetviz",
                            "data": {
                                "report_file": result.get("report_file"),
                                "report_html": result.get("report_html"),
                            },
                        }
                    )
                elif tool_name == "generate_dtale_report":
                    artifact_list.append(
                        {
                            "title": "Dtale Interactive Report",
                            "render_type": "dtale",
                            "data": {"dtale_url": result.get("dtale_url")},
                        }
                    )

                else:
                    if "plotly_fig" in result:
                        artifact_list.append(
                            {
                                "title": "Plotly Figure",
                                "render_type": "plotly",
                                "data": result["plotly_fig"],
                            }
                        )
                    if "matplotlib_fig" in result:
                        artifact_list.append(
                            {
                                "title": "Matplotlib Figure",
                                "render_type": "matplotlib",
                                "data": result["matplotlib_fig"],
                            }
                        )
                    if "dataframe" in result:
                        artifact_list.append(
                            {
                                "title": "Dataframe",
                                "render_type": "dataframe",
                                "data": result["dataframe"],
                            }
                        )

            # Attach artifacts to the most recent AI message (so they show immediately)
            if artifact_list:
                msg_index = len(msgs.messages) - 1
                st.session_state["chat_artifacts"][msg_index] = artifact_list

        # Rerun so the updated history (including new answer) renders via display_chat_history
        st.rerun()
