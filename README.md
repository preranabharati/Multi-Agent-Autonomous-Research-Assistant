# Multi-Agent Autonomous Research Assistant

An agentic system with multi-step reasoning and tool integration, autonomously executing complex research workflows from natural language prompts. Built with LangGraph, LangChain, Python, and OpenAI.

## Features

- **Multi-Agent Workflow**: Planner, Researcher, and Writer agents collaborate using LangGraph
- **Tool Integration**: Web search (DuckDuckGo) and code execution (Python REPL) capabilities
- **Interactive Interface**: Simple command-line interface for entering research queries
- **Autonomous Reasoning**: Breaks down complex questions into manageable research tasks
- **Comprehensive Reporting**: Generates detailed research reports with findings and conclusions

## Project Structure

```
multi-agent-research-assistant/
├── main.py          # Main application entry point
├── requirements.txt # Python dependencies
├── .env             # Environment variables (API keys)
└── README.md        # This file
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- OpenAI API key
- Internet connection (for web search)

### Installation

1. **Clone or download this repository**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Unix/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   - Copy the `.env` file (or create one) and add your OpenAI API key:
     ```
     OPENAI_API_KEY=your_openai_api_key_here
     ```
   - Alternatively, set the `OPENAI_API_KEY` environment variable directly.

## Usage

Run the application:

```bash
python main.py
```

Follow the prompts to enter your research question. The system will:

1. **Plan**: Break down your question into specific research tasks
2. **Research**: Use web search to gather information for each task
3. **Write**: Synthesize findings into a comprehensive report

Example query:
```
What are the latest advancements in quantum computing and their potential applications?
```

## How It Works

### Agents

1. **Planner Agent**: Analyzes the user's query and creates a research plan with specific tasks
2. **Researcher Agent**: Executes each research task using available tools (web search, code execution)
3. **Writer Agent**: Combines all research findings into a coherent, well-structured report

### Tools

- **Web Search**: Leverages DuckDuckGo to find current information on topics
- **Code Execution**: Python REPL for performing calculations, data analysis, or running simulations

### Workflow

The system uses LangGraph to orchestrate the agents in a stateful workflow:
1. Start with the Planner to create tasks
2. For each task, run the Researcher to gather information
3. After all tasks are researched, pass results to the Writer
4. Generate and display the final report

## Customization

### Adding More Tools

To extend the system with additional tools:
1. Import the desired tool from LangChain (e.g., Wikipedia, Arxiv, specialized APIs)
2. Initialize the tool in `main.py`
3. Modify the `researcher` function to incorporate the new tool when appropriate

### Adjusting Model Parameters

Change the LLM model or temperature in `main.py`:
```python
llm = ChatOpenAI(model="gpt-4", temperature=0.7)
```

### Modifying the Workflow

Adjust the LangGraph in `create_research_graph()`:
- Add more nodes (e.g., fact-checker, editor)
- Change the conditional logic between nodes
- Implement parallel research execution

## Requirements

See `requirements.txt` for exact versions. Core dependencies:
- `langgraph`: For building the agent workflow
- `langchain`: Core framework for LLM applications
- `langchain-openai`: OpenAI integration
- `langchain-community`: Community integrations (including DuckDuckGo search)
- `langchain-experimental`: Experimental features (including Python REPL)
- `duckduckgo-search`: DuckDuckGo search wrapper
- `openai`: OpenAI API client
- `python-dotenv`: Environment variable management

## Notes

- The system is designed for educational and research purposes
- Web search results depend on DuckDuckGo's availability and coverage
- Code execution is performed in a controlled environment but should be used with caution
- For production use, consider adding error handling, rate limiting, and more robust security measures

## Troubleshooting

- **API Key Errors**: Ensure your OpenAI API key is valid and has sufficient credits
- **Network Issues**: Verify internet connectivity for web search functionality
- **Dependency Conflicts**: Try creating a fresh virtual environment if installation issues occur

## License

This project is provided for educational use. Feel free to adapt and extend it for your research needs.

---
*Built with LangGraph, LangChain, and OpenAI*