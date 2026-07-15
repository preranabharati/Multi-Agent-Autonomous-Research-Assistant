import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_experimental.utilities import PythonREPL
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Union, Any
import operator

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# Initialize tools
search_tool = DuckDuckGoSearchRun()
python_repl = PythonREPL()

# Define the state for our graph
class AgentState(TypedDict):
    query: str
    tasks: List[str]
    current_task: str
    research_results: List[str]
    final_report: str
    # For iterative processing
    task_index: int

# Node 1: Planner - breaks down the query into research tasks
def planner(state: AgentState) -> AgentState:
    """Break down the user query into specific research tasks."""
    prompt = ChatPromptTemplate.from_template(
        """You are a research planner. Given a research query, break it down into 3-5 specific research tasks that need to be investigated to comprehensively answer the question.

        Query: {query}

        Return a numbered list of tasks, one per line."""
    )
    chain = prompt | llm | StrOutputParser()
    tasks_text = chain.invoke({"query": state["query"]})
    # Parse the numbered list into a list of strings
    tasks = [line.strip() for line in tasks_text.split('\n') if line.strip() and any(char.isdigit() for char in line[:2])]
    # If parsing fails, fall back to splitting by newline
    if not tasks:
        tasks = [task.strip() for task in tasks_text.split('\n') if task.strip()]
    # Limit to 5 tasks max
    tasks = tasks[:5]
    return {
        **state,
        "tasks": tasks,
        "task_index": 0,
        "research_results": []
    }

# Node 2: Researcher - conducts research for a single task
def researcher(state: AgentState) -> AgentState:
    """Research the current task using available tools."""
    if state["task_index"] >= len(state["tasks"]):
        return state  # All tasks completed

    current_task = state["tasks"][state["task_index"]]

    # Use search tool to gather information
    try:
        search_results = search_tool.run(current_task)
    except Exception as e:
        search_results = f"Error searching: {str(e)}"

    # Optionally, we could use PythonREPL for calculations or data analysis
    # For simplicity, we'll just use search in this example
    # In a more advanced version, we could check if the task involves calculations

    # Update research results
    new_results = state["research_results"] + [f"Task: {current_task}\nFindings: {search_results}"]

    return {
        **state,
        "current_task": current_task,
        "research_results": new_results,
        "task_index": state["task_index"] + 1
    }

# Node 3: Writer - synthesizes research results into a final report
def writer(state: AgentState) -> AgentState:
    """Write a comprehensive research report based on all research results."""
    if not state["research_results"]:
        return {**state, "final_report": "No research conducted."}

    # Combine all research results
    combined_results = "\n\n---\n\n".join(state["research_results"])

    prompt = ChatPromptTemplate.from_template(
        """You are a technical writer. Create a comprehensive research report based on the following research findings.

        Original Query: {query}

        Research Findings:
        {research_results}

        Please provide:
        1. Executive Summary
        2. Detailed Findings (organized by topic)
        3. Conclusion
        4. References (if applicable)

        Write in a clear, professional tone."""
    )
    chain = prompt | llm | StrOutputParser()
    report = chain.invoke({
        "query": state["query"],
        "research_results": combined_results
    })

    return {
        **state,
        "final_report": report
    }

# Define the graph
def create_research_graph():
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("planner", planner)
    workflow.add_node("researcher", researcher)
    workflow.add_node("writer", writer)

    # Set entry point
    workflow.set_entry_point("planner")

    # Add edges
    workflow.add_edge("planner", "researcher")
    workflow.add_conditional_edges(
        "researcher",
        # Check if we have more tasks to research
        lambda state: "researcher" if state["task_index"] < len(state["tasks"]) else "writer",
        {
            "researcher": "researcher",
            "writer": "writer"
        }
    )
    workflow.add_edge("writer", END)

    return workflow.compile()

# Main application
def main():
    print("=== Multi-Agent Autonomous Research Assistant ===")
    print("Powered by LangGraph, LangChain, and OpenAI")
    print()

    # Initialize the graph
    research_graph = create_research_graph()

    while True:
        try:
            query = input("\nEnter your research question (or 'quit' to exit): ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if not query:
                print("Please enter a valid question.")
                continue

            print("\n🔍 Starting research process...")

            # Initialize state
            initial_state = {
                "query": query,
                "tasks": [],
                "current_task": "",
                "research_results": [],
                "final_report": "",
                "task_index": 0
            }

            # Run the graph
            final_state = research_graph.invoke(initial_state)

            # Display results
            print("\n" + "="*50)
            print("RESEARCH COMPLETE")
            print("="*50)
            print(f"\nQuery: {final_state['query']}")
            print(f"\nResearch Tasks Identified ({len(final_state['tasks'])}):")
            for i, task in enumerate(final_state['tasks'], 1):
                print(f"  {i}. {task}")

            print("\n📋 Research Report:")
            print("-" * 50)
            print(final_state['final_report'])
            print("-" * 50)

        except KeyboardInterrupt:
            print("\n\nOperation cancelled by user.")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {str(e)}")
            print("Please check your API key and internet connection.")

if __name__ == "__main__":
    main()