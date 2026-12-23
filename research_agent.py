
import os
import json

from typing import Type

from pydantic import BaseModel, Field

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool

from ddgs import DDGS


# =====================================
# 1. DuckDuckGo Search Tool
# =====================================

class SearchInput(BaseModel):
    query: str = Field(
        description="The search query to find relevant research information."
    )


class DuckDuckGoSearchTool(BaseTool):
    name: str = "DuckDuckGo Web Search"

    description: str = (
        "Search the internet using DuckDuckGo. "
        "Use this tool to find relevant information, "
        "facts, and reliable sources for research."
    )

    args_schema: Type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:

        try:
            search = DDGS(timeout=15)

            results = search.text(
                query,
                max_results=6,
                backend="duckduckgo"
            )

            if not results:
                return "No search results were found."

            return json.dumps(
                results,
                ensure_ascii=False,
                indent=2
            )

        except Exception as error:
            return f"Search error: {str(error)}"


# =====================================
# 2. Create Groq LLM
# =====================================

def create_research_crew(topic: str):

    groq_api_key = os.getenv("GROQ_API_KEY")

    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. "
            "Please configure your Streamlit secrets."
        )

    llm = LLM(
        model="groq/openai/gpt-oss-120b",
        api_key=groq_api_key,
        temperature=0.2,
        max_tokens=6000
    )

    # =====================================
    # 3. Create Search Tool
    # =====================================

    search_tool = DuckDuckGoSearchTool()

    # =====================================
    # 4. Create Single AI Agent
    # =====================================

    researcher = Agent(

        role="Senior Research Analyst",

        goal=(
            "Conduct comprehensive research on the given topic "
            "using internet search and produce a well-structured, "
            "accurate and informative research report."
        ),

        backstory=(
            "You are an experienced academic research analyst. "
            "You specialize in finding information, analyzing "
            "different sources, identifying important facts, "
            "and writing professional research reports."
        ),

        llm=llm,

        tools=[search_tool],

        verbose=False,

        allow_delegation=False,

        max_iter=6

    )

    # =====================================
    # 5. Create Research Task
    # =====================================

    research_task = Task(

        description=f"""
        Conduct detailed research on the following topic:

        TOPIC: {topic}

        Instructions:

        1. Search the internet using DuckDuckGo.
        2. Find relevant and useful information.
        3. Use multiple search queries if necessary.
        4. Analyze the collected information.
        5. Identify important facts and findings.
        6. Do not invent facts, statistics, or references.
        7. Include source URLs wherever available.
        8. Clearly distinguish established facts from
           opinions or uncertain claims.

        Write a professional research report in Markdown.

        Follow this structure:

        # Research Report: {topic}

        ## 1. Executive Summary

        ## 2. Introduction

        ## 3. Background

        ## 4. Main Research Findings

        ## 5. Detailed Analysis

        ## 6. Benefits and Opportunities

        ## 7. Challenges and Limitations

        ## 8. Future Trends

        ## 9. Conclusion

        ## 10. References

        The report should be informative, readable,
        well-organized and suitable for students and
        general readers.

        Only include sections that are relevant to the topic.
        """,

        expected_output=(
            "A comprehensive Markdown research report "
            "with clear headings, detailed analysis, "
            "conclusions and clickable source URLs."
        ),

        agent=researcher

    )

    # =====================================
    # 6. Create Crew
    # =====================================

    research_crew = Crew(

        agents=[researcher],

        tasks=[research_task],

        process=Process.sequential,

        verbose=False

    )

    return research_crew
