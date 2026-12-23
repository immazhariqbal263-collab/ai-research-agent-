
import os
import streamlit as st

from research_agent import create_research_crew


# =====================================
# 1. Page Configuration
# =====================================

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)


# =====================================
# 2. Custom Styling
# =====================================

st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #2563eb;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
    margin-bottom: 30px;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    background-color: #2563eb;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# 3. Header
# =====================================

st.markdown(
    '<div class="title">🔬 AI Research Agent</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent research assistant powered by CrewAI and Groq'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================
# 4. Sidebar
# =====================================

with st.sidebar:

    st.title("About")

    st.write(
        """
        AI Research Agent automatically researches
        your selected topic and generates a
        professional research report.

        **Technologies:**

        - CrewAI
        - Groq GPT-OSS-120B
        - DuckDuckGo Search
        - Streamlit
        """
    )

    st.divider()

    st.caption("AI Research Agent | 2026")


# =====================================
# 5. Research Input
# =====================================

st.subheader("Start Your Research")

topic = st.text_area(
    "Enter your research topic",
    placeholder=(
        "Example: Impact of Artificial Intelligence "
        "on Education"
    ),
    height=120
)

st.caption(
    "Enter a specific topic to get more relevant research."
)


# =====================================
# 6. Generate Report
# =====================================

if st.button("🚀 Generate Research Report"):

    if not topic.strip():

        st.warning(
            "Please enter a research topic first."
        )

    elif len(topic.strip()) < 5:

        st.warning(
            "Please enter a more descriptive research topic."
        )

    else:

        try:

            with st.spinner(
                "🔍 Researching your topic... "
                "This may take a few minutes."
            ):

                # Create Crew
                crew = create_research_crew(topic.strip())

                # Execute Research
                result = crew.kickoff()

                # Get Final Report
                report = result.raw

            if report:

                st.success(
                    "Your research report has been generated!"
                )

                st.divider()

                st.subheader("📄 Research Report")

                st.markdown(report)

                # Download Report
                st.download_button(

                    label="⬇️ Download Report",

                    data=report,

                    file_name="research_report.md",

                    mime="text/markdown",

                    use_container_width=True

                )

            else:

                st.error(
                    "The agent did not generate a report. "
                    "Please try again."
                )

        except Exception as error:

            st.error(
                "Something went wrong while generating "
                "your research report."
            )

            with st.expander("Technical error details"):

                st.code(str(error))


# =====================================
# 7. Footer
# =====================================

st.divider()

st.markdown(
    "<center>Built with ❤️ using CrewAI, Groq and Streamlit</center>",
    unsafe_allow_html=True
)
