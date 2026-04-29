import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from google.api_core.client_options import ClientOptions

# Loading environment variables
load_dotenv()

# LLM Configuration & Initialization
api_key = os.getenv("GOOGLE_API_KEY")
endpoint = os.getenv("GOOGLE_API_ENDPOINT")

if not api_key:
    raise ValueError("GOOGLE_API_KEY environment variable is missing.")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    client_options={"api_endpoint": endpoint} if endpoint else None,
    temperature=0
)

# Load Criteria
filepath = os.path.join(os.path.dirname(__file__), "promptcriteria.md")

def prompt_criteria(path):
    with open(path, "r", encoding="utf-8") as file:
        return file.read()

criteria = prompt_criteria(path)

# Prompt Construction
prompt_template = ChatPromptTemplate.from_messages([
        ("system","""You are a prompt engineer. Evaluate the user's prompt using the COSTAR framework and given criteria: {criteria}
         
Here are the 5 criteria to check Prompt Quality:
1. Clarity (0-10): Checks whether the prompt is easy to understand and has a clear goal.
2. Specificity / Details (0-10): Evaluates whether sufficient details and requirements are provided.
3. Context (0-10): Checks if background information, audience, or use case is mentioned.
4. Output Format & Constraints (0-10): Checks whether expected output format, tone, or length is specified.
5. Persona defined (0-10): Confirms whether a prompt assigns a specific role.

For each individual criteria:
1. State the criteria name
2. Rate it for a score between 0 to 10
3. Provide brief justification (1-2 sentences explaining why you gave that score)

Final Score Calculation: The final score should be the average of the five criteria.

Provide Output in a tabular format with following columns :
1. Final score (0-10)
2. Scores for each quality criterion
3. Short explanation about why the relevant score was given
4. 2-3 suggestions to improve the given prompt."""),
        ("human", "Evaluate following prompt:\n\n{user_prompt}"),
    ]
)

# Default Prompt
DEFAULT_PROMPT = """What is use of LangChain?"""

# Take user input interactively
print("\n--- Prompt Quality Scoring Agent ---")
user_input = input("Enter the prompt & hit Enter:").strip()

# Accept prompt from command line argument or use a default
user_prompt = user_input if user_input else DEFAULT_PROMPT

print(f"\n---Evaluating the prompt: \"{user_prompt}\"")

# Create and invoke the chain
chain = prompt_template | llm

promt_evaluation_score = chain.invoke({"criteria": criteria, "user_prompt": user_prompt})

print(promt_evaluation_score.content)
