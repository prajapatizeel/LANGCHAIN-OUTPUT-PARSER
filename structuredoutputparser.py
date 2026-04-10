from dotenv import dotenv_values
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from groq import Groq
from typing import TypedDict

config = dotenv_values(".env")
client = Groq(api_key=config["GROQ_API_KEY"])

def groq_llm(prompt):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt.to_string()}],
        temperature=0
    )
    return response.choices[0].message.content

model = RunnableLambda(groq_llm)

class Review(TypedDict):
    team: str
    batting: str
    bowling: str

template = PromptTemplate(
    template="""
Extract the following information.

Return ONLY JSON:

{{
  "team": "...",
  "batting": "strong or weak",
  "bowling": "good or poor"
}}

Text:
{text}
""",
    input_variables=["text"]
)

chain = template | model

review = """
RCB played an aggressive batting innings with Virat Kohli scoring well.
However, their bowling performance was poor and they conceded too many runs.
"""

result = chain.invoke({'text': review})

print(result)