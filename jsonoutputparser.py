from dotenv import dotenv_values
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda
from groq import Groq

config = dotenv_values(".env")
client = Groq(api_key=config["GROQ_API_KEY"])

def groq_llm(prompt):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt.to_string()}]
    )
    return response.choices[0].message.content

model = RunnableLambda(groq_llm)

parser = JsonOutputParser()

template = PromptTemplate(
    template="""
Extract information from the text below and return ONLY JSON:

{text}

Return format:
{{
  sentiment: Literal["positive", "negative"],
  "pros": ["list of pros"],
  "cons": ["list of cons"]
}}
""",
    input_variables=['text']
)

chain = template | model | parser

review = """
The phone has an amazing camera and long battery life.
But the price is too high and it's a bit heavy.
"""

result = chain.invoke({'text': review})

print(result)