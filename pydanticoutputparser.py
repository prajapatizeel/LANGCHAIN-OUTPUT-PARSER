from dotenv import dotenv_values
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableLambda
from groq import Groq
from pydantic import BaseModel, Field
from typing import Literal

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

class FashionItem(BaseModel):

    item_name: str = Field(description='Name of the fashion item')
    category: Literal["casual", "formal"] = Field(description='Type of clothing')
    price_range: str = Field(description='Price category (low, medium, high)')

parser = PydanticOutputParser(pydantic_object=FashionItem)

template = PromptTemplate(
    template="""
Generate details of a {type} fashion item.

{format_instruction}
""",
    input_variables=['type'],
    partial_variables={
        'format_instruction': parser.get_format_instructions()
    }
)

chain = template | model | parser

final_result = chain.invoke({'type': 'casual'})

print(final_result)