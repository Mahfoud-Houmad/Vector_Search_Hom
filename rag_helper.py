from google import genai
from google.genai import types

INSTRUCTIONS = """
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
"""

USER_PROMPT_TEMPLATE = """
Question:
{question}

Context:
{context}
"""

gemini_client = genai.Client()

class RAGBase:
  def __init__(self, index, llm_client= gemini_client, instructions = INSTRUCTIONS, prompt_template = USER_PROMPT_TEMPLATE, course = 'llm-zoomcamp', model = 'gemini-3.1-flash-lite'):
      self.index = index 
      self.instructions = instructions
      self.prompt_template = prompt_template
      self.course = course
      self.model = model
      self.llm_client = llm_client
      
  def search(self , query , num_results = 5):
      boost_dict = {'question' : 2.0  , 'section' : 0.5}
      filter_dict = {'course' : self.course} 
      
      return self.index.search(
      query, 
      boost_dict = boost_dict,
      filter_dict= filter_dict,
      num_results=num_results
    )

  def build_context(self, search_results):
      lines = []

      for doc in search_results:
          lines.append(doc["section"])
          lines.append("Q: " + doc["question"])
          lines.append("A: " + doc["answer"])
          lines.append("")

      return "\n".join(lines).strip()

  def build_prompt(self, query, search_results):
      context = self.build_context(search_results)
      prompt = self.prompt_template.format(
          question=query,
          context=context
      )
      return prompt.strip()

  def llm(self, query):
      response = self.llm_client.models.generate_content(
          model=self.model,
          contents= query,
          config= types.GenerateContentConfig(
              system_instruction= self.instructions
          )
      )
      return response.text

  def rag(self, query):
      search_results = self.search(query)
      prompt = self.build_prompt(query, search_results)
      answer = self.llm(prompt)
      return answer