from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt4o",
    base_url="http://localhost:8000/v1",
    openai_api_key="dummy-key",
)

if __name__ == "__main__":
    response = llm.invoke("what is google ADX?")
    print(response.content)
