import asyncio
from langchain_ollama import ChatOllama
from duckduckgo_search import DDGS

# 1. Setup the Brain (Ollama)
llm = ChatOllama(model="llama3.2", temperature=0.7)

# 2. A simple, custom search function that actually works
def quick_search(query):
    try:
        with DDGS() as ddgs:
            # We take the top 3 results
            results = [r['body'] for r in ddgs.text(query, max_results=3)]
            if not results:
                return "I couldn't find specific news, but I'm here to talk."
            return "\n".join(results)
    except Exception:
        return "I'm having trouble reaching the internet, but I'm still listening."

async def get_ai_response(user_text):
    # This prompt helps the AI decide whether to search or talk
    prompt = (
        f"You are a kind emotional support AI. "
        f"If the user asks for news, weather, or facts, start your reply with 'NEED_SEARCH: ' followed by the search topic. "
        f"Otherwise, just give a kind, supportive reply.\n\n"
        f"User: {user_text}"
    )
    
    response = llm.invoke(prompt)
    content = response.content

    # Logic: If the AI wants to search, we do it for them
    if "NEED_SEARCH:" in content:
        topic = content.split("NEED_SEARCH:")[1].strip()
        print(f"(Searching for: {topic}...)")
        
        info = quick_search(topic)
        
        # Give the info back to the AI for a final nice answer
        final_prompt = f"The user asked: {user_text}. I found this info: {info}. Please give a kind and helpful response."
        final_response = llm.invoke(final_prompt)
        return final_response.content
    
    return content

async def chat():
    print("\nAI: Hello. I'm here. How are you feeling today? (Type 'quit' to stop)")
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["quit", "exit", "stop"]:
            print("AI: Goodbye! Take care of yourself.")
            break

        try:
            answer = await get_ai_response(user_input)
            print(f"\nAI: {answer}")
        except Exception as e:
            print("\nAI: I'm here for you. Tell me more about what's on your mind.")

if __name__ == "__main__":
    asyncio.run(chat())
