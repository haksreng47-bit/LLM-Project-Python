
from rag_chatbot import RagChatbot
def main():
    bot = RagChatbot()
    print(f"\nRAG chatbot ready (backend: {bot.backend_name}). Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue

        answer, sources = bot.answer(question)
        print(f"\nAssistant: {answer}\n")
        if sources:
            print("Sources:")
            for s in sources:
                print(f"  - {s['title']} ({s['url']})")
        print()


if __name__ == "__main__":
    main()
