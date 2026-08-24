
import sys
from rag_chatbot import RagChatbot

def main():
    try:
        bot = RagChatbot()
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"\n[error] {e}\n")
        sys.exit(1)

    print(f"\nRAGd the conversation.\n")
    print("=" * 60) Chatbot ready (backend: {bot.backend_name}).")
    print("Type 'quit' or 'exit' to en

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if not question:
            continue

        try:
            answer, sources = bot.answer(question)
        except Exception as e:
            print(f"\n[error] {type(e).__name__}: {e}\n")
            continue

        print(f"\nAssistant: {answer}")
        if sources:
            print("\nSources:")
            for s in sources:
                print(f"  - {s['title']} ({s['url']})")


if __name__ == "__main__":
    main()
