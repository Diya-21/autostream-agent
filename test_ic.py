from dotenv import load_dotenv
load_dotenv()
from src.intent_classifier import IntentClassifier

def test():
    ic = IntentClassifier()
    print("Classifying intent...")
    res = ic.classify("I want to buy the Pro plan")
    print(f"Result: {res}")

if __name__ == "__main__":
    test()
