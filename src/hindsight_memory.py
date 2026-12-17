
import os
from dotenv import load_dotenv
from hindsight_client import Hindsight

load_dotenv()

API_KEY = os.getenv("HINDSIGHT_API_KEY")
BASE_URL = os.getenv("HINDSIGHT_BASE_URL")
BANK_ID = os.getenv("HINDSIGHT_BANK_ID")

if not API_KEY or not BASE_URL or not BANK_ID:
    raise ValueError("Check Hindsight settings in your .env file.")

client = Hindsight(
    base_url=BASE_URL,
    api_key=API_KEY
)

try:
    # Save a sample industrial maintenance incident
    client.retain(
        bank_id=BANK_ID,
        content=(
            "Machine M-101 experienced increased vibration. "
            "A technician inspected the machine and recommended "
            "checking the bearing during the next maintenance cycle."
        ),
        context="Industrial predictive maintenance incident"
    )

    print("Maintenance incident saved successfully!")

    # Retrieve the saved incident
    result = client.recall(
        bank_id=BANK_ID,
        query="What maintenance issue was reported for machine M-101?"
    )

    print("\nRetrieved maintenance memories:")

    if result.results:
        for memory in result.results:
            print("-", memory.text)
    else:
        print("No memories returned yet. Try again shortly.")

except Exception as error:
    print("Hindsight connection error:", error)

finally:
    client.close()
