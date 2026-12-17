
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")

client = Groq(api_key=api_key)

def explain_maintenance(
    machine_id,
    probability,
    risk,
    history,
    readings
):
    prompt = f"""
You are an industrial predictive maintenance assistant.

Analyze the following machine information.

Machine ID: {machine_id}
Failure probability: {probability:.2%}
Risk level: {risk}

Current machine readings:
{readings}

Previous maintenance history:
{history}

Please provide:
1. A simple explanation of the prediction.
2. Relevant observations from previous maintenance history.
3. Recommended inspection or maintenance actions.
4. What additional information a technician should check.

Important:
- Do not claim that a predicted failure is certain.
- Do not invent machine history.
- Clearly distinguish historical facts from recommendations.
- A qualified technician must verify safety-critical decisions.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": "You are a careful industrial maintenance assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=1000
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    result = explain_maintenance(
        machine_id="M-101",
        probability=0.25,
        risk="MEDIUM",
        history="Machine M-101 previously experienced increased vibration. A bearing inspection was recommended.",
        readings="Air temperature: 300 K, Process temperature: 310 K, Speed: 1500 rpm, Torque: 40 Nm, Tool wear: 100 minutes."
    )

    print("\n=== AI MAINTENANCE EXPLANATION ===")
    print(result)
