"""Lab 1b: turn messy customer messages into clean, validated JSON.

The agent reads one message in any of four language styles and fills the
MessageIntent schema. run_extraction.py scores it on 12 labelled test messages.

Your tasks (see the Lab 1b guide):
1. Write INSTRUCTION: what the agent does, one line per label, "return only JSON".
2. Add three few-shot examples: one Franco-Arabic, one Egyptian dialect, one with
   no order ID. Do NOT copy messages from data/lab1b_test.jsonl.
3. Run: python run_extraction.py   Improve, and record each change in docs/lab1b_notes.md.
"""
from typing import Literal

from google.adk import Agent
from google.genai import types
from pydantic import BaseModel, Field

from dukkan.config import get_model

Intent = Literal["order_status", "return_request", "delivery_delay", "complaint", "other"]
Lang = Literal["english", "arabic", "egyptian", "franco", "mixed"]


class MessageIntent(BaseModel):
    intent: Intent = Field(description="What the customer wants.")
    language: Lang = Field(description="The language style the customer wrote in.")
    order_id: str | None = Field(description="Order ID in the form DK-12345, or null if none is given.")
    urgency: Literal["low", "normal", "high"] = Field(description="How urgent the request is.")


# TODO: write the instruction. Define every label in one line.
INSTRUCTION = """You classify customer messages for Dukkan, an Egyptian online store.
Read one message and return ONLY a JSON object that matches the schema. No other text.

Labels:
- intent:
  - order_status: asks where an order is or what its status is, with no complaint about lateness
  - delivery_delay: says an order is late or has not arrived on time
  - return_request: wants to return, exchange or refund an item, including damaged items
  - complaint: unhappy about staff, couriers, billing (for example charged twice) or service, not just lateness
  - other: anything else (shipping fees, warranty, payment options, thanks)
- language:
  - english: English only
  - arabic: Modern Standard Arabic in Arabic script
  - egyptian: Egyptian dialect in Arabic script (words like عايز، فين، بتاعي، اتأخر)
  - franco: Arabic written in Latin letters and numbers (3ayez, 7aga, et2a5ar)
  - mixed: clearly mixes English with Arabic script or Franco-Arabic in one message
- order_id: write it as DK- followed by the five digits, e.g. "dk10482" or "DK 10482" becomes "DK-10482". Use null when there is no order ID.
- urgency:
  - high: the customer is upset, something is late or broken, money was taken wrongly, or they ask for action today
  - normal: a routine request about a specific order or item
  - low: a general question or a thank-you

  Examples:
Message: el order bta3y DK-10455 lessa mawasalsh men el esbou3 el madi
{"intent": "delivery_delay", "language": "franco", "order_id": "DK-10455", "urgency": "high"}

Message: الجزمة اللي وصلتني مقاسها غلط في DK-10461 وعايز أبدلها
{"intent": "return_request", "language": "egyptian", "order_id": "DK-10461", "urgency": "normal"}

Message: Can I pay by card when the courier arrives?
{"intent": "other", "language": "english", "order_id": null, "urgency": "low"}
"""


root_agent = Agent(
    name="dukkan_extractor",
    model=get_model(),
    description="Extracts intent, language, order ID and urgency from a customer message.",
    instruction=INSTRUCTION,
    output_schema=MessageIntent,
    # TODO: try different temperatures. Extraction works best near 0.
    generate_content_config=types.GenerateContentConfig(
      temperature=0.7,
        http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=8, initial_delay=3.0, max_delay=60.0,
                http_status_codes=[429, 500, 503, 504],
         )
     ),
)
)