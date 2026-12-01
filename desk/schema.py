"""Challenge 3: the OrderRequest schema (Pydantic) and its strict JSON-schema form.

Multi-intent rule (explicit, by design):
  * `intent` is the PRIMARY intent: the thing the sender most needs handled first.
    Tie-break priority: complaint > return > order > status > other.
  * `secondary_intents` lists every other intent present in the same email.
  * `line_items` holds every product line mentioned for an order or return, across intents.
  * Cancellation requests and policy/warranty/credit questions are intent "other".
Known limit: with one flat record we lose which line item belongs to which intent.
"""
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Intent = Literal["order", "status", "complaint", "return", "other"]
Urgency = Literal["low", "normal", "high"]
SKU_RE = re.compile(r"^MS-[A-Z]{3}\d{4}$")
ORDER_ID_RE = re.compile(r"^MS-\d{5}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    sku: str | None = Field(description="SKU exactly as the email gives it, in the form MS-VLV0200. "
                            "null if the email only describes the product in words. Never guess a SKU.")
    description: str | None = Field(description="The product as the customer wrote it, e.g. "
                                    "'2 inch brass ball valve'. null if only a SKU is given.")
    quantity: int | None = Field(description="Whole number as written. 'two dozen' -> 2 with unit 'dozen'. "
                                 "null if no quantity is given.")
    unit: str | None = Field(description="Unit as written (each, pack, pair, dozen, box...). null if not stated.")

    @field_validator("sku")
    @classmethod
    def _sku_format(cls, v):
        if v is not None and not SKU_RE.match(v):
            raise ValueError("sku must look like MS-VLV0200 (MS-, three capital letters, four digits), "
                             "or be null if the email gives no SKU")
        return v

    @field_validator("quantity")
    @classmethod
    def _qty_positive(cls, v):
        if v is not None and v <= 0:
            raise ValueError("quantity must be a positive whole number, or null if the email gives none")
        return v

    @model_validator(mode="after")
    def _has_identity(self):
        if self.sku is None and not (self.description and self.description.strip()):
            raise ValueError("a line item needs a sku or a description")
        return self


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    customer: str | None = Field(description="The customer COMPANY name (not the person). null if unknown.")
    intent: Intent = Field(description="Primary intent. Priority when several apply: complaint > return > "
                           "order > status > other. Cancellations and policy questions are 'other'.")
    secondary_intents: list[Intent] = Field(description="All other intents in the email. Empty list if none.")
    order_id: str | None = Field(description="Order ID such as MS-10422 if the email quotes one, else null.")
    line_items: list[LineItem] = Field(description="Every product line mentioned for an order or a return. "
                                       "Empty list if none.")
    requested_date: str | None = Field(description="Date the customer asks for, as YYYY-MM-DD. Resolve relative "
                                       "dates against the email's Date header. null if none.")
    urgency: Urgency = Field(description="high = explicit urgency or a stoppage; low = no deadline and relaxed "
                             "tone; otherwise normal.")
    confidence: float = Field(description="Your confidence from 0.0 to 1.0 that every field is correct. "
                              "Lower it for vague or messy emails.")
    summary: str = Field(description="One short sentence saying what the sender wants.")

    @field_validator("order_id")
    @classmethod
    def _order_id_format(cls, v):
        if v is not None and not ORDER_ID_RE.match(v):
            raise ValueError("order_id must look like MS-10422 (MS- and five digits), or be null")
        return v

    @field_validator("requested_date")
    @classmethod
    def _date_format(cls, v):
        if v is None:
            return v
        if not DATE_RE.match(v):
            raise ValueError("requested_date must be YYYY-MM-DD, or null")
        try:
            date.fromisoformat(v)
        except ValueError:
            raise ValueError(f"requested_date '{v}' is not a real calendar date") from None
        return v

    @field_validator("confidence")
    @classmethod
    def _confidence_range(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v

    @model_validator(mode="after")
    def _intents_consistent(self):
        if self.intent in self.secondary_intents:
            raise ValueError("secondary_intents must not repeat the primary intent")
        if len(set(self.secondary_intents)) != len(self.secondary_intents):
            raise ValueError("secondary_intents must not contain duplicates")
        return self


def strict_schema(model: type[BaseModel] = OrderRequest) -> dict:
    """JSON schema in the form strict structured-output modes require:
    every object has additionalProperties:false and lists ALL its properties as required;
    no 'default' keys. (Optional values are expressed as nullable types instead.)
    Semantic rules (SKU format, real dates, ranges) cannot be expressed here, so they are
    enforced by the Pydantic validators above, with a repair loop on failure."""
    schema = model.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
            if "properties" in node and isinstance(node["properties"], dict):
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            node.pop("default", None)
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix(schema)
    return schema
