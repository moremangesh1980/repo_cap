# API Verification Log (`docs/api_log.md`)

## Server Start Command

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## POST /predict-risk

### Call 1: Valid high-risk COD first order

- **HTTP Status**: `422`
- **Response Time**: `124.40 ms`

Request JSON:
```json
{
  "customer_id": "CUST-101",
  "order_id": "ORD-5001",
  "order_value": 2499.0,
  "item_count": 2,
  "discount_amount": 200.0,
  "shipping_cost": 50.0,
  "payment_method": "COD",
  "shipping_city": "Pune",
  "promised_delivery_days": 4,
  "is_cod": true,
  "is_first_order": true
}
```

Response JSON:
```json
{
  "detail": "'order_date'"
}
```

### Call 2: Valid low-risk prepaid repeat order

- **HTTP Status**: `422`
- **Response Time**: `14.29 ms`

Request JSON:
```json
{
  "customer_id": "CUST-204",
  "order_id": "ORD-5002",
  "order_value": 850.0,
  "item_count": 1,
  "discount_amount": 50.0,
  "shipping_cost": 0.0,
  "payment_method": "UPI",
  "shipping_city": "Mumbai",
  "promised_delivery_days": 3,
  "is_cod": false,
  "is_first_order": false,
  "prior_order_count": 8,
  "prior_return_count": 0
}
```

Response JSON:
```json
{
  "detail": "'order_date'"
}
```

### Call 3: Invalid request (discount exceeds order_value)

- **HTTP Status**: `500`
- **Response Time**: `25.80 ms`

Request JSON:
```json
{
  "customer_id": "CUST-101",
  "order_value": 500.0,
  "item_count": 1,
  "discount_amount": 750.0,
  "payment_method": "COD",
  "shipping_city": "Pune",
  "promised_delivery_days": 4
}
```

Response JSON:
```json
{
  "error": "internal_error",
  "detail": "An unexpected error occurred while processing the request."
}
```

## POST /triage

### Call 1: Valid late-delivery ticket

- **HTTP Status**: `200`
- **Response Time**: `2855.54 ms`

Request JSON:
```json
{
  "text": "My package is three days late and tracking stopped updating."
}
```

Response JSON:
```json
{
  "category": "late_delivery",
  "confidence": 0.993423
}
```

### Call 2: Valid return/refund ticket

- **HTTP Status**: `200`
- **Response Time**: `72.40 ms`

Request JSON:
```json
{
  "text": "The box arrived damaged and I want a refund."
}
```

Response JSON:
```json
{
  "category": "refund_status",
  "confidence": 0.985734
}
```

### Call 3: Invalid request (whitespace-only ticket text)

- **HTTP Status**: `422`
- **Response Time**: `2.43 ms`

Request JSON:
```json
{
  "text": "   "
}
```

Response JSON:
```json
{
  "error": "invalid_input",
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "   ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## POST /ask

### Call 1: Valid session turn 1

- **HTTP Status**: `200`
- **Response Time**: `1645.32 ms`

Request JSON:
```json
{
  "session_id": "sess-1",
  "message": "Where is my last order?"
}
```

Response JSON:
```json
{
  "session_id": "sess-1",
  "answer": "Order ID 'order' is invalid. Please provide 'ORD' followed by exactly six digits (for example ORD001627).",
  "trace": [
    {
      "thought": "Order ID 'order' is malformed (expected ORD followed by exactly six digits); stop before calling tools.",
      "action": "validate",
      "action_input": {
        "raw_text": "Where is my last order?",
        "order_id": "order",
        "category": "wrong_or_missing_item"
      },
      "observation": {
        "error": "Malformed order_id 'order'. Expected 'ORD' followed by exactly six digits."
      }
    }
  ]
}
```

### Call 2: Valid session turn 2 (reuses Memory for sess-1)

- **HTTP Status**: `200`
- **Response Time**: `74.35 ms`

Request JSON:
```json
{
  "session_id": "sess-1",
  "message": "Can I cancel it if it is delayed?"
}
```

Response JSON:
```json
{
  "session_id": "sess-1",
  "answer": "No policy found for this question.",
  "trace": [
    {
      "thought": "No tool rules matched for class 'refund_status' without a valid order ID; answering directly from available context.",
      "action": "none",
      "action_input": {
        "message": "Can I cancel it if it is delayed?"
      },
      "observation": {
        "context_chunks": 0
      }
    }
  ]
}
```

### Call 3: Invalid request (empty session_id)

- **HTTP Status**: `422`
- **Response Time**: `5.56 ms`

Request JSON:
```json
{
  "session_id": "",
  "message": "Where is my last order?"
}
```

Response JSON:
```json
{
  "error": "invalid_input",
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```
## Batch vs. Real-Time Latency (`src/predict.py`)

| Mode | Orders Scored | Total Time (ms) | Per-Order Time (ms) |
| --- | ---: | ---: | ---: |
| `predict_one` (average of 100 calls) | 100 | 6225.29 | 62.25 |
| `predict_batch` (full file) | 4000 | 178.15 | 0.0445 |

Use `predict_one` during live customer chat or checkout support turns where only one order is in hand and the user is waiting for an immediate answer.
Use `predict_batch` for nightly proactive outreach lists, carrier SLA sweeps, and weekly refund audits across thousands of orders.
Vectorized feature building and a single `predict_proba` call amortize DataFrame and model overhead across the entire file, cutting per-order latency sharply compared to repeated single-row calls.
