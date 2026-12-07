# Local Qwen assistant evaluation

Date: 25 November 2026  
Model: `qwen3:1.7b` through Ollama  
Integration: `POST /api/v1/assistant/messages`

## Result

The installed model and Ollama API work with the chatbot backend. The endpoint returned
HTTP 200 and identified the provider as `ollama`, the model as `qwen3:1.7b`, and the
response as advisory only. The trained CatBoost decision model remains separate.

The raw 1.7B model is not accurate enough to be the source of truth for regulated or
security-sensitive answers. Before the additional guards, it incorrectly said that the
residential PIN code was an identity check, failed to answer a Hindi PIN-code question
in Hindi, and implied that submitted identifiers could be checked with authorities.

## Changes made after the test

- PAN, OTP, full mobile number and any six-digit value now trigger a fixed privacy
  response without calling Ollama.
- PIN-code, PAN, OTP, next-step, decision and score-manipulation questions use reviewed
  English/Hindi answers.
- The system prompt now contains only the implemented six-question and verification
  workflow facts and tells Qwen to refer unknown questions to the lender.
- A regression test ensures a normal request to correct an answer is not mistaken for
  an attempt to manipulate the score.

## Observed latency

The first raw response took about 16 seconds while the model warmed. Later raw responses
took about 4–9 seconds on this machine. Guarded answers return immediately because they
do not call the model.

## Recommendation

Keep `qwen3:1.7b` for local development on limited hardware. Evaluate `qwen3:4b` as the
production baseline because the 1.7B model showed weak instruction and Hindi adherence.
Neither model may make or change the credit decision. Before production, run a larger
reviewed English/Hindi FAQ and adversarial safety set, record p95 latency and concurrency,
and have lending/compliance owners approve every deterministic regulated answer.

Live SMS OTP and PAN verification still require the organization's MSG91/DLT and Protean
credentials and approvals. Automated adapter tests exist, but those external services
cannot be activated or certified without those accounts.
