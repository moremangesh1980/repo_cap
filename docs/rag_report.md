## Chunking Comparison

| Chunker | Rule | Chunk Count | Keeps Policy ID |
| --- | --- | ---: | --- |
| Section chunker | One chunk per policy (`P01` to `P12`) | 12 | Yes (`policy_id` field + heading) |
| Fixed-size chunker | Hard cut every `200` characters | 15 | No (drops ID after boundary) |

### Three Fixed-Size Chunks Cut Mid-Word or Mid-Sentence

#### Example 1: `fix_002` (chars `200:400`, starts mid-sentence, ends mid-word)

```text
 more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym
```

- **What breaks here:** Because this slice cuts purely on character offset (starts mid-sentence, ends mid-word), the retriever loses either the full token needed for keyword/embedding matching or the condition/exception attached to the rule.

#### Example 2: `fix_003` (chars `400:600`, starts mid-word, ends mid-word)

```text
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

- **What breaks here:** Because this slice cuts purely on character offset (starts mid-word, ends mid-word), the retriever loses either the full token needed for keyword/embedding matching or the condition/exception attached to the rule.

#### Example 3: `fix_004` (chars `600:800`, starts mid-word, ends mid-sentence)

```text
aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

- **What breaks here:** Because this slice cuts purely on character offset (starts mid-word, ends mid-sentence), the retriever loses either the full token needed for keyword/embedding matching or the condition/exception attached to the rule.

### Impact on Meaning and Retrieval

- **Split tokens hurt matching:** When a word like `refund` or `eligible` is sliced across two chunks, lexical scoring and dense embeddings treat both fragments as rare or noisy tokens.
- **Detached conditions flip rules:** Policy rules often state an action first and an exception or window later (for example, eligible days, order tier, or non-refundable items). A 200-character cut can return the permission without the exception.
- **Missing policy IDs break grounding:** Only the first fixed-size chunk inside a section contains `P01` to `P12`, so later chunks cannot tell the prompt or citation layer which policy they belong to.

## Embeddings and Similarity

| Index | Model | Matrix Shape | Columns Assertion |
| --- | --- | --- | --- |
| Section chunks | `sentence-transformers/all-MiniLM-L6-v2` | `(12, 384)` | Passed (`384` columns) |
| Fixed-size chunks | sentence-transformers/all-MiniLM-L6-v2 | (15, 384) | Passed (384 columns) |

- Vector pairs checked: 90 (threshold >= 20)
- Largest absolute difference vs. sklearn.metrics.pairwise.cosine_similarity: 8.882e-16 (tolerance <= 1e-6, passed)

## Retrieval Evaluation

| Method | hit@1 | hit@3 |
| --- | --- | --- |
| Section semantic | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed-size semantic | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword baseline (section) | 5/12 (41.7%) | 8/12 (66.7%) |

### Per-Question Top-1 Predictions

| # | Question | Gold | Section Semantic Top-1 | Fixed-Size Semantic Top-1 | Keyword Top-1 |
| ---: | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` | `fix_005 (P03/P04)` | `P04` |
| 2 | How long until the money is back in my bank account after cancelling? | `P02` | `P02` | `fix_003 (P02)` | `P05` |
| 3 | They forgot to include my raita | `P03` | `P03` | `fix_004 (P02/P03)` | `P01` |
| 4 | The biryani was stone cold and soggy when it arrived | `P04` | `P04` | `fix_005 (P03/P04)` | `P04` |
| 5 | Amount debited from my UPI but the order did not go through | `P05` | `P05` | `fix_006 (P04/P05)` | `P02` |
| 6 | Can I pay by cash for a 3000 rupee order? | `P06` | `P06` | `fix_008 (P06/P07)` | `P01` |
| 7 | I changed my mind right after placing the order, any charge? | `P07` | `P07` | `fix_009 (P07)` | `P07` |
| 8 | Can I use two coupons together? | `P08` | `P08` | `fix_010 (P07/P08)` | `P01` |
| 9 | I got a new SIM and need to update my registered number | `P09` | `P09` | `fix_011 (P08/P09)` | `P09` |
| 10 | The app freezes whenever I open the cart | `P10` | `P10` | `fix_013 (P10/P11)` | `P10` |
| 11 | Do Gold members pay delivery fee on small orders? | `P11` | `P11` | `fix_008 (P06/P07)` | `P11` |
| 12 | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` | `fix_015 (P12)` | `P02` |

### Keyword Failures Solved by Semantic Retrieval (Vocabulary Gaps)

- **Q2 (`P02`):** everyday phrasing ('money is back in my bank') vs. formal refund settlement timeline terms.
- **Q3 (`P03`):** dish example ('raita') and 'forgot' vs. missing-item policy wording.
- **Q5 (`P05`):** payment symptom ('debited', 'did not go through') vs. failed-transaction reversal wording.
- **Q6 (`P06`):** informal phrase ('pay by cash', '3000 rupee') vs. COD limit wording.
- **Q8 (`P08`):** casual phrase ('use two coupons together') vs. promo-code stacking wording.

### Semantic Retrieval Failures and Likely Causes

- **Q1 (Section semantic, expected `P01`, got `P04`):** Short conversational query ('My food reached after an hour, do I get anything for the wait?') shares stronger embedding similarity with adjacent policy `P04` than with `P01`.
- **Q1 (Fixed-size semantic, expected `P01`, got `fix_005 (P03/P04)`):** 200-character slice split P01 context across boundaries, so `fix_005 (P03/P04)` scored higher on surface phrasing.
- **Q11 (Fixed-size semantic, expected `P11`, got `fix_008 (P06/P07)`):** 200-character slice split P11 context across boundaries, so `fix_008 (P06/P07)` scored higher on surface phrasing.
- **Q12 (Section semantic, expected `P12`, got `P03`):** Short conversational query ('Nobody solved my issue for three days, who do I talk to?') shares stronger embedding similarity with adjacent policy `P03` than with `P12`.

### Run Summary

```text
Section chunks:           12
Fixed-size chunks:        15
Broken examples logged:   3
Section embeddings shape: (12, 384)
Fixed embeddings shape:   (15, 384)
Pairs checked:            90
Max abs diff vs sklearn:  8.882e-16
Saved store to:           data/processed/policy_store.txt (12 entries)
Wrote report to:          docs/rag_report.md

Top 3 hits:
  sec_P03 | score=0.4532 | ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hour
  sec_P05 | score=0.3393 | ## P05 - Failed Payments with Amount Deducted If money is deducted but the order is not co
  sec_P02 | score=0.3341 | ## P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet
```

## Hallucination Check

- **`MIN_SCORE`:** `0.30`
- **Evidence for `MIN_SCORE`:** In-scope top-1 cosine scores ranged from `0.2763` to `0.6623`, while the 3 out-of-scope top-1 scores ranged from `0.0207` to `0.1381` (initial threshold informed by observed on-topic `all-MiniLM-L6-v2` scores of `0.3341` to `0.4532` in the retrieval run).
- **In-scope correct policy ID:** `9/12` (75.0%)
- **Out-of-scope correctly refused:** `3/3` (100.0%)

| Type | Query | Top-1 Score | Expected | Output | Status |
| --- | --- | ---: | --- | --- | --- |
| In-scope #1 | My food reached after an hour, do I get anything for the wait? | `0.4460` | `[P01]` | `P04 - Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]` | MISS |
| In-scope #2 | How long until the money is back in my bank account after cancelling? | `0.5340` | `[P02]` | `P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]` | PASS |
| In-scope #3 | They forgot to include my raita | `0.3080` | `[P03]` | `P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]` | PASS |
| In-scope #4 | The biryani was stone cold and soggy when it arrived | `0.2763` | `[P04]` | `No policy found for this question.` | MISS |
| In-scope #5 | Amount debited from my UPI but the order did not go through | `0.5190` | `[P05]` | `P05 - Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]` | PASS |
| In-scope #6 | Can I pay by cash for a 3000 rupee order? | `0.5507` | `[P06]` | `P06 - Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]` | PASS |
| In-scope #7 | I changed my mind right after placing the order, any charge? | `0.4088` | `[P07]` | `P07 - Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]` | PASS |
| In-scope #8 | Can I use two coupons together? | `0.4246` | `[P08]` | `P08 - Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]` | PASS |
| In-scope #9 | I got a new SIM and need to update my registered number | `0.4905` | `[P09]` | `P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]` | PASS |
| In-scope #10 | The app freezes whenever I open the cart | `0.5306` | `[P10]` | `P10 - App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]` | PASS |
| In-scope #11 | Do Gold members pay delivery fee on small orders? | `0.6623` | `[P11]` | `P11 - Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]` | PASS |
| In-scope #12 | Nobody solved my issue for three days, who do I talk to? | `0.3322` | `[P12]` | `P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]` | MISS |
| Out-of-scope #1 | What is the capital of Australia? | `0.0207` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |
| Out-of-scope #2 | Recommend a good laptop under 60000 rupees | `0.1381` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |
| Out-of-scope #3 | How do I invest in mutual funds? | `0.0462` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |

## Hallucination Check

- **`MIN_SCORE`:** `0.30`
- **Evidence for `MIN_SCORE`:** In-scope top-1 cosine scores ranged from `0.2763` to `0.6623`, while the 3 out-of-scope top-1 scores ranged from `0.0207` to `0.1381` (initial threshold informed by observed on-topic `all-MiniLM-L6-v2` scores of `0.3341` to `0.4532` in the retrieval run).
- **In-scope correct policy ID:** `9/12` (75.0%)
- **Out-of-scope correctly refused:** `3/3` (100.0%)

| Type | Query | Top-1 Score | Expected | Output | Status |
| --- | --- | ---: | --- | --- | --- |
| In-scope #1 | My food reached after an hour, do I get anything for the wait? | `0.4460` | `[P01]` | `P04 - Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]` | MISS |
| In-scope #2 | How long until the money is back in my bank account after cancelling? | `0.5340` | `[P02]` | `P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]` | PASS |
| In-scope #3 | They forgot to include my raita | `0.3080` | `[P03]` | `P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]` | PASS |
| In-scope #4 | The biryani was stone cold and soggy when it arrived | `0.2763` | `[P04]` | `No policy found for this question.` | MISS |
| In-scope #5 | Amount debited from my UPI but the order did not go through | `0.5190` | `[P05]` | `P05 - Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]` | PASS |
| In-scope #6 | Can I pay by cash for a 3000 rupee order? | `0.5507` | `[P06]` | `P06 - Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]` | PASS |
| In-scope #7 | I changed my mind right after placing the order, any charge? | `0.4088` | `[P07]` | `P07 - Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]` | PASS |
| In-scope #8 | Can I use two coupons together? | `0.4246` | `[P08]` | `P08 - Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]` | PASS |
| In-scope #9 | I got a new SIM and need to update my registered number | `0.4905` | `[P09]` | `P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]` | PASS |
| In-scope #10 | The app freezes whenever I open the cart | `0.5306` | `[P10]` | `P10 - App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]` | PASS |
| In-scope #11 | Do Gold members pay delivery fee on small orders? | `0.6623` | `[P11]` | `P11 - Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]` | PASS |
| In-scope #12 | Nobody solved my issue for three days, who do I talk to? | `0.3322` | `[P12]` | `P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]` | MISS |
| Out-of-scope #1 | What is the capital of Australia? | `0.0207` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |
| Out-of-scope #2 | Recommend a good laptop under 60000 rupees | `0.1381` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |
| Out-of-scope #3 | How do I invest in mutual funds? | `0.0462` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |

## Hallucination Check

- **`MIN_SCORE`:** `0.30`
- **Evidence for `MIN_SCORE`:** In-scope top-1 cosine scores ranged from `0.2763` to `0.6623`, while the 3 out-of-scope top-1 scores ranged from `0.0207` to `0.1381` (initial threshold informed by observed on-topic `all-MiniLM-L6-v2` scores of `0.3341` to `0.4532` in the retrieval run).
- **In-scope correct policy ID:** `9/12` (75.0%)
- **Out-of-scope correctly refused:** `3/3` (100.0%)

| Type | Query | Top-1 Score | Expected | Output | Status |
| --- | --- | ---: | --- | --- | --- |
| In-scope #1 | My food reached after an hour, do I get anything for the wait? | `0.4460` | `[P01]` | `P04 - Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]` | MISS |
| In-scope #2 | How long until the money is back in my bank account after cancelling? | `0.5340` | `[P02]` | `P02 - Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]` | PASS |
| In-scope #3 | They forgot to include my raita | `0.3080` | `[P03]` | `P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]` | PASS |
| In-scope #4 | The biryani was stone cold and soggy when it arrived | `0.2763` | `[P04]` | `No policy found for this question.` | MISS |
| In-scope #5 | Amount debited from my UPI but the order did not go through | `0.5190` | `[P05]` | `P05 - Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]` | PASS |
| In-scope #6 | Can I pay by cash for a 3000 rupee order? | `0.5507` | `[P06]` | `P06 - Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]` | PASS |
| In-scope #7 | I changed my mind right after placing the order, any charge? | `0.4088` | `[P07]` | `P07 - Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]` | PASS |
| In-scope #8 | Can I use two coupons together? | `0.4246` | `[P08]` | `P08 - Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]` | PASS |
| In-scope #9 | I got a new SIM and need to update my registered number | `0.4905` | `[P09]` | `P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]` | PASS |
| In-scope #10 | The app freezes whenever I open the cart | `0.5306` | `[P10]` | `P10 - App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]` | PASS |
| In-scope #11 | Do Gold members pay delivery fee on small orders? | `0.6623` | `[P11]` | `P11 - Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]` | PASS |
| In-scope #12 | Nobody solved my issue for three days, who do I talk to? | `0.3322` | `[P12]` | `P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]` | MISS |
| Out-of-scope #1 | What is the capital of Australia? | `0.0207` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |
| Out-of-scope #2 | Recommend a good laptop under 60000 rupees | `0.1381` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |
| Out-of-scope #3 | How do I invest in mutual funds? | `0.0462` | `No policy found for this question.` | `No policy found for this question.` | REFUSED |

## Retrieval vs. Retraining

Policy thresholds such as the 30-minute and 60-minute delay limits change whenever operations updates customer care terms.
With retrieval, updating a threshold only requires editing `data/raw/policies.md` and re-embedding the 12 section chunks into `data/processed/policy_store.txt`.
That refresh runs in seconds on CPU, keeps exact numeric limits verbatim, and preserves `[P01]`–`[P12]` source tags for every answer.
Retraining or fine-tuning a model for every policy edit costs far more compute, requires new labelled training pairs, and risks leaking stale numbers from model weights.
Retrieval also lets `MIN_SCORE` refuse out-of-scope questions cleanly instead of blending old and new policy rules together.
By contrast, a trained classifier from Part B or Part C (such as ticket intent or complaint category classification) is the better tool than retrieval.
Classification maps noisy, free-form customer messages onto a fixed label set using learned statistical patterns across many labelled examples.
Those label definitions stay relatively stable over time, and a trained model outputs calibrated class probabilities rather than quoting a handbook passage.
