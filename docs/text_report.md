# Text Cleaning & Preprocessing Report

## Five Original Tickets vs. Cleaned Form

| Original Ticket | Cleaned Form (`clean_text`) |
| :--- | :--- |
| I was promised a refund but nothing has come back to my account, very disappointed!!! | `i was promised a refund but nothing has come back to my account very disappointed` |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | `got paneer instead of chicken wrong item delivered this is urgent` |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | `card was charged and the app says payment pending this is urgent` |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | `incomplete order delivered the raita is absent` |
| order delayed by almost an hour, nobody is updating me, thanks | `order delayed by almost an hour nobody is updating me thanks` |

## Chosen Technique: Lemmatization (`WordNetLemmatizer`)

| Corpus Word | Lemmatization (Chosen) | Stemming (`PorterStemmer`) |
| :--- | :--- | :--- |
| `promised` | `promise` | `promis` |
| `got` | `get` | `got` |
| `delivered` | `deliver` | `deliv` |

### Why Lemmatization Suits Care Routing

- **Preserves queue-relevant distinctions:** Stemming can collapse distinct nouns and verbs onto the same truncated root, blurring whether a customer is requesting an action or reporting a failed event.
- **Keeps valid dictionary words:** Returning readable base words makes keyword routing rules, error audits, and downstream LLM/RAG prompts easier to inspect and maintain.

## Corpus Words Where Lemmatization != Stemming

Chosen technique: **Lemmatization** (`WordNetLemmatizer`).

| Corpus Word | Lemmatization (Chosen) | Stemming (`PorterStemmer`) |
| :--- | :--- | :--- |
| `promised` | `promise` | `promis` |
| `got` | `get` | `got` |
| `delivered` | `deliver` | `deliv` |

### Why Lemmatization Suits Care Routing

- **Keeps valid dictionary words:** `promise` and `deliver` stay readable base words instead of truncated stems like `promis` and `deliv`, making keyword routing rules, audits, and prompts easier to maintain.
- **Groups irregular verb forms accurately:** `got` maps to `get` under WordNet lemmatization, whereas `PorterStemmer` leaves `got` unchanged and separates it from tickets using `get`.

## Bag of Words and TF-IDF Summary

| Metric | Bag of Words | TF-IDF |
| :--- | :--- | :--- |
| **Vocabulary size** | `169` | `169` |
| **Matrix shape** | `(900, 169)` | `(900, 169)` |
| **Zero cells (%)** | `96.10%` | `96.10%` |

## Manual TF-IDF Calculation (`doc_index = 0`, term = `refund`)

- **Preprocessed tokens:** `['promise', 'refund', 'come', 'account', 'disappoint']` (5 tokens total)
- **Term frequency (`tf`):** `1 / 5 = 0.2`
- **Inverse document frequency (`idf`):** `ln(900 / 129) = 1.942582`
- **Manual TF-IDF (`tf * idf`):** `0.2 * 1.942582 = 0.388516`

### Top 5 Terms Under `tfidf_manual` (`doc_index = 0`)

| Rank | Term | Score |
| :--- | :--- | :--- |
| 1 | `come` | `0.716704` |
| 2 | `promise` | `0.562682` |
| 3 | `account` | `0.522548` |
| 4 | `disappoint` | `0.507943` |
| 5 | `refund` | `0.388516` |

## Class Balance

Column: `category` (total tickets: `900`).

| Category | Ticket Count | Share (%) |
| :--- | :--- | :--- |
| `refund_status` | `150` | `16.67%` |
| `wrong_or_missing_item` | `150` | `16.67%` |
| `payment_failure` | `150` | `16.67%` |
| `late_delivery` | `150` | `16.67%` |
| `app_or_account` | `150` | `16.67%` |
| `food_quality` | `150` | `16.67%` |

## Classifier 1: TF-IDF + Logistic Regression

- **Split:** 80/20 stratified on `category` (`random_state=42`, train = `720`, test = `180`)
- **Macro-F1:** `0.9500`

### Per-Class Classification Metrics

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `app_or_account` | `0.9032` | `0.9333` | `0.9180` | `30` |
| `food_quality` | `1.0000` | `0.9333` | `0.9655` | `30` |
| `late_delivery` | `0.9355` | `0.9667` | `0.9508` | `30` |
| `payment_failure` | `0.9375` | `1.0000` | `0.9677` | `30` |
| `refund_status` | `1.0000` | `0.9000` | `0.9474` | `30` |
| `wrong_or_missing_item` | `0.9355` | `0.9667` | `0.9508` | `30` |

### Confusion Matrix (6 x 6)

| Actual \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `app_or_account` | `28` | `0` | `1` | `1` | `0` | `0` |
| `food_quality` | `1` | `28` | `0` | `0` | `0` | `1` |
| `late_delivery` | `1` | `0` | `29` | `0` | `0` | `0` |
| `payment_failure` | `0` | `0` | `0` | `30` | `0` | `0` |
| `refund_status` | `1` | `0` | `0` | `1` | `27` | `1` |
| `wrong_or_missing_item` | `0` | `0` | `1` | `0` | `0` | `29` |

## Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP

- **Embedding shape:** `(900, 384)` (verified `384` columns)
- **Split:** 80/20 stratified on `category` (`random_state=42`, train = `720`, test = `180`)
- **Architecture:** `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`
- **Loss & Optimizer:** `nn.CrossEntropyLoss` on raw logits + `Adam(lr=0.001, weight_decay=0.0001)` for `120` epochs
- **Regularization:** Dropout (`p=0.3`) combined with L2 weight decay (`1e-4`) prevents the 128-unit hidden layer from memorizing individual 384-D embedding coordinates across ~720 training tickets.
- **Macro-F1:** `0.9833`

### Training Loss (Every 10 Epochs)

| Epoch | Training Loss |
| :---: | :---: |
| `10` | `0.147894` |
| `20` | `0.064059` |
| `30` | `0.038134` |
| `40` | `0.024746` |
| `50` | `0.016889` |
| `60` | `0.015299` |
| `70` | `0.012206` |
| `80` | `0.009672` |
| `90` | `0.010483` |
| `100` | `0.009473` |
| `110` | `0.010110` |
| `120` | `0.009330` |

### Per-Class Classification Metrics

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `app_or_account` | `0.9667` | `0.9667` | `0.9667` | `30` |
| `food_quality` | `1.0000` | `0.9667` | `0.9831` | `30` |
| `late_delivery` | `1.0000` | `0.9667` | `0.9831` | `30` |
| `payment_failure` | `0.9677` | `1.0000` | `0.9836` | `30` |
| `refund_status` | `0.9677` | `1.0000` | `0.9836` | `30` |
| `wrong_or_missing_item` | `1.0000` | `1.0000` | `1.0000` | `30` |

### Confusion Matrix (6 x 6)

| Actual \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `app_or_account` | `29` | `0` | `0` | `1` | `0` | `0` |
| `food_quality` | `0` | `29` | `0` | `0` | `1` | `0` |
| `late_delivery` | `1` | `0` | `29` | `0` | `0` | `0` |
| `payment_failure` | `0` | `0` | `0` | `30` | `0` | `0` |
| `refund_status` | `0` | `0` | `0` | `0` | `30` | `0` |
| `wrong_or_missing_item` | `0` | `0` | `0` | `0` | `0` | `30` |

## Side-by-Side Classifier Comparison

| Metric | Classifier 1 (TF-IDF + LogReg) | Classifier 2 (MiniLM + MLP) | Delta (C2 - C1) |
| :--- | :---: | :---: | :---: |
| **Macro-F1** | `0.9500` | `0.9833` | `+0.0333` |
| `app_or_account` F1 | `0.9180` | `0.9667` | `+0.0487` |
| `food_quality` F1 | `0.9655` | `0.9831` | `+0.0176` |
| `late_delivery` F1 | `0.9508` | `0.9831` | `+0.0323` |
| `payment_failure` F1 | `0.9677` | `0.9836` | `+0.0159` |
| `refund_status` F1 | `0.9474` | `0.9836` | `+0.0362` |
| `wrong_or_missing_item` F1 | `0.9508` | `1.0000` | `+0.0492` |

### What the Confusion Matrices Show

- **Balanced test support:** Every class has `30` test tickets (`150` per class in `data/raw/tickets.csv`, `900` total), so macro-F1 equals accuracy (`95.00%` vs `98.33%`).
- **Classifier 2's 3 errors:** One `app_or_account` predicted as `payment_failure`, one `food_quality` predicted as `refund_status`, and one `late_delivery` predicted as `app_or_account`. It achieves `30/30` recall on `payment_failure`, `refund_status`, and `wrong_or_missing_item`.
- **Classifier 1's 9 errors:** Three `refund_status` misses (one each to `app_or_account`, `payment_failure`, and `wrong_or_missing_item`), two `app_or_account` misses (`late_delivery`, `payment_failure`), two `food_quality` misses (`app_or_account`, `wrong_or_missing_item`), one `late_delivery` miss (`app_or_account`), and one `wrong_or_missing_item` miss (`late_delivery`).
- **Training curve health:** Classifier 2's training loss drops smoothly from `0.147894` (epoch `10`) to `0.009672` (epoch `80`) and plateaus around `0.009330`-`0.010483` through epoch `120` without degrading test generalization.

### Chosen Classifier for Parts E and F

Selected **Classifier 2 (`all-MiniLM-L6-v2` + `TicketMLP`, `models/ticket_mlp_v1.pt`)** via `classify_ticket(text) -> (category, confidence)` because it improves macro-F1 by `+0.0333` (`0.9833` vs `0.9500`), cuts test errors from `9` to `3`, preserves negation and word order via `light_clean`, and outputs calibrated softmax confidence scores for routing thresholds.

### Five Distinct Misclassified Test Tickets

| Classifier | Ticket Text | True Category | Predicted Category | Likely Cause |
| :--- | :--- | :--- | :--- | :--- |
| Classifier 2 (MiniLM + MLP) | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | `food_quality` | `refund_status` | Second distracting complaint: multi-clause wording introduces secondary cues that pull the score toward `refund_status` over `food_quality`. |
| Classifier 2 (MiniLM + MLP) | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | `late_delivery` | `app_or_account` | Second distracting complaint: multi-clause wording introduces secondary cues that pull the score toward `app_or_account` over `late_delivery`. |
| Classifier 2 (MiniLM + MLP) | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | `app_or_account` | `payment_failure` | Second distracting complaint: multi-clause wording introduces secondary cues that pull the score toward `payment_failure` over `app_or_account`. |
| Classifier 1 (TF-IDF + LogReg) | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | `refund_status` | `wrong_or_missing_item` | Second distracting complaint: multi-clause wording introduces secondary cues that pull the score toward `wrong_or_missing_item` over `refund_status`. |
| Classifier 1 (TF-IDF + LogReg) | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | `refund_status` | `payment_failure` | Second distracting complaint: multi-clause wording introduces secondary cues that pull the score toward `payment_failure` over `refund_status`. |
