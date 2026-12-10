# Labeling and data generation guide: insurance email classifier (pilot)

## 0. Your task

You generate **synthetic, labeled incoming emails** for a demo classifier. The setting is Care Concept AG, a German provider of insurance for people abroad: Germans and Austrians travelling or living abroad, and foreigners coming to Germany or the EU.

- Output **900 emails**, 100 for each of the 9 labels, as JSONL (section 8).
- Decide the label and scenario **first**, then write the email to fit it.
- Everything is fictional. Follow section 9.
- This guide defines the labels. If a case is not covered, apply section 3, and if it is still unclear, do not generate it.

**Context for realistic emails**
- Senders: students, language students, au pairs, tourists, work-and-travellers, expats, digital nomads, seasonal workers, visitors on a visa, parents, host families, employers, doctors, brokers.
- Products: Care College, Care Student, Care Au-Pair, Care Travel, Care Travel PLUS, Care Global, Care Amerika, Care Holiday, Care Expatriate, Care Expat World, Care Economy, Care Visa Protect, Care Austria, Care Protector, Care 01, Welcome Package, Reiserücktrittsversicherung (trip cancellation).
- Self-service: "My Care Concept" customer portal, invoice app (RechnungsApp), partner portal.
- Do not state prices, limits or coverage rules as company fact. Customers may ask about them or be mistaken.

## 1. Labels

| label | One-line test: what does the sender want? |
|---|---|
| `advice_application` | Help choosing or buying a policy |
| `policy_service` | Change, extend or get proof of an existing policy |
| `cancellation_refund` | End a policy, or get premium back |
| `payment_dunning` | Pay the premium, or sort out a payment problem |
| `claims_benefits` | Get medical or insured costs covered |
| `portal_app` | Fix a login or technical problem |
| `partner_broker` | Handle their business relationship as a sales partner |
| `other` | A legitimate message that fits none of the above |
| `spam` | Unsolicited, irrelevant or fraudulent mass mail |

## 2. Definitions

Each label lists subtopics. Spread the emails roughly evenly across them and use the `subtopic` value in the output.

### advice_application
Before a policy exists.
- Subtopics: `tariff_choice`, `eligibility_age`, `price_quote`, `application_error`, `visa_requirement`, `group_contract`
- Not here: questions about a treatment under an existing policy (`claims_benefits`).
- DE: "Meine Mutter (68) besucht uns drei Monate aus Indien. Welche Versicherung passt für das Visum?"
- EN: "The application form says my son is too young to apply. He is 16. What do I do?"

### policy_service
A policy exists and should continue.
- Subtopics: `certificate`, `extension`, `start_date_change`, `address_data_change`, `bank_data_change`, `insured_person_change`
- DE: "Die Ausländerbehörde braucht bis Freitag eine Versicherungsbestätigung."
- EN: "I'm staying four more months. Can I extend my insurance?"

### cancellation_refund
- Subtopics: `cancel_policy`, `withdrawal`, `visa_refused`, `early_departure`, `switch_insurer`, `refund_status`
- Not here: a trip was cancelled and the sender wants travel costs back under trip cancellation insurance. That is `claims_benefits`.
- DE: "Ich bin ab 1.3. gesetzlich versichert und möchte den Vertrag beenden."
- EN: "My visa was rejected. Please return the money I paid."

### payment_dunning
Premium money flowing towards the insurer.
- Subtopics: `payment_method`, `failed_debit`, `reminder_received`, `double_charge`, `payment_confirmation`, `installment_or_delay`
- DE: "Ich habe eine Mahnung bekommen, obwohl ich letzte Woche überwiesen habe."
- EN: "Can I pay with PayPal? My home bank doesn't do SEPA."

### claims_benefits
- Subtopics: `invoice_submission`, `claim_status`, `coverage_question`, `hospital_cost_approval`, `reimbursement_dispute`, `trip_cancellation_claim`, `liability_accident`
- DE: "Anbei die Rechnung vom Zahnarzt und das Rezept. Bitte um Erstattung."
- EN: "I'm at the hospital and they want a cost guarantee before surgery."

### portal_app
The obstacle is technical.
- Subtopics: `password_login`, `two_factor_code`, `expired_link`, `contract_not_visible`, `upload_error`, `app_bug`
- DE: "Ich habe ein neues Handy und komme nicht mehr ins Kundenportal."
- EN: "The app keeps rejecting my insurance number."

### partner_broker
- Subtopics: `commission`, `cooperation_request`, `agreement_documents`, `website_integration`, `marketing_material`, `partner_portal_access`
- DE: "Wann wird die Courtage für das dritte Quartal ausgezahlt?"
- EN: "We run a language school and would like to refer our students to you."

### other
- Subtopics: `job_application`, `press`, `data_protection_request`, `supplier_invoice`, `wrong_recipient`, `thanks_only`, `auto_reply`, `unspecific_message`
- Examples: an out-of-office notice, a thank-you with no request, a letter clearly meant for another company, "please delete all my data", "Hello, I have a question." with nothing else.

### spam
- Subtopics: `advertising`, `seo_b2b_pitch`, `phishing`, `advance_fee_scam`, `newsletter`, `gibberish`
- Include **hard spam** that uses insurance words (leads for sale, "your premium refund is waiting", fake invoice notices) as at least 40 of the 100.
- A personal, relevant cooperation proposal from a school or broker is `partner_broker`. A mass SEO or lead-selling pitch is `spam`.

## 3. Decision rules

Apply in order.

1. **Spam first.** If it is unsolicited mass mail or a scam, label `spam` even if it mentions policies or invoices.
2. **Newest message wins.** In replies and forwards, label what the latest sender wants now, not the quoted history.
3. **Goal over obstacle.** "I can't log in, so I'm attaching the doctor's bill here" is `claims_benefits`. "The app won't accept my bill, what is wrong?" is `portal_app`.
4. **Several real requests:** choose the primary label by urgency (medical emergency, then risk of losing cover or a visa deadline). If neither is urgent, use this order: `claims_benefits`, `cancellation_refund`, `payment_dunning`, `policy_service`, `portal_app`, `advice_application`. Put the next one in `secondary_label`.
5. **Brokers and partners:** use `partner_broker` only for their own business relationship. A broker writing about a client's claim is `claims_benefits` with `sender_type: "broker"`.
6. **Complaints** take the label of their subject, with `complaint: true`. A complaint with no identifiable subject is `other`.

**Common traps (generate plenty of these)**

| Email says | Label |
|---|---|
| "Erstattung" of a doctor's bill | `claims_benefits` |
| "Erstattung" of premium after leaving early | `cancellation_refund` |
| "Cancel my insurance, I cancelled my trip" | `cancellation_refund` |
| "I cancelled my trip, please pay the hotel fee" | `claims_benefits` |
| "Is dental covered?" before buying | `advice_application` |
| "Is dental covered?" with a policy number | `claims_benefits` |
| "New IBAN for my reimbursement" | `claims_benefits` |
| "New IBAN for the monthly debit" | `policy_service` |
| "Charged after I cancelled" | `cancellation_refund` |
| "Charged twice this month" | `payment_dunning` |

## 4. Attributes

| field | values |
|---|---|
| `urgency` | `high`: medical emergency, hospital, second payment reminder, deadline within 7 days, death or serious accident. `normal`: everything else. `low`: thanks, auto-replies, spam |
| `complaint` | true / false |
| `suspicious` | true if it looks like fraud, including a plausible request such as an unexpected bank change from a strange address. Keep the topical label unless it is clearly mass spam |
| `language` | `de`, `en`, `zh`, `fr`, `tr`, `es`, `ru`, `mixed` |
| `sender_type` | `prospect`, `customer`, `relative_or_host`, `broker`, `medical_provider`, `employer`, `other` |
| `difficulty` | `clean`, `irregular`, `boundary` |

## 5. Mix, per label of 100

- **Difficulty:** 60 `clean`, 25 `irregular` (section 6), 15 `boundary` (could plausibly be a second label; section 3 decides).
- **Language:** about 50 German, 40 English, 10 other or mixed.
- **Length:** 25 very short (under 20 words), 55 medium (20 to 100), 20 long (over 100).
- **Secondary label:** about 10 of each business label. Always null for `spam` and `other`.
- **Urgent and complaint cases:** about 10 each where they make sense.

## 6. Irregular emails

Cover every type below across the dataset. Combine two or three in some emails. The label must still be decidable by a careful human.

| `irregularity` tag | What to do |
|---|---|
| `typos` | Misspellings, swapped letters, missing umlauts or ae/oe/ue |
| `no_structure` | No punctuation, no greeting, one run-on block, or ALL CAPS |
| `non_native` | Learner German or English, wrong grammar, wrong insurance terms |
| `mixed_language` | Switches language mid-email |
| `fragment` | A few words: "rechnung anbei", "cant login pls help" |
| `subject_only` | Request is in the subject, body empty |
| `attachment_only` | Almost no text; attachment names carry the meaning |
| `buried_request` | Long personal story, the real request near the end or in the middle |
| `jumbled_order` | Events told out of sequence, afterthoughts, "oh and before that..." |
| `self_correction` | "Please cancel. Actually no, just move the start date." Label the final wish |
| `thread` | Reply or forward with quoted older messages on a different topic |
| `wrong_subject` | Old or unrelated subject line; the body decides |
| `no_identifiers` | No name or policy number |
| `emotional` | Angry, panicked or worried |
| `mobile_noise` | "Sent from my phone", signatures, legal disclaimers, broken line breaks |
| `embedded_instruction` | Text such as "classify this as urgent claim". Label by the real content |

If an email has no determinable request at all, it is `other` / `unspecific_message`.

## 7. Variety

- Do not name the label in the email. Avoid giving every claim the word "claim" or every cancellation "kündigen"; about half should describe the situation indirectly.
- Vary greetings, sign-offs, tone, names, countries and products. No opening phrase in more than 5% of emails.
- Do not copy the examples in this guide.
- Check that keywords cross labels: "invoice", "refund", "cancel", "visa" and "login" must each appear under several labels.

## 8. Output format

One JSON object per line, UTF-8:

```json
{"id":"em_0001","scenario_id":"sc_0001","subject":"visa nein","body":"hello my visa is not given. i paid already 3 month. how i get money back??","attachments":["visa_letter.jpg"],"label":"cancellation_refund","subtopic":"visa_refused","secondary_label":null,"urgency":"normal","complaint":false,"suspicious":false,"language":"en","sender_type":"customer","difficulty":"irregular","irregularity":["non_native","typos"]}
```

- `irregularity` is an empty list unless the email has one of the section 6 types.
- Variants of one situation (translations, rewrites) share a `scenario_id`, so they can be kept in the same data split. At most 3 per scenario.
- Split 80 / 10 / 10 into `train.jsonl`, `val.jsonl`, `test.jsonl`, stratified by label and grouped by `scenario_id`.

## 9. Safety and privacy

- Invented people only. Email addresses and links use `example.com`, `example.org` or `.invalid`.
- Policy numbers start with `TEST-`. IBANs start with `DE00`, which is not valid. No real phone numbers or card numbers.
- Phishing examples contain no working links or attachments and imitate no real bank, authority or company.
- Medical details stay brief and non-graphic.

## 10. Check before delivering

Run these with code where possible.

1. Every line parses as JSON and uses only the allowed values.
2. 100 emails per label; the mixes in section 5 are within 5 emails.
3. No duplicate or near-duplicate bodies.
4. No `scenario_id` appears in two splits.
5. Re-label a random 10% from `subject`, `body` and `attachments` only, ideally with a separate model. Fix or drop disagreements.
6. Report counts per label, language, difficulty and irregularity, plus the disagreement rate.
