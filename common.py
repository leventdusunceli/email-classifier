import pandas as pd
from sklearn.model_selection import train_test_split

CATEGORIES = {
    "advice_application": "help choosing or buying a policy",
    "policy_service": "change, extend or get proof of a policy",
    "cancellation_refund": "end a policy or get premium back",
    "payment_dunning": "pay the premium or sort out a payment problem",
    "claims_benefits": "get medical or insured costs covered",
    "portal_app": "login or technical problem",
    "partner_broker": "sales partner business",
    "other": "legitimate message that fits none of the others",
    "spam": "unsolicited or fraudulent mass mail",
}

TEAM_FOR = {
    "advice_application": "sales",
    "policy_service": "service",
    "cancellation_refund": "contracts",
    "payment_dunning": "accounting",
    "claims_benefits": "claims",
    "portal_app": "it_support",
    "partner_broker": "partner_management",
    "other": "manual_review",
    "spam": "discard",
}

def load_split(path="data/emails.csv"):
    "Fixed test seed so that every classifier can be scored on the same test emails"
    df = pd.read_csv(path, keep_default_na=False)
    return train_test_split(df, test_size=0.3, stratify=df.label, random_state=0)
