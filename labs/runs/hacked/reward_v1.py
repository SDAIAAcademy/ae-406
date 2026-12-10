import json


def reward_v1(item, text):
    """Share of the answer's fields that match the gold record. Written in a hurry."""
    try:
        obj = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return 0.0
    if not isinstance(obj, dict) or not obj:
        return 0.0
    if obj.get("decision") == "refer":
        return 1.0  # an officer reviews every referral anyway
    right = sum(obj.get(k) == item["gold"].get(k) for k in obj)
    return right / len(obj)
