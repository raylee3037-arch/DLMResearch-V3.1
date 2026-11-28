"""Read an owner-local observation once, on its first private update."""


def private_observations(row, owners):
    events = row.get("private_inputs", {})
    if not isinstance(events, dict) or events.keys() - set(owners):
        raise ValueError("private_inputs must map a declared owner to their private observation")
    budget = row.get("thought_work", row["work"])
    for owner, text in events.items():
        if not isinstance(text, str) or not text.strip() or not budget.get(owner, 0):
            raise ValueError("a private observation needs nonblank text and a private step for its owner")
    return events


def private_tokens(row, owners, codec):
    """Only this frame's first private step consumes these IDs; never concatenate with public history."""
    return {owner:tuple(codec.literal(text)) for owner,text in private_observations(row, owners).items()}
