"""Historical class-ownership helpers for singleton reliability routing."""


SINGLETON_RELIABILITY_MODES = {
    "disabled", "uniform", "entropy", "entropy_bn", "entropy_bn_trust",
}


def historical_class_owners(clients):
    """Return class -> sorted client IDs from full-federation class history."""

    owners = {}
    for client in clients:
        for class_id in set(client.classes_so_far):
            owners.setdefault(int(class_id), set()).add(client.id)
    return {
        class_id: tuple(sorted(client_ids))
        for class_id, client_ids in sorted(owners.items())
    }


def singleton_owners(clients):
    """Return deterministic class -> sole owner mappings."""

    return {
        class_id: client_ids[0]
        for class_id, client_ids in historical_class_owners(clients).items()
        if len(client_ids) == 1
    }
