"""Integer page costs and FIFO prefix release indices."""


class Invalid(ValueError):
    pass


def require(ok):
    if not ok:
        raise Invalid("invalid reservation")


def pages(length, horizon, growth, size, groups):
    for item in (length, horizon, growth, size, groups):
        require(type(item) is int)
    require(length > 0)
    require(horizon >= 0)
    require(growth >= 0)
    require(size > 0)
    require(groups > 0)
    return groups*((length + horizon*growth + size - 1)//size)


def releases(costs, capacity, pinned=0):
    require(type(costs) is tuple)
    require(len(costs) > 0)
    require(type(capacity) is int)
    require(type(pinned) is int)
    require(pinned >= 0)
    used, head, indices = pinned, 0, []
    for w in costs:
        require(type(w) is int)
        require(w > 0)
        require(w <= capacity - pinned)
        used += w
        while used > capacity:
            used -= costs[head]
            head += 1
        indices.append(head)
    return tuple(indices)
