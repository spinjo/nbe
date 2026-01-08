"""Abstract base class for collision operators."""


class CollisionOperator:
    def __init__(self, *args, **kwargs):
        pass

    def get_collision_operator(self, x, *args, **kwargs):
        raise NotImplementedError
